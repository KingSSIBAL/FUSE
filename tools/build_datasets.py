"""Build and standardize all 8 FUSE reference datasets and 3 seed libraries (G-16, S-07, S-08)."""

from __future__ import annotations

import csv
import json
import logging
import random
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import splink.datasets as ds  # noqa: TID251  # Build-time dataset generator only (never imported at runtime).

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("build_datasets")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "resources" / "datasets"
LIBRARIES_DIR = PROJECT_ROOT / "resources" / "libraries" / "seed"

_FEBRL_COLS = """
    regexp_extract("rec_id", 'rec-(\\d+)-', 1)::BIGINT AS cluster,
    "rec_id" AS rec_id, " given_name" AS given_name, " surname" AS surname,
    " street_number" AS street_number, " address_1" AS address_1, " address_2" AS address_2,
    " suburb" AS suburb, " postcode" AS postcode, " state" AS state,
    " date_of_birth" AS date_of_birth, " soc_sec_id" AS soc_sec_id
"""

_COMPANY_SEED = """\
corp:Corporation:corp,corp.,corporation,corporate | inc:Incorporated:inc,inc.,incorporated | llc:Limited Liability Company:llc,l.l.c.,limited liability co,limited liability company |
ltd:Limited:ltd,ltd.,limited | co:Company:co,co.,company,cie | plc:Public Limited Company:plc,p.l.c.,public limited company | gmbh:Gesellschaft mit beschränkter Haftung:gmbh,g.m.b.h.,ges.m.b.h. |
ag:Aktiengesellschaft:ag,a.g. | sa:Société Anonyme:sa,s.a. | sas:Société par actions simplifiée:sas,s.a.s. | sarl:Société à responsabilité limitée:sarl,s.a.r.l. |
lp:Limited Partnership:lp,l.p.,limited partnership | llp:Limited Liability Partnership:llp,l.l.p.,limited liability partnership | pc:Professional Corporation:pc,p.c.,professional corporation |
pllc:Professional Limited Liability Company:pllc,p.l.l.c. | bv:Besloten Vennootschap:bv,b.v. | nv:Naamloze Vennootschap:nv,n.v. | pty ltd:Proprietary Limited:pty ltd,pty. ltd.,proprietary limited |
opc:One Person Corporation:opc,o.p.c.,one person corporation,one person corp | phils:Philippines:phils,phils.,phil,phil.,philippines | enterprises:Enterprises:ent,ent.,enterprise,enterprises |
holdings:Holdings:hldg,hldgs,hldg.,hldgs.,holding,holdings | gen mdse:General Merchandise:gen mdse,gen. mdse.,gen mdse.,general merchandise,gen merchandise |
const:Construction:const,const.,constr,constr.,construction | mktg:Marketing:mktg,mktg.,marketing | trdg:Trading:trdg,trdg.,trading |
mfg:Manufacturing:mfg,mfg.,mftg,manufacturing | branch:Branch:br,br.,brch,branch"""

_PERSON_SEED = """\
bob:Robert:bob,bobby,rob,robbie,robert,bert | bill:William:bill,billy,will,willy,william,liam | jim:James:jim,jimmy,jamie,james,jem | dick:Richard:dick,dicky,rich,richie,rick,ricky,richard |
jack:John:jack,jacky,john,johnny,jon | harry:Harold:harry,hal,harold,henry | peggy:Margaret:peggy,maggie,meg,margaret,marge,daisy | beth:Elizabeth:beth,liz,lizzie,betty,elizabeth,eliza |
ted:Edward:ted,teddy,ned,ed,eddie,edward | chuck:Charles:chuck,charlie,charles,chas | hank:Henry:hank,harry,henry,hal | danny:Daniel:danny,dan,daniel | mike:Michael:mike,mikey,mick,micky,michael |
tom:Thomas:tom,tommy,thomas,thos | tony:Anthony:tony,anthony,ant | dave:David:dave,davey,david | sam:Samuel:sam,sammy,samuel,saml | ben:Benjamin:ben,benny,benjamin,benj |
alex:Alexander:alex,alexander,alexandra,alec,lex | kate:Katherine:kate,katie,kathy,katherine,catherine,cat | wm:William:wm,wm.,willm,william | jno:John:jno,jno.,john | thos:Thomas:thos,thos.,thomas |
chas:Charles:chas,chas.,charles | eliz:Elizabeth:eliz,eliz.,elizabeth | geo:George:geo,geo.,george | jas:James:jas,jas.,james | robt:Robert:robt,robt.,robert | richd:Richard:richd,richd.,richard |
benj:Benjamin:benj,benj.,benjamin | edw:Edward:edw,edw.,edward | saml:Samuel:saml,saml.,samuel | danl:Daniel:danl,danl.,daniel | hy:Henry:hy,hy.,henry | fred:Frederick:fred,fredk,fredk.,frederick | jos:Joseph:jos,jos.,joseph"""

_ADDRESS_SEED = """\
st:Street:st,st.,str,street | ave:Avenue:ave,ave.,av,avenue | rd:Road:rd,rd.,road | blvd:Boulevard:blvd,blvd.,boulevard | dr:Drive:dr,dr.,drive | ln:Lane:ln,ln.,lane | ct:Court:ct,ct.,court |
pl:Place:pl,pl.,place | ter:Terrace:ter,ter.,terrace | pkwy:Parkway:pkwy,pkwy.,parkway | cir:Circle:cir,cir.,circle | way:Way:way,wy | hwy:Highway:hwy,hwy.,highway | trl:Trail:trl,trl.,trail |
aly:Alley:aly,aly.,alley | row:Row:row | loop:Loop:loop | run:Run:run | walk:Walk:walk | cres:Crescent:cres,cres.,crescent | sq:Square:sq,sq.,square | apt:Apartment:apt,apt.,apartment |
ste:Suite:ste,ste.,suite | unit:Unit:unit,un | bldg:Building:bldg,bldg.,building | fl:Floor:fl,fl.,floor | rm:Room:rm,rm.,room | dept:Department:dept,dept.,department | lot:Lot:lot |
ofc:Office:ofc,ofc.,office | spc:Space:spc,spc.,space | bsmt:Basement:bsmt,bsmt.,basement | ph:Penthouse:ph,ph.,penthouse | n:North:n,n.,north | s:South:s,s.,south | e:East:e,e.,east |
w:West:w,w.,west | ne:Northeast:ne,ne.,northeast | nw:Northwest:nw,nw.,northwest | se:Southeast:se,se.,southeast | sw:Southwest:sw,sw.,southwest"""


def write_standard_parquet(table: pa.Table, dest_path: Path) -> None:
    pq.write_table(table, dest_path, compression="ZSTD", compression_level=3, row_group_size=122880)
    logger.info("Wrote %s (%d rows, %d cols)", dest_path.name, table.num_rows, table.num_columns)


def _write_seed(spec: str, dest_path: Path) -> None:
    with dest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["term", "canonical", "variants"])
        w.writerows([t, c, json.dumps(vs.split(","))] for item in spec.split("|") for t, c, vs in [item.strip().split(":")])  # fmt: skip


def main() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    LIBRARIES_DIR.mkdir(parents=True, exist_ok=True)
    sd = ds.splink_datasets
    write_standard_parquet(sd.fake_1000, DATASETS_DIR / "fake_1000.parquet")
    write_standard_parquet(ds.splink_dataset_labels.fake_1000_labels, DATASETS_DIR / "fake_1000_labels.parquet")  # fmt: skip
    f_seq = f'SELECT row_number() OVER (ORDER BY "rec_id") AS unique_id, {_FEBRL_COLS} FROM raw_src ORDER BY "rec_id"'  # noqa: S608
    h_sql = "SELECT row_number() OVER (ORDER BY unique_id) AS unique_id, unique_id AS __raw_rec_id, cluster, full_name, first_and_surname, first_name, surname, dob, birth_place, postcode_fake, gender, occupation FROM raw_src ORDER BY __raw_rec_id"
    t_orig = "SELECT unique_id::BIGINT AS unique_id, ground_truth::BIGINT AS cluster, memo, transaction_date, amount FROM raw_src ORDER BY unique_id"
    t_dest = "SELECT ground_truth::BIGINT AS cluster, memo, transaction_date, amount FROM raw_src ORDER BY unique_id"
    jobs: list[tuple[object, str, str, int | None]] = [
        (sd.historical_50k, h_sql, "historical_50k.parquet", None),
        (sd.febrl3, f_seq, "febrl3.parquet", None),
        (sd.febrl4a, f_seq, "febrl4a.parquet", None),
        (sd.febrl4b, f'SELECT {_FEBRL_COLS} FROM raw_src ORDER BY "rec_id"', "febrl4b.parquet", 1),  # noqa: S608
        (sd.transactions_origin, t_orig, "transactions_origin.parquet", None),
        (sd.transactions_destination, t_dest, "transactions_destination.parquet", 100000),
    ]
    with duckdb.connect(":memory:") as con:
        con.execute("SET threads = 1")
        for src, sql, out_name, shuffle_start in jobs:
            con.register("raw_src", src)
            tbl = con.sql(sql).arrow().read_all()
            if shuffle_start is not None:
                rng = range(shuffle_start, shuffle_start + tbl.num_rows)
                ids = pa.array(random.Random(42).sample(rng, tbl.num_rows), type=pa.int64())
                tbl = pa.Table.from_arrays([ids, *tbl.columns], names=["unique_id", *tbl.column_names])  # fmt: skip
            write_standard_parquet(tbl, DATASETS_DIR / out_name)
    _write_seed(_COMPANY_SEED, LIBRARIES_DIR / "company_legal_forms.csv")
    _write_seed(_PERSON_SEED, LIBRARIES_DIR / "person_given_names.csv")
    _write_seed(_ADDRESS_SEED, LIBRARIES_DIR / "address_terms.csv")


if __name__ == "__main__":
    main()
