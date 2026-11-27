"""Automated structural, offline-asset, YAML, and privacy verifier for FUSE's Academic Research Portal."""

from __future__ import annotations

import argparse
import base64
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

CORE_HTML = ("site/index.html", "site/methodology.html")
DEEP_HTML = ("site/systems.html", "site/benchmarks.html", "site/cite.html")
CORE_ASSETS = ("site/assets/styles.css", "site/assets/site.js")
DEEP_ASSETS = ("site/assets/deep-labs.js",)
YAML_FILES = ("CITATION.cff", ".github/workflows/pages.yml")

ALL_EXPECTED = (*CORE_HTML, *DEEP_HTML, *CORE_ASSETS, *DEEP_ASSETS, *YAML_FILES)
DEEP_SUBSET = (*DEEP_HTML, *DEEP_ASSETS)
PEER_CORE_RELS = frozenset({"index.html", "methodology.html", "assets/styles.css", "assets/site.js"})

REQUIRED_LAB_IDS: dict[str, str] = {"site/methodology.html": "fs-lab", "site/systems.html": "b3-lab", "site/benchmarks.html": "benchmark-explorer", "site/cite.html": "citation-studio"}

_BANNED_B64 = ("cmNhZ3Vi", "YWd1YnI=", "bGVhZC1haQ==", "RlVTRSBUZWFt")
BANNED_TOKENS: tuple[str, ...] = tuple(base64.b64decode(item).decode("utf-8") for item in _BANNED_B64)

CSS_IMPORT_RE = re.compile(r"""@import\s+(?:url\(\s*)?['"]?([^'")\s]+)""", re.IGNORECASE)
CSS_URL_RE = re.compile(r"""url\(\s*['"]?([^'")\s]+)['"]?\s*\)""", re.IGNORECASE)


@dataclass
class PageAudit:
    has_main_content: bool = False
    has_nav: bool = False
    h1_count: int = 0
    nav_depth: int = 0
    in_style: bool = False
    in_title: bool = False
    in_h1: bool = False
    title_chunks: list[str] = field(default_factory=list)
    h1_chunks: list[str] = field(default_factory=list)
    nav_aria_current: list[str] = field(default_factory=list)
    ids: set[str] = field(default_factory=set)
    asset_urls: list[tuple[str, str]] = field(default_factory=list)
    anchor_hrefs: list[str] = field(default_factory=list)
    inline_styles: list[str] = field(default_factory=list)


class PortalHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.audit = PageAudit()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if elem_id := attr_map.get("id"):
            self.audit.ids.add(elem_id)
        self._update_landmarks(tag, attr_map)
        self._collect_tag_urls(tag, attr_map)

    def _update_landmarks(self, tag: str, attr_map: dict[str, str]) -> None:
        if tag == "main" and attr_map.get("id") == "main-content":
            self.audit.has_main_content = True
        elif tag == "nav":
            self.audit.has_nav = True
            self.audit.nav_depth += 1
        elif tag == "h1":
            self.audit.h1_count += 1
            self.audit.in_h1 = True
        elif tag == "title":
            self.audit.in_title = True
        elif tag == "style":
            self.audit.in_style = True

    def _collect_tag_urls(self, tag: str, attr_map: dict[str, str]) -> None:
        if tag in ("script", "img") and "src" in attr_map:
            self.audit.asset_urls.append((f"<{tag} src>", attr_map["src"]))
        elif tag == "link" and "href" in attr_map:
            self.audit.asset_urls.append(("<link href>", attr_map["href"]))
        elif tag == "a" and "href" in attr_map:
            self.audit.anchor_hrefs.append(attr_map["href"])
            if self.audit.nav_depth > 0 and attr_map.get("aria-current") == "page":
                self.audit.nav_aria_current.append(attr_map["href"].strip())

    def handle_endtag(self, tag: str) -> None:
        if tag == "style":
            self.audit.in_style = False
        elif tag == "title":
            self.audit.in_title = False
        elif tag == "h1":
            self.audit.in_h1 = False
        elif tag == "nav" and self.audit.nav_depth > 0:
            self.audit.nav_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.audit.in_style:
            self.audit.inline_styles.append(data)
        if self.audit.in_title:
            self.audit.title_chunks.append(data)
        if self.audit.in_h1:
            self.audit.h1_chunks.append(data)


def _is_external_http(url: str) -> bool:
    clean = url.strip().lower()
    return clean.startswith(("http://", "https://", "//"))


def _check_banned_strings(rel_path: str, text: str, errors: list[str]) -> None:
    lowered = text.lower()
    for token in BANNED_TOKENS:
        if token.lower() in lowered:
            errors.append(f"{rel_path}: contains prohibited attribution/identifier token")


def _check_css_urls(rel_path: str, css_text: str, base_dir: Path, site_root: Path, check_files: bool, errors: list[str]) -> None:
    for match in (*CSS_IMPORT_RE.finditer(css_text), *CSS_URL_RE.finditer(css_text)):
        ref = match.group(1).strip()
        if not ref or ref.startswith(("data:", "#")):
            continue
        if _is_external_http(ref):
            errors.append(f"{rel_path}: external CSS URL is forbidden ({ref})")
            continue
        if check_files:
            clean_path = unquote(urlsplit(ref).path)
            resolved = (base_dir / clean_path).resolve()
            if not resolved.is_relative_to(site_root) or not resolved.is_file():
                errors.append(f"{rel_path}: missing local CSS asset '{ref}'")


def _resolve_site_target(page_path: Path, raw_ref: str, site_root: Path, subset: str) -> tuple[Path | None, str, str | None]:
    parts = urlsplit(raw_ref.strip())
    rel_part = unquote(parts.path)
    frag = unquote(parts.fragment)
    if not rel_part:
        return page_path, frag, None
    target = (page_path.parent / rel_part).resolve()
    if not target.is_relative_to(site_root):
        return None, frag, f"path escapes site/ directory ('{raw_ref}')"
    site_rel = target.relative_to(site_root).as_posix()
    if subset == "deep" and site_rel in PEER_CORE_RELS and not target.exists():
        return None, "", None
    if not target.is_file():
        return None, frag, f"missing referenced file '{raw_ref}'"
    return target, frag, None


def _verify_asset_urls(rel_path: str, page_path: Path, asset_urls: list[tuple[str, str]], site_root: Path, subset: str, errors: list[str]) -> None:
    for label, url in asset_urls:
        if not url.strip() or url.strip().startswith("data:"):
            continue
        if _is_external_http(url):
            errors.append(f"{rel_path}: external network URL in {label} is forbidden ('{url}')")
            continue
        _, _, err = _resolve_site_target(page_path, url, site_root, subset)
        if err:
            errors.append(f"{rel_path}: {label} {err}")


def _verify_anchor_hrefs(rel_path: str, page_path: Path, anchor_hrefs: list[str], id_index: dict[Path, set[str]], site_root: Path, subset: str, errors: list[str]) -> None:
    for href in anchor_hrefs:
        clean = href.strip()
        if not clean or clean.startswith(("http://", "https://", "mailto:")):
            continue
        if clean.startswith(("javascript:", "//")):
            errors.append(f"{rel_path}: disallowed anchor href '{clean}'")
            continue
        target, frag, err = _resolve_site_target(page_path, clean, site_root, subset)
        if err:
            errors.append(f"{rel_path}: <a href> {err}")
        elif target is not None and frag and target in id_index and frag not in id_index[target]:
            errors.append(f"{rel_path}: anchor fragment '#{frag}' not found in {target.name}")


def _verify_page_identity(rel: str, path: Path, audit: PageAudit, errors: list[str]) -> None:
    if audit.nav_aria_current != [path.name]:
        errors.append(f"{rel}: <nav> must mark '{path.name}' with aria-current=\"page\" (got {audit.nav_aria_current})")
    req_lab = REQUIRED_LAB_IDS.get(rel)
    if req_lab and req_lab not in audit.ids:
        errors.append(f"{rel}: missing required interactive lab container id='{req_lab}'")


def _audit_single_html_page(rel: str, path: Path, site_root: Path, subset: str, errors: list[str]) -> PageAudit:
    parser = PortalHTMLParser()
    parser.feed(path.read_text(encoding="utf-8"))
    audit = parser.audit
    if not audit.has_main_content:
        errors.append(f'{rel}: missing <main id="main-content"> landmark')
    if not audit.has_nav:
        errors.append(f"{rel}: missing <nav> navigation landmark")
    if audit.h1_count < 1:
        errors.append(f"{rel}: missing <h1> heading")
    _verify_page_identity(rel, path, audit, errors)
    for css_block in audit.inline_styles:
        _check_css_urls(rel, css_block, path.parent, site_root, subset == "all", errors)
    return audit


def _verify_unique_titles_and_h1s(parsed_pages: list[tuple[str, Path, PageAudit]], errors: list[str]) -> None:
    seen_titles: dict[str, str] = {}
    seen_h1s: dict[str, str] = {}
    for rel, _, audit in parsed_pages:
        title_txt = " ".join("".join(audit.title_chunks).split())
        h1_txt = " ".join("".join(audit.h1_chunks).split())
        if not title_txt:
            errors.append(f"{rel}: empty <title> element")
        elif title_txt in seen_titles:
            errors.append(f"{rel}: duplicate <title> matching {seen_titles[title_txt]}")
        else:
            seen_titles[title_txt] = rel
        if h1_txt in seen_h1s:
            errors.append(f"{rel}: duplicate <h1> matching {seen_h1s[h1_txt]}")
        elif h1_txt:
            seen_h1s[h1_txt] = rel


def _parse_and_check_html_pages(repo_root: Path, html_rels: tuple[str, ...], subset: str, errors: list[str]) -> None:
    site_root = (repo_root / "site").resolve()
    parsed_pages: list[tuple[str, Path, PageAudit]] = []
    id_index: dict[Path, set[str]] = {}

    for rel in html_rels:
        path = (repo_root / rel).resolve()
        if not path.is_file():
            continue
        audit = _audit_single_html_page(rel, path, site_root, subset, errors)
        id_index[path] = audit.ids
        parsed_pages.append((rel, path, audit))

    _verify_unique_titles_and_h1s(parsed_pages, errors)
    for rel, path, audit in parsed_pages:
        _verify_asset_urls(rel, path, audit.asset_urls, site_root, subset, errors)
        _verify_anchor_hrefs(rel, path, audit.anchor_hrefs, id_index, site_root, subset, errors)


def _check_yaml_files(repo_root: Path, errors: list[str]) -> None:
    cff_path = repo_root / "CITATION.cff"
    if cff_path.is_file():
        cff_data = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
        if not isinstance(cff_data, dict):
            errors.append("CITATION.cff: root YAML document must be a mapping")
        else:
            missing = [k for k in ("cff-version", "title", "authors", "license") if k not in cff_data]
            if missing:
                errors.append(f"CITATION.cff: missing required CFF keys {missing}")

    wf_path = repo_root / ".github/workflows/pages.yml"
    if wf_path.is_file():
        wf_data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        if not isinstance(wf_data, dict) or "jobs" not in wf_data or "permissions" not in wf_data:
            errors.append(".github/workflows/pages.yml: invalid GitHub Actions workflow structure")


def check_academic_site(repo_root: Path = REPO_ROOT, *, subset: str = "all") -> list[str]:
    expected = DEEP_SUBSET if subset == "deep" else ALL_EXPECTED
    html_rels = DEEP_HTML if subset == "deep" else (*CORE_HTML, *DEEP_HTML)
    errors: list[str] = []

    for rel in expected:
        full_path = repo_root / rel
        if not full_path.is_file() or full_path.stat().st_size == 0:
            errors.append(f"{rel}: expected non-empty file does not exist")
            continue
        _check_banned_strings(rel, full_path.read_text(encoding="utf-8"), errors)

    _parse_and_check_html_pages(repo_root, html_rels, subset, errors)

    css_path = repo_root / "site/assets/styles.css"
    if subset == "all" and css_path.is_file():
        _check_css_urls("site/assets/styles.css", css_path.read_text(encoding="utf-8"), css_path.parent, (repo_root / "site").resolve(), True, errors)

    if subset == "all":
        _check_yaml_files(repo_root, errors)

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify FUSE Academic Research Portal integrity.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root directory")
    parser.add_argument("--subset", choices=("all", "deep"), default="all", help="Verification scope")
    args = parser.parse_args(argv)

    errors = check_academic_site(args.root.resolve(), subset=str(args.subset))
    if errors:
        for item in errors:
            print(f"FAIL: {item}", file=sys.stderr)
        return 1
    print(f"OK: Academic site integrity verified (subset={args.subset}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
