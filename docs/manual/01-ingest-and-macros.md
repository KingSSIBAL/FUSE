# 01. Ingest, Profiling, Macros & Synonym Libraries

**Stage 1 (`Ctrl+1`)** brings tabular data into an isolated `.fuse` workspace, detects data-quality issues, and compiles deterministic, out-of-core DuckDB normalization pipelines.

## 1. Source Ingestion & Pre-Ingest Preview

FUSE reads **CSV**, **TSV**, **Excel (`.xlsx`)**, and **Parquet** files strictly locally:

- **CSV/TSV Charset Sniffing:** FUSE strips UTF-8 BOM markers and sniffs the first `64 KB` of headers to detect `UTF-8`, `UTF-16`, and `cp1252` encodings; non-UTF-8/16/latin-1 streams are transcoded via Python `codecs` before DuckDB ingestion.
- **Excel (`.xlsx`) Support:** Powered by DuckDB's bundled `excel` extension (`read_xlsx`), with sheet selection in the **Pre-Ingest Preview** modal.
- **Primary Keys & Ground Truth:** Designate one `unique_id` column per source (`BIGINT` or `VARCHAR`). If your dataset carries an existing ground-truth entity identifier (such as `cluster`), assign it as `truth_col` (via **Source Designations** or `PUT /api/v1/sources/truth-column`) to unlock oracle auto-labeling and empirical B³ / Pairwise accuracy evaluation.
- **Link Modes:**
  - `dedupe` (`dedupe_only`): single-table deduplication.
  - `link_only`: cross-source matching across 2+ tables without within-table dedupe.
  - `link_and_dedupe`: matches both within and across multiple source tables.
- **Multi-Source Column Mapping:** When linking multiple sources with differing column names, use the **Mapping** tab to align canonical field names across tables.

## 2. Profiling & Semantic Type Detection

Click **Run Profile** on the **Profile** tab to compute per-column null rates, distinct ratios, min/max lengths, placeholder/junk breakdowns, and mixed-script confusable counts (`mixed_script_count`, Unicode UTS #39). FUSE suggests semantic types (`person_name`, `date`, `email`, `phone`, `postal_code`, `city`, `numeric_id`, `free_text`, etc.) deterministically regardless of `PYTHONHASHSEED`.

## 3. Normalization Macros (`Macro Chain`)

Macros transform raw columns into normalized columns (`norm_<source>`) using **spillable DuckDB SQL** — never in-memory Python loops over full tables:

- **`@distinct_values` Optimization:** Whenever a column's distinct ratio is `< 25%` or a step uses phonetics (`soundex`, `metaphone`), `token_sort`, or synonym library lookups, FUSE evaluates the transform over `SELECT DISTINCT raw_col` and hash-joins back, keeping memory and CPU bounded.
- **Standard Cleaning Steps:** `trim`, `lowercase`, `uppercase`, `unicode_nfkc` (UAX #15), `collapse_whitespace`, `strip_punctuation`, `null_if`, `iso_date`, `e164_phone` (with ISO 3166-1 alpha-2 country codes), `rfc5321_email`, `token_sort`, `soundex`, `double_metaphone`, and `library_replace`.
- **Single-Click Reordering:** Macro steps support drag-and-drop (`@dnd-kit`) and accessible single-click **Move Up / Move Down** buttons (WCAG 2.2 SC 2.5.7).

### Organization & High-Recall Text Macros

FUSE includes three specialized spillable macros for noisy multi-token and corporate strings:

1. **`strip_dba_boilerplate`** (aliases: `strip_dba`, `dba_strip`): Strips trailing trade-name clauses (`DBA`, `d/b/a`, `doing business as`, `doing business under the name [and style] of`, `trading as`, `t/a`) and trailing punctuation cleanly in DuckDB SQL.
2. **`B1` Rare-Token IDF (`rare_token_idf`)** (aliases: `idf_rare_tokens`, `b1_idf`):
   - Tokenizes text (`[\p{L}\p{N}]{2,}`), computes corpus document frequency across active source(s), keeps informative tokens with **`2 <= df <= 200`** by default (`min_df=2`, `max_df=200`), and emits up to **`top_k=2`** rarest tokens as a DuckDB `VARCHAR[]` array column for Splink `arrays_to_explode` blocking.
   - Must write to a **derived** `output_column` (cannot overwrite `input_column` in-place, and cannot be followed by later steps in the same macro).
3. **`S2_br` Opt-In 128-Bit Org SimHash (`org_simhash_128`)** (aliases: `simhash_128`, `s2_br`):
   - **Use ONLY for multi-token organization/business names** — do not enable on short person names, dates, or atomic IDs.
   - Extracts deterministic, word-order-invariant word tokens (`w:<token>`) and per-word character 3-grams (`g:<tri>`), projects them via SHA-256 + Box–Muller Gaussian hyperplanes into a `STRUCT(lo UBIGINT, hi UBIGINT)` 128-bit signature (Charikar, 2002; default `seed=42`), and pairs with the **branch-number conflict gate** (detecting explicit branch/store/unit/plant/outlet/br./no./# designators such as `Branch 1` vs `Branch 2` while ignoring street numbers, years, or ordinals).
   - Must write to a **derived** column (conventionally `<col>_s2br`) and cannot be followed by later steps in the same macro.

## 4. Synonym Libraries & Bundled Seed Lists

The **Libraries** tab lets you manage domain-specific canonicalization dictionaries (`term -> canonical` + variants) used by `library_replace` macro steps and custom placeholder filters. FUSE ships three curated offline CSV seed libraries in `resources/libraries/seed/`:

| Seed Library | Entries | Highlights |
| :--- | :---: | :--- |
| `company_legal_forms.csv` | **28** | Standard global forms (`corp`, `inc`, `llc`, `ltd`, `gmbh`, `plc`, `pty ltd`, etc.) **plus Philippine corporate/business forms** (`opc` / One Person Corporation, `phils`, `gen mdse`, `trdg`, `mktg`, `const`, `mfg`, `enterprises`, `holdings`, `branch`) |
| `person_given_names.csv` | **36** | Common given-name nicknames and historical abbreviations |
| `address_terms.csv` | **41** | Street suffixes, secondary unit designators, and directionals |

You can extend, edit, or import custom CSV dictionaries inside any project without altering the global seed files.
