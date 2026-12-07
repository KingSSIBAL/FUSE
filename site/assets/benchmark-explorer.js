/**
 * FUSE Academic Research Portal — Bundled Splink 5 Benchmark Catalog & Schema Inspector (#benchmark-explorer)
 */

const BENCHMARK_CATALOG = {
  fake_1000: {
    id: "fake_1000",
    title: "fake_1000 — Synthetic person deduplication & pairwise label calibration",
    mode: "dedupe_only",
    scale: "small",
    rows: "1,000",
    clusters: "251",
    cartesian: "499,500",
    recall: "0.700",
    bytes: "21,420 B",
    bytesSub: "Records (+9,376 B labels)",
    tags: "person name surname dob city email labels typo swap calibration",
    desc: "Canonical Splink 5 person deduplication corpus pairing 1,000 noisy demographic records (251 true entities) with 3,176 ground-truth pairwise labels for commit-time accuracy regression and 5-round active-learning oracle testing.",
    schema: [
      ["unique_id", "int64", "Primary key", "Exact join identifier; cast-aligned across SQLite labels and DuckDB"],
      ["first_name", "string", "person_name", "Trim/lower/null_if macro; name-reversal level + sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["surname", "string", "person_name", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["dob", "date32[day]", "date", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2 + within 365 days"],
      ["city", "string", "city", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.85 + TF"],
      ["email", "string", "email", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["cluster", "int64", "Ground truth", "251 non-null entity IDs validated by verify_truth_cluster_cardinality"],
    ],
    rulesSql: `-- Blocking rules (8 equi-join rules)
l."first_name" = r."first_name"
l."surname" = r."surname"
l."dob" = r."dob"
l."email" = r."email"
l."first_name" = r."surname"
substr(l."email", 1, 3) = substr(r."email", 1, 3)
substr(CAST(l."dob" AS VARCHAR), 1, 4) = substr(CAST(r."dob" AS VARCHAR), 1, 4)
substr(CAST(l."dob" AS VARCHAR), 6, 5) = substr(CAST(r."dob" AS VARCHAR), 6, 5)

-- Unsupervised EM training session blocks
l."first_name" = r."first_name" AND l."dob" = r."dob"
l."surname" = r."surname" AND l."city" = r."city"
l."email" = r."email"`,
    pins: [
      ["resources/datasets/fake_1000.parquet", "1,000", "21,420", "20531589df00060afbad67575b6fc410f70c54bb26e232150298a84dbc498bed"],
      ["resources/datasets/fake_1000_labels.parquet", "3,176", "9,376", "9aba51acf352c911c691bbe1f1ef80379e17a36df19222792301267be3660a8e"],
    ],
  },
  febrl3: {
    id: "febrl3",
    title: "febrl3 — Synthetic census deduplication with phonetic & OCR corruptions",
    mode: "dedupe_only",
    scale: "small",
    rows: "5,000",
    clusters: "2,000",
    cartesian: "12,497,500",
    recall: "0.850",
    bytes: "182,542 B",
    tags: "census ocr phonetic given_name surname suburb postcode soc_sec_id address",
    desc: "Australian demographic deduplication benchmark (5,000 rows, 2,000 true entities) modeling optical character recognition errors, phonetic substitutions, and keyboard transpositions across residential addresses and social security IDs.",
    schema: [
      ["unique_id", "int64", "Primary key", "Sequential opaque integer key (1..5,000) separated from rec_id"],
      ["rec_id", "string", "Source key", "Original FEBRL identifier (rec-<cluster>-org/dup-<i>)"],
      ["given_name", "string", "person_name", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["surname", "string", "person_name", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["date_of_birth", "string", "date", "Trim/lower/null_if macro; sentinel Damerau-Levenshtein ≤ 1, ≤ 2 + TF"],
      ["soc_sec_id", "int64", "Identifier", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2 + TF"],
      ["street_number / address_1 / address_2", "string", "address", "Trim/lower/null_if macros; exact street_number (no TF); address_1 Jaro-Winkler ≥ 0.88 + TF"],
      ["suburb / postcode / state", "string / int64", "city / postal_code", "Trim/lower/null_if on suburb & state; suburb Jaro-Winkler ≥ 0.88 + TF; postcode Damerau-Levenshtein ≤ 1"],
      ["cluster", "int64", "Ground truth", "Extracted entity ID (2,000 true clusters, 0 nulls)"],
    ],
    rulesSql: `-- Blocking rules (7 compound equi-join rules)
l."soc_sec_id" = r."soc_sec_id"
l."given_name" = r."given_name" AND l."surname" = r."surname"
l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"
l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"
l."given_name" = r."given_name" AND l."date_of_birth" = r."date_of_birth"
l."address_1" = r."address_1" AND l."suburb" = r."suburb"
l."postcode" = r."postcode" AND l."street_number" = r."street_number"

-- Unsupervised EM training session blocks
l."given_name" = r."given_name" AND l."surname" = r."surname"
l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"
l."soc_sec_id" = r."soc_sec_id"`,
    pins: [
      ["resources/datasets/febrl3.parquet", "5,000", "182,542", "f106cbf3efff4dab2cf76f19e347bed0e9c9e185a44ca513727a1c3fffe5e6bc"],
    ],
  },
  febrl3_link_and_dedupe: {
    id: "febrl3_link_and_dedupe",
    title: "febrl3_link_and_dedupe — Two-source 2.5k + 2.5k joint linkage & deduplication",
    mode: "link_and_dedupe",
    scale: "small",
    rows: "5,000 (2.5k + 2.5k)",
    clusters: "2,000",
    cartesian: "12,497,500",
    recall: "0.850",
    bytes: "182,542 B",
    tags: "link_and_dedupe febrl3_a febrl3_b multisource census ocr phonetic colon uid",
    desc: "Deterministic odd/even parity partition of febrl3.parquet into febrl3_a (2,500 rows) and febrl3_b (2,500 rows), exercising joint cross-source linkage and within-source deduplication with source-prefixed cluster IDs.",
    schema: [
      ["unique_id", "int64", "Primary key", "Odd/even partitioned keys across febrl3_a and febrl3_b (colon-prefixed in clusters)"],
      ["rec_id", "string", "Source key", "Original FEBRL identifier (rec-<cluster>-org/dup-<i>)"],
      ["given_name / surname", "string", "person_name", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["date_of_birth / soc_sec_id", "string / int64", "date / Identifier", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2 + TF"],
      ["street_number / address_1 / address_2", "string", "address", "Trim/lower/null_if macros; exact street_number (no TF); address_1 Jaro-Winkler ≥ 0.88 + TF"],
      ["suburb / postcode / state", "string / int64", "city / postal_code", "Suburb Jaro-Winkler ≥ 0.88 + TF; postcode Damerau-Levenshtein ≤ 1; normalized state"],
      ["cluster", "int64", "Ground truth", "2,000 true entities spanning intra-source and cross-source duplicates"],
    ],
    rulesSql: `-- Joint link_and_dedupe equi-join blocking rules (7 rules)
l."soc_sec_id" = r."soc_sec_id"
l."given_name" = r."given_name" AND l."surname" = r."surname"
l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"
l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"
l."given_name" = r."given_name" AND l."date_of_birth" = r."date_of_birth"
l."address_1" = r."address_1" AND l."suburb" = r."suburb"
l."postcode" = r."postcode" AND l."street_number" = r."street_number"`,
    pins: [
      ["resources/datasets/febrl3.parquet", "5,000 (split 2.5k + 2.5k)", "182,542", "f106cbf3efff4dab2cf76f19e347bed0e9c9e185a44ca513727a1c3fffe5e6bc"],
    ],
  },
  febrl4: {
    id: "febrl4",
    title: "febrl4 — Two-source 5,000 × 5,000 bipartite record linkage (febrl4a + febrl4b)",
    mode: "link_only",
    scale: "small",
    rows: "10,000 (5k + 5k)",
    clusters: "5,000",
    cartesian: "25,000,000",
    recall: "0.850",
    bytes: "437,860 B",
    tags: "link_only bipartite febrl4a febrl4b one_to_one_clustering shuffled unique_id street_number",
    desc: "Two-source 1:1 record linkage benchmark pairing 5,000 origin records (febrl4a) against 5,000 degraded target records (febrl4b) with Random(42) shuffled destination IDs, validating multi-source composite keys and 1:1 assignment.",
    schema: [
      ["unique_id", "int64", "Primary key", "1..5,000 sequential in febrl4a; Random(42) permuted in febrl4b"],
      ["rec_id", "string", "Source key", "FEBRL record provenance key across files A and B"],
      ["given_name / surname", "string", "person_name", "Sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF adjustments"],
      ["date_of_birth", "string", "date", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2"],
      ["soc_sec_id", "int64", "Identifier", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2"],
      ["street_number / address_1 / address_2", "string", "address", "Exact street_number (used in blocking + comparison); address_1 Jaro-Winkler ≥ 0.88 + TF; unmapped address_2"],
      ["suburb / postcode / state", "string / int64", "city / postal_code", "Suburb Jaro-Winkler ≥ 0.88 + TF; postcode Damerau-Levenshtein ≤ 1; normalized state"],
      ["cluster", "int64", "Ground truth", "5,000 true 1:1 cross-dataset pairs across febrl4a and febrl4b"],
    ],
    rulesSql: `-- Link-only cross-source equi-join blocking rules (7 rules)
l."soc_sec_id" = r."soc_sec_id"
l."given_name" = r."given_name" AND l."surname" = r."surname"
l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"
l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"
l."given_name" = r."given_name" AND l."date_of_birth" = r."date_of_birth"
l."address_1" = r."address_1" AND l."suburb" = r."suburb"
l."postcode" = r."postcode" AND l."street_number" = r."street_number"`,
    pins: [
      ["resources/datasets/febrl4a.parquet", "5,000", "202,778", "347540997404e5a2b20af2149e9be54742e352d4a2d4a1af4aeb0282390304f9"],
      ["resources/datasets/febrl4b.parquet", "5,000", "235,082", "450e4b869d503749ff99cd6ad3a9fa9f57adaf091f03f431429fcd1326e59d0f"],
    ],
  },
  historical_50k: {
    id: "historical_50k",
    title: "historical_50k — 19th-century UK parish & census longitudinal deduplication",
    mode: "dedupe_only",
    scale: "large",
    rows: "50,578",
    clusters: "5,156",
    cartesian: "1,279,041,753",
    recall: "0.500",
    bytes: "1,323,863 B",
    tags: "historical census parish occupation birth_place postcode_fake skew nicknames 50k",
    desc: "Scale and block-skew stress test over 50,578 Victorian UK census records (1.28 billion Cartesian pairs), exercising @distinct_values dictionary pushdown, 1D slice blocking, 200k reservoir sampling, and historical given-name abbreviations.",
    schema: [
      ["unique_id / __raw_rec_id", "int64 / string", "Primary & source key", "Opaque sequential key 1..50,578; original parish identifier preserved in __raw_rec_id"],
      ["first_name / surname", "string", "person_name", "Dictionary-pushed normalization; sentinel Jaro-Winkler ≥ 0.90, 0.80 + TF"],
      ["full_name / first_and_surname", "string", "Auxiliary text", "Concatenated display name fields retained in Parquet for inspection"],
      ["dob", "string", "date", "VARCHAR date: Damerau-Levenshtein ≤ 1, birth year, and month-day levels"],
      ["birth_place", "string", "city", "Dictionary-pushed normalization; Jaro-Winkler ≥ 0.88 + TF"],
      ["postcode_fake", "string", "postal_code", "Outward (4-char) and inward (3-char) postcode levels"],
      ["occupation / gender", "string", "categorical", "Exact match on occupation (+TF) and gender (TF disabled)"],
      ["cluster", "string", "Ground truth", "5,156 longitudinal household/individual entity trajectories"],
    ],
    rulesSql: `-- 13 high-selectivity compound blocking rules (pruning 1.28B pairs by > 99.8%)
l."first_name" = r."first_name" AND l."surname" = r."surname"
substr(l."postcode_fake", 1, 4) = substr(r."postcode_fake", 1, 4) AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
l."birth_place" = r."birth_place" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
l."surname" = r."surname" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
l."first_name" = r."first_name" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
l."postcode_fake" = r."postcode_fake"
l."surname" = r."surname" AND l."birth_place" = r."birth_place"
l."first_name" = r."first_name" AND l."birth_place" = r."birth_place"
l."surname" = r."surname" AND substr(l."dob", 6, 5) = substr(r."dob", 6, 5)
l."surname" = r."surname" AND right(l."postcode_fake", 3) = right(r."postcode_fake", 3)
l."dob" = r."dob" AND l."occupation" = r."occupation"
substr(l."first_name", 1, 3) = substr(r."first_name", 1, 3) AND substr(l."surname", 1, 3) = substr(r."surname", 1, 3) AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
substr(l."first_name", 1, 3) = substr(r."first_name", 1, 3) AND substr(l."surname", 1, 3) = substr(r."surname", 1, 3) AND l."birth_place" = r."birth_place"`,
    pins: [
      ["resources/datasets/historical_50k.parquet", "50,578", "1,323,863", "95f3b020f678fb186acb80fd229da97c21db6c1886ac0c839fa9ecf1e27794ab"],
    ],
  },
  transactions_origin_destination: {
    id: "transactions_origin_destination",
    title: "transactions_origin_destination — 45k × 45k financial settlement linkage",
    mode: "link_only",
    scale: "large",
    rows: "90,652 (45.3k × 2)",
    clusters: "45,326",
    cartesian: "2,054,446,276",
    recall: "0.250",
    bytes: "1,823,250 B",
    tags: "financial transactions memo amount transaction_date settlement lag link_only",
    desc: "Non-person financial entity linkage across 45,326 origin wires and 45,326 destination settlements (2.05 billion Cartesian pairs) featuring 1–14 day settlement delays, FX/intermediary fee drift, and truncated free-text payment memos (unsupervised baseline: Pairwise F1 = 0.9027, Extended B³ F1 = 0.9725, PR-AUC = 0.9050).",
    schema: [
      ["unique_id", "int64", "Primary key", "Origin IDs 0..45,325; destination IDs Random(42) permuted in 100,000..145,325"],
      ["memo", "string", "free_text", "Payer-token regex match, 10-char prefix, sentinel Jaro-Winkler ≥ 0.92, 0.85, 6-char prefix, Jaro-Winkler ≥ 0.75"],
      ["transaction_date", "date32[day]", "date", "Same day, 1–2 day lag, 3–5 day lag, and 6–14 day settlement window levels"],
      ["amount", "double", "numeric", "Relative tolerance bands: ≤ 2%, ≤ 5%, and ≤ 12% of GREATEST(|amount_l|, 1.0)"],
      ["cluster", "int64", "Ground truth", "45,326 true 1:1 wire-to-settlement pairs"],
    ],
    rulesSql: `-- Temporal-window & prefix equi-join blocking rules (6 rules)
l."amount" = r."amount"
l."memo" = r."memo"
substr(l."memo", 1, 6) = substr(r."memo", 1, 6) AND date_trunc('month', l."transaction_date") = date_trunc('month', r."transaction_date")
substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND date_trunc('week', l."transaction_date") = date_trunc('week', r."transaction_date")
substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND (r."transaction_date" + INTERVAL 1 DAY) = l."transaction_date"
substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND (r."transaction_date" + INTERVAL 2 DAY) = l."transaction_date"`,
    pins: [
      ["resources/datasets/transactions_origin.parquet", "45,326", "888,759", "cd20af0c6f19cededf204d027f68dc11dd47b99c880a67ccb62d7126ef2ed679"],
      ["resources/datasets/transactions_destination.parquet", "45,326", "934,491", "750674af20a582a1b4f48c12345f7467dd14423d537d992caecf544992ff0cee"],
    ],
  },
};

function initBenchmarkExplorer() {
  const root = document.getElementById("benchmark-explorer");
  if (!root) return;

  const modeFilter = document.getElementById("bench-mode-filter");
  const scaleFilter = document.getElementById("bench-scale-filter");
  const searchInput = document.getElementById("bench-search-input");
  const resetBtn = document.getElementById("bench-reset-btn");
  const emptyState = document.getElementById("bench-empty-state");
  const detailPanel = document.getElementById("bench-detail-panel");
  const selectBtns = Array.from(root.querySelectorAll("[data-bench-id]"));

  let activeId = "fake_1000";

  function renderDataset(id) {
    const item = BENCHMARK_CATALOG[id];
    if (!item) return;
    activeId = id;

    for (const btn of selectBtns) {
      btn.setAttribute("aria-pressed", String(btn.dataset.benchId === id));
    }

    document.getElementById("bench-detail-title").textContent = item.title;
    document.getElementById("bench-detail-mode").textContent = item.mode;
    document.getElementById("bench-detail-desc").textContent = item.desc;
    document.getElementById("bench-kpi-rows").textContent = item.rows;
    document.getElementById("bench-kpi-clusters").textContent = item.clusters;
    document.getElementById("bench-kpi-cartesian").textContent = item.cartesian;
    document.getElementById("bench-kpi-recall").textContent = item.recall;
    document.getElementById("bench-kpi-bytes").textContent = item.bytes;
    const bytesSubEl = document.getElementById("bench-kpi-bytes-sub");
    if (bytesSubEl) bytesSubEl.textContent = item.bytesSub || "ZSTD compressed disk size";
    document.getElementById("bench-rules-sql").textContent = item.rulesSql;

    const schemaBody = document.getElementById("bench-schema-tbody");
    if (schemaBody) {
      while (schemaBody.firstChild) schemaBody.removeChild(schemaBody.firstChild);
      for (const [col, dtype, role, treatment] of item.schema) {
        const tr = document.createElement("tr");
        const cells = [
          { text: col, code: true },
          { text: dtype, code: true },
          { text: role, code: role.includes("_") },
          { text: treatment, code: false },
        ];
        for (const c of cells) {
          const td = document.createElement("td");
          if (c.code) {
            const code = document.createElement("code");
            code.textContent = c.text;
            td.appendChild(code);
          } else {
            td.textContent = c.text;
          }
          tr.appendChild(td);
        }
        schemaBody.appendChild(tr);
      }
    }

    const pinsBody = document.getElementById("bench-pins-tbody");
    if (pinsBody) {
      while (pinsBody.firstChild) pinsBody.removeChild(pinsBody.firstChild);
      for (const [pathStr, rCount, bCount, sha] of item.pins) {
        const tr = document.createElement("tr");
        const tdPath = document.createElement("td");
        const codePath = document.createElement("code");
        codePath.textContent = pathStr;
        tdPath.appendChild(codePath);

        const tdRows = document.createElement("td");
        tdRows.textContent = rCount;

        const tdBytes = document.createElement("td");
        tdBytes.textContent = bCount;

        const tdSha = document.createElement("td");
        const codeSha = document.createElement("code");
        codeSha.textContent = sha;
        tdSha.appendChild(codeSha);

        tr.append(tdPath, tdRows, tdBytes, tdSha);
        pinsBody.appendChild(tr);
      }
    }
  }

  function applyFilters() {
    const mode = modeFilter ? modeFilter.value : "all";
    const scale = scaleFilter ? scaleFilter.value : "all";
    const q = (searchInput ? searchInput.value : "").trim().toLowerCase();

    const visibleIds = [];
    for (const btn of selectBtns) {
      const id = btn.dataset.benchId;
      const item = BENCHMARK_CATALOG[id];
      if (!item) continue;
      const modeOk = mode === "all" || item.mode === mode;
      const scaleOk = scale === "all" || item.scale === scale;
      const haystack = `${item.id} ${item.title} ${item.desc} ${item.tags} ${item.rulesSql}`.toLowerCase();
      const searchOk = !q || haystack.includes(q);
      const show = modeOk && scaleOk && searchOk;
      btn.hidden = !show;
      if (show) visibleIds.push(id);
    }

    if (visibleIds.length === 0) {
      if (emptyState) emptyState.hidden = false;
      if (detailPanel) detailPanel.hidden = true;
      return;
    }

    if (emptyState) emptyState.hidden = true;
    if (detailPanel) detailPanel.hidden = false;
    if (!visibleIds.includes(activeId)) {
      renderDataset(visibleIds[0]);
    }
  }

  for (const btn of selectBtns) {
    btn.addEventListener("click", () => {
      const id = btn.dataset.benchId;
      if (id && BENCHMARK_CATALOG[id]) renderDataset(id);
    });
  }

  if (modeFilter) modeFilter.addEventListener("change", applyFilters);
  if (scaleFilter) scaleFilter.addEventListener("change", applyFilters);
  if (searchInput) searchInput.addEventListener("input", applyFilters);
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      if (modeFilter) modeFilter.value = "all";
      if (scaleFilter) scaleFilter.value = "all";
      if (searchInput) searchInput.value = "";
      applyFilters();
    });
  }

  renderDataset("fake_1000");
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initBenchmarkExplorer, { once: true });
} else {
  initBenchmarkExplorer();
}
