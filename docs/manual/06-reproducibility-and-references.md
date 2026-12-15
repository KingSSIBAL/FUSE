# 06. Reproducibility (`NFR-R3`) & APA 7th Edition References

## 1. `NFR-R3` Seed Reproducibility Contract

FUSE enforces deterministic execution across project restarts, row insertion order, and `PYTHONHASHSEED` randomization:

- **Integer Project Seed (Including `seed=0`):** Every `.fuse` project stores an integer `seed >= 0` in `meta.draft_config_json` (default `42`). `resolve_project_seed` accepts **`seed=0`** without falling back to `42` (`422` for negative values).
- **`PYTHONHASHSEED`-Independence:** Semantic type tie-breaking, profile placeholder/junk ordering (`ORDER BY c DESC, 1 ASC`), DuckDB `USING SAMPLE ... REPEATABLE (<seed>)`, and `derive_table_sample_seed(seed, index)` (BLAKE2b per-table seed derivation for `unlinkables_chart`) are invariant to `PYTHONHASHSEED`. Combined with SQL `ORDER BY` tie-breakers on `preview_scored_pairs`, `get_cluster_detail`, `auto_label_round`, and `review_rounds` fallback queues, they produce bit-for-bit identical output across arbitrary `PYTHONHASHSEED` values and reversed input row order (verified in `engine/tests/unit/test_seed_reproducibility.py`).
- **GUILD / UK-RAP-AQUA Provenance:** `build_uk_rap_provenance()` records the resolved `seed`, DuckDB version, Splink version, and a 16-character SHA-256 `settings_hash16` inside `ModelVersion` metadata and model-package exports.
- **Upstream Splink 5 EM Sampling Caveat:** `estimate_u_using_random_sampling` accepts and receives FUSE's explicit `seed`. However, in Splink `5.0.0`, `estimate_parameters_using_expectation_maximisation` downsamples records when `record_sample_proportion < 1.0` (used by default when total input rows `> 500,000`) via an upstream DuckDB SQL query that does **not** expose a `seed` parameter. Full-data EM (`total_rows <= 500,000` or `record_sample_proportion = 1.0`) is deterministic end-to-end; when `record_sample_proportion < 1.0`, minor stochastic variation in upstream EM sub-sampling may occur across runs unless a fixed-seed pre-sample is used.
- **Formal & Monte Carlo Mathematical Verification:** Re-run `just verify-formal` (`tools/verify_math_formal.py`, run via ephemeral `uv --with` without adding production dependencies) to reproduce the 4-pillar `21/21` formal certificate in [`docs/perf/math_formal_cert.json`](../perf/math_formal_cert.json). The certificate covers non-vacuous Z3 SMT proofs, exact finite-universe enumeration & minimax FWER, SymPy algebraic/KKT certificates, and `mpmath`/`scipy`/`networkx` reference oracles; it embeds a `git_commit` and 14 LF-normalized `source_sha256` freshness hashes of the verified production math modules, and `--offline` asserts deterministic execution with no network calls. Run `uv run --directory engine python ../tools/verify_math_mc.py` to reproduce the `7/7` `R = 10,000` Monte Carlo verification artifact in [`docs/perf/math_mc_10k.json`](../perf/math_mc_10k.json).

---

## 2. References (APA 7th Edition)

Amigó, E., Gonzalo, J., Artiles, J., & Verdejo, F. (2009). A comparison of extrinsic clustering evaluation metrics based on formal constraints. *Information Retrieval*, *12*(4), 461–486. https://doi.org/10.1007/s10791-008-9066-8

Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2025). Learn then test: Calibrating predictive algorithms to achieve risk control. *The Annals of Applied Statistics*, *19*(2), 1641–1662. https://doi.org/10.1214/24-AOAS1998

Bagga, A., & Baldwin, B. (1998). Algorithms for scoring coreference chains. In *Proceedings of the First International Conference on Language Resources and Evaluation (LREC): The Linguistic Coreference Workshop* (pp. 563–566).

Barnard, J., & Rubin, D. B. (1999). Small-sample degrees of freedom with multiple imputation. *Biometrika*, *86*(4), 948–955. https://doi.org/10.1093/biomet/86.4.948

Bohannon, P., Fan, W., Flaster, M., & Rastogi, R. (2005). A cost-based model and effective heuristic for repairing constraints by value modification. In *Proceedings of the 2005 ACM SIGMOD International Conference on Management of Data* (pp. 143–154). ACM. https://doi.org/10.1145/1066157.1066175

Boyd, K., Eng, K. H., & Page, C. D. (2013). Area under the precision-recall curve: Point estimates and confidence intervals. In *Machine Learning and Knowledge Discovery in Databases: ECML PKDD 2013* (pp. 451–466). Springer. https://doi.org/10.1007/978-3-642-40994-3_29

Cappé, O., & Moulines, É. (2009). On-line expectation–maximization algorithm for latent data models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, *71*(3), 593–613. https://doi.org/10.1111/j.1467-9868.2009.00698.x

Charikar, M. S. (2002). Similarity estimation techniques from rounding algorithms. In *Proceedings of the 34th Annual ACM Symposium on Theory of Computing* (pp. 380–388). ACM. https://doi.org/10.1145/509907.509965

Christen, P. (2008a). Febrl – A freely available record linkage system with a graphical user interface. In *Proceedings of the Second Australasian Workshop on Health Data and Knowledge Management (HDKM 2008)* (CRPIT Vol. 80, pp. 17–25).

Christen, P. (2008b). Febrl – An open source data cleaning, deduplication and record linkage system with a graphical user interface. In *Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1065–1068). ACM. https://doi.org/10.1145/1401890.1402020

Christen, P. (2012). *Data matching: Concepts and techniques for record linkage, entity resolution, and duplicate detection*. Springer. https://doi.org/10.1007/978-3-642-31164-2

Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, *26*(4), 404–413. https://doi.org/10.1093/biomet/26.4.404

Cohen, J. (2008). *Trusses: Cohesive subgraphs for social network analysis* [Technical report]. National Security Agency.

Csárdi, G., & Nepusz, T. (2006). The igraph software package for complex network research. *InterJournal*, *Complex Systems*, 1695. https://igraph.org

Csiszár, I. (1975). *I*-divergence geometry of probability distributions and minimization problems. *The Annals of Probability*, *3*(1), 146–158. https://doi.org/10.1214/aop/1176996454

Davis, J., & Goadrich, M. (2006). The relationship between precision-recall and ROC curves. In *Proceedings of the 23rd International Conference on Machine Learning* (pp. 233–240). ACM. https://doi.org/10.1145/1143844.1143874

Fellegi, I. P., & Sunter, A. B. (1969). A theory for record linkage. *Journal of the American Statistical Association*, *64*(328), 1183–1210. https://doi.org/10.1080/01621459.1969.10501049

Good, I. J. (1950). *Probability and the weighing of evidence*. Charles Griffin & Company.

Horvitz, D. G., & Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, *47*(260), 663–685. https://doi.org/10.1080/01621459.1952.10483446

Jaro, M. A. (1989). Advances in record-linkage methodology as applied to matching the 1985 census of Tampa, Florida. *Journal of the American Statistical Association*, *84*(406), 414–420. https://doi.org/10.1080/01621459.1989.10478785

Jonker, R., & Volgenant, A. (1987). A shortest augmenting path algorithm for dense and sparse linear assignment problems. *Computing*, *38*(4), 325–340. https://doi.org/10.1007/BF02278710

Kish, L. (1965). *Survey sampling*. John Wiley & Sons.

Korn, E. L., & Graubard, B. I. (1998). Confidence intervals for proportions with small expected number of positive counts estimated from survey data. *Survey Methodology*, *24*(2), 193–201. https://www150.statcan.gc.ca/n1/pub/12-001-x/1998002/article/4356-eng.pdf

Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, *2*(1–2), 83–97. https://doi.org/10.1002/nav.3800020109

Kull, M., Silva Filho, T., & Flach, P. (2017). Beta calibration: A well-founded and easily implemented improvement on logistic calibration for binary classifiers. In *Proceedings of the 20th International Conference on Artificial Intelligence and Statistics* (PMLR Vol. 54, pp. 623–631).

Lagarias, J. C., Reeds, J. A., Wright, M. H., & Wright, P. E. (1998). Convergence properties of the Nelder–Mead simplex method in low dimensions. *SIAM Journal on Optimization*, *9*(1), 112–147. https://doi.org/10.1137/S1052623496303470

Linacre, R., Lindsay, S., Manassis, T., Slade, Z., Hepworth, T., Kennedy, R., & Bond, A. (2022). Splink: Free software for probabilistic record linkage at scale. *International Journal of Population Data Science*, *7*(3). https://doi.org/10.23889/ijpds.v7i3.1794

Manski, C. F. (1990). Nonparametric bounds on treatment effects. *The American Economic Review*, *80*(2), 319–323. https://www.jstor.org/stable/2006592

Marchant, N. G., & Rubinstein, B. I. P. (2017). In search of an entity resolution OASIS: Optimal asymptotic sequential importance sampling. *Proceedings of the VLDB Endowment*, *10*(11), 1322–1333. https://doi.org/10.14778/3137628.3137642

Newcombe, H. B., Kennedy, J. M., Axford, S. J., & James, A. P. (1959). Automatic linkage of vital records. *Science*, *130*(3381), 954–959. https://doi.org/10.1126/science.130.3381.954

Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021). Confident learning: Estimating uncertainty in dataset labels. *Journal of Artificial Intelligence Research*, *70*, 1373–1411. https://doi.org/10.1613/jair.1.12125

Pandeva, T., Bakker, T., Naesseth, C. A., & Forré, P. (2024). E-valuating classifier two-sample tests. *Transactions on Machine Learning Research*. https://openreview.net/forum?id=dwFRov8xhr

Papadakis, G., Koutrika, G., Palpanas, T., & Nejdl, W. (2014). Meta-blocking: Taking entity resolution to the next level. *IEEE Transactions on Knowledge and Data Engineering*, *26*(8), 1946–1960. https://doi.org/10.1109/TKDE.2013.54

Papadakis, G., Svirsky, J., Gal, A., & Palpanas, T. (2016). Comparative analysis of approximate blocking techniques for entity resolution. *Proceedings of the VLDB Endowment*, *9*(9), 684–695. https://doi.org/10.14778/2947618.2947624

Raasveldt, M., & Mühleisen, H. (2019). DuckDB: An embeddable analytical database. In *Proceedings of the 2019 International Conference on Management of Data* (pp. 1981–1984). ACM. https://doi.org/10.1145/3299869.3320212

Rubin, D. B. (1987). *Multiple imputation for nonresponse in surveys*. John Wiley & Sons. https://doi.org/10.1002/9780470316696

Tarjan, R. E. (1974). A note on finding the bridges of a graph. *Information Processing Letters*, *2*(6), 160–161. https://doi.org/10.1016/0020-0190(74)90003-9

Traag, V. A., Van Dooren, P., & Nesterov, Y. (2011). Narrow scope for resolution-limit-free community detection. *Physical Review E*, *84*(1), 016114. https://doi.org/10.1103/PhysRevE.84.016114

Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden: Guaranteeing well-connected communities. *Scientific Reports*, *9*(1), 5233. https://doi.org/10.1038/s41598-019-41695-z

Vitter, J. S. (1985). Random sampling with a reservoir. *ACM Transactions on Mathematical Software*, *11*(1), 37–57. https://doi.org/10.1145/3147.3165

Wang, J., & Cheng, J. (2012). Truss decomposition in massive networks. *Proceedings of the VLDB Endowment*, *5*(9), 812–823. https://doi.org/10.14778/2311906.2311909

Waudby-Smith, I., & Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, *86*(1), 1–27. https://doi.org/10.1093/jrsssb/qkad009

Wendell, J. P., & Schmee, J. (1996). Exact inference for proportions from a stratified finite population. *Journal of the American Statistical Association*, *91*(434), 825–830. https://doi.org/10.1080/01621459.1996.10476950

Winkler, W. E. (1990). String comparator metrics and enhanced decision rules in the Fellegi-Sunter model of record linkage. In *Proceedings of the Section on Survey Research Methods* (pp. 354–359). American Statistical Association. https://eric.ed.gov/?id=ED325505

Woodruff, R. S. (1971). A simple method for approximating the variance of a complicated estimate. *Journal of the American Statistical Association*, *66*(334), 411–414. https://doi.org/10.1080/01621459.1971.10482279
