export type GlossaryCategory =
  | 'Probability & Scoring'
  | 'Blocking & Comparisons'
  | 'Active Learning & Review'
  | 'Clustering & Evaluation';

export const GLOSSARY_CATEGORIES: readonly GlossaryCategory[] = [
  'Probability & Scoring',
  'Blocking & Comparisons',
  'Active Learning & Review',
  'Clustering & Evaluation',
] as const;

export interface GlossaryEntry {
  readonly key: string;
  readonly title: string;
  readonly category: GlossaryCategory;
  readonly definition: string;
  readonly detail?: string | undefined;
  readonly goodLooksLike: string;
}

export const GLOSSARY_ENTRIES: readonly GlossaryEntry[] = [
  {
    key: 'match_weight',
    title: 'Match Weight (log2 Bayes Factor)',
    category: 'Probability & Scoring',
    definition:
      'The evidence score for a match. Positive weights increase match confidence; negative weights provide evidence against a match.',
    detail: 'Weight = log2(m / u).',
    goodLooksLike:
      'Distinctive exact matches contribute +6.0 to +12.0 weight points, while null levels remain neutral at 0.0.',
  },
  {
    key: 'm_probability',
    title: 'm Probability',
    category: 'Probability & Scoring',
    definition:
      'The probability that two records have this comparison level given that they truly represent the SAME entity.',
    detail: 'P(Level | True Match).',
    goodLooksLike:
      'Exact-match levels typically sit between 0.700 and 0.990 depending on typographical noise and missingness.',
  },
  {
    key: 'u_probability',
    title: 'u Probability',
    category: 'Probability & Scoring',
    definition:
      'The probability that two records have this comparison level by pure random chance (different entities).',
    detail: 'P(Level | Non-Match).',
    goodLooksLike:
      'High-cardinality fields show small u values (< 0.001); broad fields such as city or birth year have larger u values.',
  },
  {
    key: 'bayes_factor',
    title: 'Bayes Factor',
    category: 'Probability & Scoring',
    definition: 'The ratio of the m probability to the u probability (m / u).',
    detail: 'BF = m / u.',
    goodLooksLike:
      'BF > 1.0 supports a match, BF = 1.0 is neutral, and BF < 1.0 penalizes disagreeing field values.',
  },
  {
    key: 'term_frequency',
    title: 'Term-Frequency (TF) Adjustment',
    category: 'Probability & Scoring',
    definition:
      'Adjusts match weights based on the rarity of specific values. Rare names give higher match evidence than common names.',
    detail: 'TF adjustment = log2(u_exact / f(value)^2).',
    goodLooksLike:
      'Enabled on skewed name, surname, or postcode columns so rare values outweigh high-frequency defaults.',
  },
  {
    key: 'blocking_rule',
    title: 'Blocking Rule',
    category: 'Blocking & Comparisons',
    definition:
      'An indexed equality constraint that selects candidate record pairs to compare, avoiding the N^2 Cartesian product.',
    detail: 'E.g., l.first_name = r.first_name.',
    goodLooksLike:
      '2 to 5 complementary equi-join rules keeping total candidate pairs well below 50,000,000 without single-value skew.',
  },
  {
    key: 'comparison_level',
    title: 'Comparison Level',
    category: 'Blocking & Comparisons',
    definition:
      'A mutually exclusive categorization of similarity between two field values (e.g., exact match, Jaro-Winkler > 0.88, null).',
    goodLooksLike:
      'Ordered from sentinel-hoisted null level and exact match down to fuzzy thresholds and a catch-all ELSE level.',
  },
  {
    key: 'dedupe_only',
    title: 'Dedupe Only',
    category: 'Blocking & Comparisons',
    definition: 'Link mode searching for duplicates within a single dataset snapshot.',
    goodLooksLike:
      'One clean input source with a unique identifier column and normalized comparison attributes.',
  },
  {
    key: 'link_only',
    title: 'Link Only',
    category: 'Blocking & Comparisons',
    definition:
      'Link mode matching records across two distinct datasets without searching for internal duplicates.',
    goodLooksLike:
      'Two internally deduplicated sources with aligned column mappings and shared normalization rules.',
  },
  {
    key: 'link_and_dedupe',
    title: 'Link & Dedupe',
    category: 'Blocking & Comparisons',
    definition:
      'Link mode that simultaneously links records across multiple datasets and resolves duplicates within each dataset.',
    goodLooksLike:
      'Harmonized column mappings and consistent semantic types across every participating source table.',
  },
  {
    key: 'em_training',
    title: 'Expectation Maximisation (EM)',
    category: 'Active Learning & Review',
    definition:
      'An unsupervised algorithm that estimates m and u probabilities iteratively without labels.',
    goodLooksLike:
      '2 to 4 independent training blocking rules so every comparison column is left unblocked in at least one session.',
  },
  {
    key: 'dirichlet_shrinkage',
    title: 'Dirichlet-Multinomial Shrinkage',
    category: 'Active Learning & Review',
    definition:
      'Regularizes human-labeled m-probability updates toward the unsupervised EM prior with concentration alpha_0 = 20.0 so small review batches cannot collapse weights.',
    detail: 'm_hat = (n_pos + 20.0 * m_em) / (N_pos + 20.0).',
    goodLooksLike:
      'Smooth, bounded m-probability updates during early 10-record clerical rounds without extreme 0 or 1 swings.',
  },
  {
    key: 'pool_flip_rate',
    title: 'Pool Flip Rate',
    category: 'Active Learning & Review',
    definition:
      'The fraction of pairs in the 200,000-row +/-6 weight-band reservoir pool whose match classification flips after retraining a review round.',
    detail: 'Stop suggested when pool_flip_rate < 0.01 across 2 consecutive rounds.',
    goodLooksLike:
      'Falls below 1.0% (0.010) for two consecutive rounds with threshold drift <= 3.0 weight points.',
  },
  {
    key: 'threshold',
    title: 'Match Weight Threshold',
    category: 'Clustering & Evaluation',
    definition:
      'The cutoff score above which pairs are classified as candidate links and fed into clustering.',
    goodLooksLike:
      'Selected on the precision-recall curve to balance false merges against missed links (commonly +2.0 to +6.0).',
  },
  {
    key: 'cluster',
    title: 'Entity Cluster',
    category: 'Clustering & Evaluation',
    definition:
      'A group of connected records resolved into a single canonical entity via connected-components clustering.',
    goodLooksLike:
      'High internal edge density (>= 0.60) without weak single-edge bridges chaining distinct entities together.',
  },
  {
    key: 'hairball_gate',
    title: 'Oversized Hairball Gate',
    category: 'Clustering & Evaluation',
    definition:
      'A graph-topology safeguard that flags connected components exceeding 500 records or 5,000 edges (is_oversized_hairball = true) before igraph density metrics run.',
    detail: 'Clusters > 500 nodes or > 5,000 edges bypass O(V^2) igraph metrics and surface for clerical bridge inspection.',
    goodLooksLike:
      'Zero oversized hairball clusters (> 500 nodes or > 5,000 edges) at the applied decision threshold.',
  },
  {
    key: 'b_cubed',
    title: 'Extended B-Cubed (B³)',
    category: 'Clustering & Evaluation',
    definition:
      'An entity resolution evaluation metric that calculates cluster-level precision, recall, and F1 in O(N) SQL.',
    detail: 'Measures cluster precision, recall, F1, F0.5, and F2.',
    goodLooksLike:
      'B³ F1 >= 0.900 closely tracking pairwise F1; a wide divergence flags giant false-merge clusters distorting pairwise counts.',
  },
];

const GLOSSARY_BY_KEY: Readonly<Record<string, GlossaryEntry>> = Object.fromEntries(
  GLOSSARY_ENTRIES.map((entry) => [entry.key, entry]),
);

const KEY_ALIASES: Readonly<Record<string, string>> = {
  b3: 'b_cubed',
  'b³': 'b_cubed',
  extended_b_cubed: 'b_cubed',
  flip_rate: 'pool_flip_rate',
  oversized_hairball: 'hairball_gate',
};

export function normalizeGlossaryKey(term: string): string {
  const normalized = term.trim().toLowerCase().replace(/[\s-]+/g, '_');
  return KEY_ALIASES[normalized] ?? normalized;
}

export function resolveGlossaryEntry(term: string): GlossaryEntry | undefined {
  const key = normalizeGlossaryKey(term);
  return key ? GLOSSARY_BY_KEY[key] : undefined;
}
