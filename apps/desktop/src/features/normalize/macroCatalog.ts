export type MacroStepType =
  | 'trim_whitespace'
  | 'uax15_nfkc'
  | 'case_transform'
  | 'strip_diacritics'
  | 'synonym_lookup'
  | 'null_if'
  | 'collapse_whitespace'
  | 'regex_replace'
  | 'date_iso'
  | 'phone_e164'
  | 'email_rfc5321'
  | 'token_sort'
  | 'double_metaphone'
  | 'soundex'
  | 'strip_dba_boilerplate'
  | 'rare_token_idf'
  | 'org_simhash_128'
  | 'custom_sql';

export interface MacroStepConfig {
  id: string;
  stepType: MacroStepType;
  label: string;
  enabled: boolean;
  params?: Record<string, unknown> | undefined;
}

export interface MacroPreset {
  stepType: MacroStepType;
  label: string;
  description: string;
  defaultParams?: Record<string, unknown> | undefined;
  quickChip?: boolean | undefined;
}

export interface ColumnNormalizationMeta {
  sources: string[];
  semanticType?: string | undefined;
  derivedFrom?: string | undefined;
}

export const MACRO_STEP_CATALOG: readonly MacroPreset[] = [
  {
    stepType: 'trim_whitespace',
    label: 'Trim Whitespace',
    description: 'Strip leading and trailing spaces',
    quickChip: true,
  },
  {
    stepType: 'uax15_nfkc',
    label: 'Clean Unicode',
    description: 'Normalize Unicode compatibility & zero-width chars',
    quickChip: true,
  },
  {
    stepType: 'case_transform',
    label: 'Case Transform (Lower)',
    description: 'Convert text to lowercase, UPPERCASE, or Title Case',
    defaultParams: { case: 'lower' },
    quickChip: true,
  },
  {
    stepType: 'strip_diacritics',
    label: 'Strip Diacritics',
    description: 'Remove accents (e.g. é → e, ñ → n)',
    quickChip: true,
  },
  {
    stepType: 'synonym_lookup',
    label: 'Synonym Lookup',
    description: 'Replace nicknames or suffixes with canonical form',
    defaultParams: { category: 'company_suffixes' },
    quickChip: true,
  },
  {
    stepType: 'null_if',
    label: 'Nullify Empty / Junk',
    description: 'Convert empty strings or placeholders to NULL',
    defaultParams: { values: '""' },
    quickChip: true,
  },
  {
    stepType: 'collapse_whitespace',
    label: 'Collapse Whitespace',
    description: 'Replace multiple internal spaces with a single space',
  },
  {
    stepType: 'regex_replace',
    label: 'Regex Replace',
    description: 'Replace pattern matches using regular expressions',
    defaultParams: { pattern: '[^a-zA-Z0-9\\s]', replacement: '' },
  },
  {
    stepType: 'date_iso',
    label: 'Standardize Date',
    description: 'Parse dates into standard YYYY-MM-DD format',
  },
  {
    stepType: 'phone_e164',
    label: 'Standardize Phone',
    description: 'Standardize phone numbers with country dial code',
    defaultParams: { country: 'US' },
  },
  {
    stepType: 'email_rfc5321',
    label: 'Standardize Email',
    description: 'Lowercase, trim, and optionally strip +tags',
    defaultParams: { strip_tag: 'false' },
  },
  {
    stepType: 'token_sort',
    label: 'Token Sort',
    description: 'Sort words alphabetically into a derived _sorted column',
  },
  {
    stepType: 'double_metaphone',
    label: 'Double Metaphone',
    description: 'Compute phonetic encoding into a derived _dmeta column',
  },
  {
    stepType: 'soundex',
    label: 'Soundex',
    description: 'Compute 4-character Soundex code into a derived _soundex column',
  },
  {
    stepType: 'strip_dba_boilerplate',
    label: 'Strip DBA Boilerplate',
    description: 'Strip trailing DBA, D/B/A, doing business under/as, and T/A clauses in-place',
  },
  {
    stepType: 'rare_token_idf',
    label: 'Rare-Token IDF',
    description: 'Extract top-2 rare tokens (2 <= df <= 200) into _rare_tokens for arrays_to_explode blocking',
  },
  {
    stepType: 'org_simhash_128',
    label: 'Org SimHash (S2_br)',
    description: 'Multi-token org/company names only: compute 128-bit signature into a derived _s2br column',
  },
];

export const STEP_DEFAULT_LABELS: Record<MacroStepType, string> = {
  ...(Object.fromEntries(MACRO_STEP_CATALOG.map((p) => [p.stepType, p.label])) as Record<MacroStepType, string>),
  custom_sql: 'Custom SQL Expression',
};

export const STEP_DESCRIPTIONS: Record<MacroStepType, string> = {
  ...(Object.fromEntries(MACRO_STEP_CATALOG.map((p) => [p.stepType, p.description])) as Record<MacroStepType, string>),
  custom_sql: 'Evaluate custom DuckDB SQL on {col}',
};

export const DERIVED_STEP_SUFFIX: Partial<Record<MacroStepType, string>> = {
  double_metaphone: '_dmeta',
  soundex: '_soundex',
  token_sort: '_sorted',
  rare_token_idf: '_rare_tokens',
  org_simhash_128: '_s2br',
};

const FE_TO_BE: Partial<Record<MacroStepType, string>> = {
  trim_whitespace: 'trim',
  uax15_nfkc: 'nfkc',
  case_transform: 'lower',
  strip_diacritics: 'strip_accents',
  synonym_lookup: 'synonym_replace',
};

const ALIAS_GROUPS: ReadonlyArray<[MacroStepType, string[]]> = [
  ['trim_whitespace', ['trim', 'strip', 'trim_whitespace']],
  ['uax15_nfkc', ['nfkc', 'clean_unicode', 'unicode_normalize', 'uax15_nfkc']],
  ['case_transform', ['lower', 'lowercase', 'upper', 'uppercase', 'title', 'titlecase', 'capitalize', 'case_transform']],
  ['synonym_lookup', ['synonym_replace', 'synonyms', 'replace_synonyms', 'synonym_lookup']],
  ['strip_diacritics', ['strip_accents', 'strip_diacritics', 'unaccent']],
  ['null_if', ['null_if', 'null_junk']],
  ['collapse_whitespace', ['collapse_whitespace', 'collapse_spaces', 'clean_spaces']],
  ['regex_replace', ['regex_replace', 'replace_regex', 'regex_sub']],
  ['date_iso', ['date_iso', 'date_parse', 'date_standardize']],
  ['phone_e164', ['phone_e164', 'phone', 'phone_standardize', 'e164']],
  ['email_rfc5321', ['email_rfc5321', 'email', 'email_standardize', 'rfc5321']],
  ['token_sort', ['token_sort', 'string_sort', 'sorted_tokens']],
  ['double_metaphone', ['double_metaphone', 'dmeta']],
  ['soundex', ['soundex']],
  ['strip_dba_boilerplate', ['strip_dba_boilerplate', 'strip_dba', 'dba_strip']],
  ['rare_token_idf', ['rare_token_idf', 'idf_rare_tokens', 'b1_idf']],
  ['org_simhash_128', ['org_simhash_128', 'simhash_128', 's2_br']],
  ['custom_sql', ['custom_sql']],
];

const BE_TO_FE: Record<string, MacroStepType> = Object.fromEntries(
  ALIAS_GROUPS.flatMap(([fe, ks]) => ks.map((k) => [k, fe])),
);

export const SELECT_PARAMS: Partial<
  Record<MacroStepType, { key: string; label: string; aria: string; def: string; data: string[] }>
> = {
  case_transform: { key: 'case', label: 'Target case:', aria: 'Case transform mode', def: 'lower', data: ['lower', 'upper', 'title'] },
  synonym_lookup: {
    key: 'category',
    label: 'Domain:',
    aria: 'Synonym library domain',
    def: 'company_suffixes',
    data: ['company_suffixes', 'person_names', 'address_terms', 'project_custom'],
  },
  phone_e164: {
    key: 'country',
    label: 'Country:',
    aria: 'Phone default country',
    def: 'US',
    data: ['US', 'GB', 'AU', 'DE', 'FR', 'IN', 'SG', 'PH'],
  },
  email_rfc5321: { key: 'strip_tag', label: 'Plus tag:', aria: 'Strip email plus tag', def: 'false', data: ['false', 'true'] },
};

const cloneParamVal = (v: unknown): unknown =>
  Array.isArray(v)
    ? [...(v as unknown[])]
    : v !== null && typeof v === 'object'
      ? { ...(v as Record<string, unknown>) }
      : v;

export const cloneParams = (p?: Record<string, unknown>): Record<string, unknown> =>
  Object.fromEntries(
    Object.entries(p ?? {})
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => [k, cloneParamVal(v)]),
  );

export const paramStr = (v: unknown, fb = ''): string =>
  typeof v === 'string' ? v : typeof v === 'number' || typeof v === 'boolean' ? String(v) : fb;

export function serializeStepForBackend(s: Pick<MacroStepConfig, 'stepType' | 'enabled' | 'params'>): {
  type: string;
  enabled: boolean;
  params: Record<string, unknown>;
} {
  const raw = cloneParams(s.params);
  const type =
    s.stepType === 'case_transform'
      ? raw.case === 'upper'
        ? 'upper'
        : raw.case === 'title'
          ? 'title'
          : 'lower'
      : (FE_TO_BE[s.stepType] ?? s.stepType);
  if (s.stepType !== 'null_if') return { type, enabled: s.enabled, params: raw };
  if (Array.isArray(raw.values)) {
    return { type, enabled: s.enabled, params: { ...raw, values: (raw.values as unknown[]).map(String) } };
  }
  const valStr = typeof raw.values === 'string' ? raw.values : '';
  return {
    type,
    enabled: s.enabled,
    params: {
      ...raw,
      values: !valStr.trim()
        ? ['']
        : valStr.split(',').map((p) => {
            const t = p.trim();
            return t === '""' || t === "''" ? '' : t;
          }),
    },
  };
}

export function parseRawMacroStep(s: unknown, idx: number): MacroStepConfig {
  const step = s as Record<string, unknown>;
  const rawParams = (step.params as Record<string, unknown> | undefined) ?? {};
  const rawType = typeof step.type === 'string' && step.type ? step.type : 'custom_sql';
  const stepType = BE_TO_FE[rawType.trim().toLowerCase()] ?? (rawType as MacroStepType);
  const params = cloneParams(rawParams);
  if (stepType === 'null_if' && Array.isArray(rawParams.values)) {
    params.values = (rawParams.values as unknown[]).map((x) => (x === '' ? '""' : String(x))).join(', ');
  }
  if (stepType === 'case_transform' && typeof params.case !== 'string') {
    const lw = rawType.toLowerCase();
    params.case = lw.startsWith('upper') ? 'upper' : lw.startsWith('title') || lw === 'capitalize' ? 'title' : 'lower';
  }
  if (
    stepType === 'synonym_lookup' &&
    ((!params.category && !params.mapping) || params.category === 'given_names')
  ) {
    params.category = params.category === 'given_names' ? 'person_names' : 'company_suffixes';
  }
  return {
    id: typeof step.id === 'string' && step.id ? step.id : `step_${String(idx)}`,
    stepType,
    label:
      typeof step.label === 'string' && step.label ? step.label : (STEP_DEFAULT_LABELS[stepType] ?? rawType),
    enabled: typeof step.enabled === 'boolean' ? step.enabled : true,
    params,
  };
}

const TERMINAL_STEP_TYPES = new Set<MacroStepType>(['double_metaphone', 'rare_token_idf', 'org_simhash_128']);

export const isTerminalMacroStep = (stepType: MacroStepType): boolean => TERMINAL_STEP_TYPES.has(stepType);

export const hasInvalidPostDmeta = (list: MacroStepConfig[]): boolean => {
  let seenTerminal = false;
  for (const s of list) {
    if (!s.enabled) continue;
    if (seenTerminal) return true;
    if (isTerminalMacroStep(s.stepType)) seenTerminal = true;
  }
  return false;
};
