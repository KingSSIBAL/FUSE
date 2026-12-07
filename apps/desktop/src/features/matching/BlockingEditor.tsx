import React, { useState, useEffect, useCallback, useRef, useMemo } from 'react';
import type { Field, RuleGroupType } from 'react-querybuilder';
import 'react-querybuilder/dist/query-builder.css';
import { Alert, Button, Card, Group, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { AlertTriangle, Filter, Trash2, Wand2 } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  analyseBlockingRulesApiV1BlockingAnalysePost,
  getBlockingSuggestionsApiV1BlockingSuggestionsGet,
  getProjectConfigApiV1ProjectsConfigGet,
  listBlockingRulesApiV1BlockingRulesGet,
  saveBlockingRulesApiV1BlockingRulesPut,
  validateBlockingRuleEndpointApiV1BlockingValidatePost,
} from '@/api/generated/endpoints';
import type { BlockingRule, BlockingSuggestion, ComparisonConfig, MacroDefinition } from '@/api/generated/model';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
import { VegaChart } from '@/charts/VegaChart';
import { hasVegaSpecData } from '@/charts/fuseVegaTheme';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { SortableList } from '@/components/common/SortableList';
import { isGroundTruthOrInternalColumn, markDownstreamStale, useProjectColumns } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { BlockingComposerCard } from './BlockingComposerCard';
import { BlockingRuleCard } from './BlockingRuleCard';
import {
  type BlockingRuleItem,
  branchReferencesColumn,
  detectRareTokenJwWarning,
  escapeSqlIdentifier,
  isChartSpecRecord,
  mapRawBlockingRules,
  queryToBlockingSql,
  sanitizeRuleFields,
} from './blockingRuleSql';
import { MetablockingPanel } from './MetablockingPanel';

export function BlockingEditor({ disabled = false }: { disabled?: boolean | undefined } = {}): React.JSX.Element {
  const { client } = useEngine();
  const projectCols = useProjectColumns(client);
  const totalRows = useUIStore((s) => s.projectMetadata?.totalRows);
  const linkMode = useUIStore((s) => s.projectMetadata?.linkMode);
  const [rules, setRules] = useState<BlockingRuleItem[]>([]);
  const rulesRef = useRef<BlockingRuleItem[]>(rules);
  rulesRef.current = rules;
  const ruleIdSeqRef = useRef(0);
  const serverCartesianSetRef = useRef(false);
  const [cartesianTotal, setCartesianTotal] = useState(0);
  const [cumulativePairs, setCumulativePairs] = useState<number | null>(null);
  const [chartSpec, setChartSpec] = useState<Record<string, unknown> | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [customExplodeCols, setCustomExplodeCols] = useState<string[]>([]);
  const [sqlMode, setSqlMode] = useState(false);
  const [projectComparisons, setProjectComparisons] = useState<ComparisonConfig[]>([]);
  const [projectMacros, setProjectMacros] = useState<MacroDefinition[]>([]);

  const allCols = useMemo(() => {
    const set = new Set<string>(projectCols.filter((c) => !isGroundTruthOrInternalColumn(c)));
    for (const r of rules) {
      for (const m of r.sql.matchAll(/\b[lr]\.(?:"([^"]+)"|([a-zA-Z0-9_]+))/g)) {
        const col = m[1] ?? m[2];
        if (col && !isGroundTruthOrInternalColumn(col)) set.add(col);
      }
    }
    return Array.from(set);
  }, [projectCols, rules]);

  const fields = useMemo<Field[]>(() => allCols.map((c) => ({ name: c, label: c })), [allCols]);
  const initialCol = allCols.includes('first_name') ? 'first_name' : (allCols[0] ?? '');
  const [customSql, setCustomSql] = useState(() =>
    initialCol ? `l."${escapeSqlIdentifier(initialCol)}" = r."${escapeSqlIdentifier(initialCol)}"` : '',
  );
  const customSqlModifiedRef = useRef(false);
  const [query, setQuery] = useState<RuleGroupType>(() => ({
    combinator: 'and',
    rules: [{ field: initialCol, operator: 'exact', value: '' }],
  }));
  const analysisSeqRef = useRef(0);
  const saveSeqRef = useRef(0);
  const committedSeqRef = useRef(0);
  const committedRulesRef = useRef<BlockingRuleItem[]>([]);
  const rolledBackSeqRef = useRef(0);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    analysisSeqRef.current += 1;
    saveSeqRef.current += 1;
    committedSeqRef.current = saveSeqRef.current;
    committedRulesRef.current = [];
    rolledBackSeqRef.current = 0;
    rulesRef.current = [];
    serverCartesianSetRef.current = false;
    setRules([]);
    setCartesianTotal(0);
    setCumulativePairs(null);
    setChartSpec(null);
    setAnalysisError(null);
    setCustomExplodeCols([]);
    setProjectComparisons([]);
    setProjectMacros([]);
    customSqlModifiedRef.current = false;
  });

  useEffect(() => () => { analysisSeqRef.current += 1; }, []);

  useEffect(() => {
    const first = allCols[0];
    if (!first) return;
    const fallbackCol = allCols.includes(initialCol) ? initialCol : first;

    setQuery((prev) => {
      if (prev.rules.length === 0) return { ...prev, rules: [{ field: fallbackCol, operator: 'exact', value: '' }] };
      const sanitized = sanitizeRuleFields(prev.rules, allCols, fallbackCol);
      return sanitized.changed ? { ...prev, rules: sanitized.rules } : prev;
    });

    if (!customSqlModifiedRef.current) {
      setCustomSql((prev) => {
        const m = /^l\."((?:""|[^"])+)" = r\."(?:""|[^"])+"$/.exec(prev);
        const cur = m?.[1]?.replace(/""/g, '"');
        return cur && allCols.includes(cur)
          ? prev
          : `l."${escapeSqlIdentifier(fallbackCol)}" = r."${escapeSqlIdentifier(fallbackCol)}"`;
      });
    }
  }, [allCols, initialCol]);

  const validateSql = useCallback(async (sql: string) => {
    const trimmed = sql.trim();
    if (!trimmed) return { valid: false, normalizedRules: [] as string[], error: 'Blocking rule cannot be empty.' };
    if (!client) return { valid: true, normalizedRules: [trimmed], error: null };
    try {
      const res = unwrap(
        await validateBlockingRuleEndpointApiV1BlockingValidatePost({ rule_sql: trimmed }, { client }),
      );
      return {
        valid: res.valid,
        normalizedRules:
          Array.isArray(res.normalized_rules) && res.normalized_rules.length > 0 ? res.normalized_rules : [trimmed],
        error: res.error ?? null,
      };
    } catch {
      return { valid: false, normalizedRules: [] as string[], error: 'Unable to validate blocking SQL.' };
    }
  }, [client]);

  const runAnalysis = useCallback(async (target: BlockingRuleItem[]) => {
    const isProjectStale = captureGuard();
    const analysisSeq = ++analysisSeqRef.current;
    const valid = target.filter((r) => r.sql.trim() && r.isEquiJoinAnchored);
    if (!client || valid.length === 0) {
      setCumulativePairs(null);
      setChartSpec(null);
      setAnalysisError(null);
      return;
    }
    const targetEnabled = new Map(valid.map((r) => [r.id, r.enabled]));
    setAnalysisError(null);
    try {
      const res = unwrap(
        await analyseBlockingRulesApiV1BlockingAnalysePost(
          {
            rules: valid.map((r) => ({
              id: r.id,
              rule_sql: r.sql,
              description: r.description,
              enabled: r.enabled,
              arrays_to_explode: r.arraysToExplode ?? null,
            })),
          },
          { client },
        ),
      );
      if (isProjectStale() || analysisSeqRef.current !== analysisSeq || !res) return;
      setAnalysisError(null);
      if (Array.isArray(res.results)) {
        const byId = new Map(
          res.results
            .filter((i) => Boolean(i.rule_id))
            .map((i) => [
              i.rule_id,
              {
                pairCount: i.pair_count || 0,
                skewEstimate: typeof i.skew_estimate === 'number' ? i.skew_estimate : undefined,
              },
            ]),
        );
        const applyAnalysis = (r: BlockingRuleItem): BlockingRuleItem => {
          const entry = byId.get(r.id);
          if (!entry || r.enabled !== targetEnabled.get(r.id)) return r;
          return {
            ...r,
            cachedPairsCount: entry.pairCount,
            ...(entry.skewEstimate !== undefined ? { skewEstimate: entry.skewEstimate } : {}),
          };
        };
        setRules((prev) => {
          const next = prev.map(applyAnalysis);
          rulesRef.current = next;
          return next;
        });
        committedRulesRef.current = committedRulesRef.current.map(applyAnalysis);
      }
      const totalPossible =
        typeof res.total_possible_pairs === 'number'
          ? res.total_possible_pairs
          : typeof res.total_cartesian_pairs === 'number'
            ? res.total_cartesian_pairs
            : null;
      if (totalPossible !== null) {
        serverCartesianSetRef.current = true;
        setCartesianTotal(totalPossible);
      }
      setCumulativePairs(typeof res.cumulative_pair_count === 'number' ? res.cumulative_pair_count : null);
      setChartSpec(isChartSpecRecord(res.chart_spec) ? res.chart_spec : null);
    } catch (err: unknown) {
      if (isProjectStale() || analysisSeqRef.current !== analysisSeq) return;
      setCumulativePairs(null);
      setChartSpec(null);
      setAnalysisError(err instanceof Error && err.message ? err.message : 'Failed to analyse blocking rules.');
    }
  }, [captureGuard, client]);

  useEffect(() => {
    const isProjectStale = captureGuard();
    let cancelled = false;
    if (!client) return () => { cancelled = true; };
    void listBlockingRulesApiV1BlockingRulesGet({ client })
      .then(async (resp) => {
        const res = unwrap(resp) as Array<
          BlockingRule & { sql?: unknown; cached_pairs_count?: unknown; is_equi_join_anchored?: unknown }
        >;
        if (cancelled || isProjectStale() || !Array.isArray(res)) return;
        const loaded = mapRawBlockingRules(res);
        saveSeqRef.current += 1;
        committedSeqRef.current = saveSeqRef.current;
        committedRulesRef.current = loaded;
        rolledBackSeqRef.current = 0;
        rulesRef.current = loaded;
        setRules(loaded);
        if (loaded.length > 0 && !cancelled && !isProjectStale()) await runAnalysis(loaded);
      })
      .catch((err: unknown) => {
        if (!cancelled && !isProjectStale()) showToast.problem('Failed to load blocking rules', err);
      });
    void getProjectConfigApiV1ProjectsConfigGet({ client })
      .then((resp) => {
        const cfg = unwrap(resp) as { comparisons?: unknown; macros?: unknown } | null | undefined;
        if (cancelled || isProjectStale() || !cfg || typeof cfg !== 'object' || Array.isArray(cfg)) return;
        setProjectComparisons(Array.isArray(cfg.comparisons) ? (cfg.comparisons as ComparisonConfig[]) : []);
        setProjectMacros(Array.isArray(cfg.macros) ? (cfg.macros as MacroDefinition[]) : []);
      })
      .catch(() => {
        // Advisory B1 + JW warning degrades gracefully when project config is unavailable.
      });
    return () => { cancelled = true; };
  }, [captureGuard, client, runAnalysis, selectedProject]);

  useEffect(() => {
    if (serverCartesianSetRef.current) return;
    const mode: string = linkMode ?? '';
    if (mode !== 'link_only' && mode !== 'link' && typeof totalRows === 'number' && totalRows > 1) {
      setCartesianTotal(Math.floor((totalRows * (totalRows - 1)) / 2));
    } else {
      setCartesianTotal(0);
    }
  }, [totalRows, selectedProject, linkMode]);

  const syncRules = useCallback((next: BlockingRuleItem[]) => {
    const isProjectStale = captureGuard();
    const seq = ++saveSeqRef.current;
    rolledBackSeqRef.current = 0;
    const nextCopy = [...next];
    markDownstreamStale('blocking', 'Blocking rules modified');
    rulesRef.current = nextCopy;
    setRules(nextCopy);
    if (!nextCopy.some((r) => r.enabled && r.sql.trim() && r.isEquiJoinAnchored)) {
      setCumulativePairs(0);
      setChartSpec(null);
    }
    if (!client) return;
    saveBlockingRulesApiV1BlockingRulesPut(
      nextCopy.map((r) => ({
        id: r.id,
        rule_sql: r.sql,
        description: r.description,
        enabled: r.enabled,
        arrays_to_explode: r.arraysToExplode ?? null,
      })),
      { client },
    )
      .then(() => {
        if (isProjectStale()) return;
        if (seq > committedSeqRef.current) {
          committedSeqRef.current = seq;
          committedRulesRef.current = nextCopy;
          if (seq === saveSeqRef.current || rolledBackSeqRef.current === saveSeqRef.current) {
            if (rolledBackSeqRef.current === saveSeqRef.current) {
              rulesRef.current = nextCopy;
              setRules(nextCopy);
            }
            showToast.success('Saved blocking rules.');
            void runAnalysis(nextCopy);
          }
        }
      })
      .catch((err: unknown) => {
        if (!isProjectStale() && seq === saveSeqRef.current) {
          rolledBackSeqRef.current = seq;
          rulesRef.current = committedRulesRef.current;
          setRules(committedRulesRef.current);
          showToast.problem('Failed to save blocking rules', err);
        }
      });
  }, [captureGuard, client, runAnalysis]);

  const addSuggestedRules = async () => {
    const isProjectStale = captureGuard();
    if (!client) return;
    try {
      const suggestions = unwrap(await getBlockingSuggestionsApiV1BlockingSuggestionsGet({ client }));
      if (isProjectStale()) return;
      if (!Array.isArray(suggestions) || suggestions.length === 0) {
        showToast.info('No additional blocking suggestions available.');
        return;
      }
      const seen = new Set(rulesRef.current.map((r) => r.sql.trim().toLowerCase()));
      const candidates: Array<{ sql: string; s: BlockingSuggestion }> = [];
      for (const s of suggestions) {
        const sql = (s.rule_sql ?? '').trim();
        if (!sql || seen.has(sql.toLowerCase())) continue;
        seen.add(sql.toLowerCase());
        candidates.push({ sql, s });
      }
      const validated = await Promise.all(
        candidates.map(async ({ sql, s }) => ({ sql, s, checked: await validateSql(sql) })),
      );
      if (isProjectStale()) return;
      const added: BlockingRuleItem[] = [];
      for (const { sql, s, checked } of validated) {
        if (!checked.valid) continue;
        added.push({
          id: `blk_${Date.now()}_${++ruleIdSeqRef.current}`,
          sql,
          description: s.description || `Suggested rule ${added.length + 1}`,
          cachedPairsCount: Number(s.estimated_pairs) || 0,
          isEquiJoinAnchored: true,
          enabled: true,
        });
      }
      if (added.length > 0) {
        const latestRules = rulesRef.current;
        const latestSeen = new Set(latestRules.map((r) => r.sql.trim().toLowerCase()));
        const uniqueAdded = added.filter((item) => !latestSeen.has(item.sql.trim().toLowerCase()));
        if (uniqueAdded.length > 0) syncRules([...latestRules, ...uniqueAdded]);
      }
    } catch (err: unknown) {
      if (!isProjectStale()) showToast.problem('Failed to fetch suggestions', err);
    }
  };

  const handleAddRule = async () => {
    if (!sqlMode && allCols.length === 0) {
      showToast.error('No project columns available to build a blocking rule.');
      return;
    }
    const isProjectStale = captureGuard();
    const built = sqlMode
      ? { sql: customSql.trim(), description: 'Custom SQL rule', arraysToExplode: customExplodeCols }
      : queryToBlockingSql(query, allCols);
    const check = await validateSql(built.sql);
    if (isProjectStale()) return;
    if (!check.valid) {
      showToast.error(check.error ?? 'Rule must contain an equality anchor (l."col" = r."col").');
      return;
    }
    const ts = Date.now();
    const rawExplode = built.arraysToExplode ?? [];
    const created: BlockingRuleItem[] = check.normalizedRules.map((branchSql, idx) => {
      const branchExplode =
        check.normalizedRules.length > 1
          ? rawExplode.filter((col) => branchReferencesColumn(branchSql, col))
          : rawExplode;
      return {
        id: `blk_${ts}_${++ruleIdSeqRef.current}_${idx}`,
        sql: branchSql,
        cachedPairsCount: 0,
        isEquiJoinAnchored: true,
        enabled: true,
        description: check.normalizedRules.length > 1 ? `${built.description} (Pass ${idx + 1})` : built.description,
        ...(branchExplode.length > 0 ? { arraysToExplode: branchExplode } : {}),
      };
    });
    const latestRules = rulesRef.current;
    const seen = new Set(latestRules.map((r) => r.sql.trim().toLowerCase()));
    const uniqueCreated = created.filter((item) => {
      const key = item.sql.trim().toLowerCase();
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
    if (uniqueCreated.length > 0) {
      syncRules([...latestRules, ...uniqueCreated]);
      if (sqlMode) {
        customSqlModifiedRef.current = false;
        setSqlMode(false);
        setCustomExplodeCols([]);
      }
      if (uniqueCreated.length > 1) {
        showToast.info(`Split top-level OR into ${uniqueCreated.length} blocking passes.`);
      }
    }
  };

  const saveActionRef = useRef<() => void>(() => {});
  saveActionRef.current = () => {
    if (sqlMode && customSqlModifiedRef.current && customSql.trim()) {
      void handleAddRule();
    } else {
      syncRules(rulesRef.current);
    }
  };
  useEffect(() => {
    const onSave = (e: Event) => {
      if (disabled || useUIStore.getState().activeModal !== null) return;
      e.preventDefault();
      saveActionRef.current();
    };
    window.addEventListener('fuse:save-active', onSave);
    return () => { window.removeEventListener('fuse:save-active', onSave); };
  }, [disabled]);

  const active = rules.filter((r) => r.enabled);
  const rareTokenJwWarning = useMemo(
    () => detectRareTokenJwWarning(rules, projectComparisons, projectMacros),
    [rules, projectComparisons, projectMacros],
  );
  const totalBlocked = cumulativePairs ?? active.reduce((sum, r) => sum + r.cachedPairsCount, 0);
  const reduction = cartesianTotal > 0 ? Math.max(0, (1 - totalBlocked / cartesianTotal) * 100).toFixed(2) : '0.00';

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" align="flex-start" wrap="wrap" gap="xs">
          <div>
            <Group gap="xs">
              <Filter size={16} className="text-primary" aria-hidden="true" />
              <Title order={2} fz={18} lh="28px" fw={600}>
                Probabilistic <GlossaryTerm term="blocking_rule">blocking rules</GlossaryTerm> (prediction passes)
              </Title>
            </Group>
            <Text size="xs" c="dimmed">
              Pairs matching any pass below are scored (OR passes). Compose conditions visually or via Custom SQL.
            </Text>
          </div>
          <Group gap="xs">
            <Button size="xs" variant="default" leftSection={<Wand2 size={14} />} onClick={() => void addSuggestedRules()}>
              Suggest Rules
            </Button>
            <Button
              size="xs"
              color="red"
              variant="light"
              disabled={rules.length === 0}
              leftSection={<Trash2 size={14} />}
              onClick={() => syncRules([])}
            >
              Clear Rules
            </Button>
          </Group>
        </Group>
        <BlockingComposerCard
          sqlMode={sqlMode}
          onToggleSqlMode={() => setSqlMode((p) => !p)}
          onAddRule={() => void handleAddRule()}
          customSql={customSql}
          onCustomSqlChange={(val) => {
            customSqlModifiedRef.current = true;
            setCustomSql(val);
          }}
          allCols={allCols}
          customExplodeCols={customExplodeCols}
          onCustomExplodeChange={setCustomExplodeCols}
          fields={fields}
          query={query}
          onQueryChange={setQuery}
        />
        <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="xs">
          <Card withBorder padding="xs">
            <Text size="xs" c="dimmed">Active blocking rules</Text>
            <Text fw={700} ff="monospace" className="tabular-nums">{active.length} of {rules.length}</Text>
          </Card>
          <Card withBorder padding="xs">
            <Text size="xs" c="dimmed">Estimated blocked pairs</Text>
            <Text fw={700} ff="monospace" className="tabular-nums">{totalBlocked.toLocaleString()} pairs</Text>
          </Card>
          <Card withBorder padding="xs">
            <Text size="xs" c="dimmed">Cartesian reduction</Text>
            <Text fw={700} ff="monospace" className="tabular-nums">{reduction}%</Text>
          </Card>
        </SimpleGrid>
        <MetablockingPanel rules={rules} disabled={disabled} />
        {rareTokenJwWarning ? (
          <Alert
            color="orange"
            role="alert"
            variant="light"
            py="xs"
            data-testid="blocking-rare-token-jw-warning"
            icon={<AlertTriangle size={16} aria-hidden="true" />}
          >
            <Text size="xs" fw={600}>
              Rare-token IDF blocking ({rareTokenJwWarning.columns.join(', ')}) paired with plain Jaro-Winkler
            </Text>
            <Text size="xs" mt={2}>
              {rareTokenJwWarning.message}
            </Text>
          </Alert>
        ) : null}
        {analysisError ? (
          <Alert
            color="orange"
            role="alert"
            variant="light"
            py="xs"
            data-testid="blocking-analysis-error"
            icon={<AlertTriangle size={16} aria-hidden="true" />}
          >
            <Text size="xs" fw={600}>Blocking analysis failed: {analysisError}</Text>
          </Alert>
        ) : null}
        {chartSpec && hasVegaSpecData(chartSpec) ? (
          <VegaChart
            spec={chartSpec}
            height={220}
            title="Cumulative Comparisons by Blocking Rule"
            description="Marginal and cumulative candidate pairs added per pass."
          />
        ) : null}
        {rules.length > 0 ? (
          <SortableList
            items={rules}
            getId={(r) => r.id}
            getLabel={(r) => r.description || r.id}
            listRole="list"
            listAriaLabel="Probabilistic blocking rules"
            onReorder={syncRules}
            renderItem={(rule, controls) => (
              <BlockingRuleCard
                rule={rule}
                controls={controls}
                allCols={allCols}
                onExplodeChange={(id, vals) => {
                  syncRules(
                    rulesRef.current.map((x) =>
                      x.id === id ? { ...x, arraysToExplode: vals.length > 0 ? vals : undefined } : x,
                    ),
                  );
                }}
                onToggleEnabled={(id) => {
                  syncRules(rulesRef.current.map((x) => (x.id === id ? { ...x, enabled: !x.enabled } : x)));
                }}
                onDelete={(id) => {
                  syncRules(rulesRef.current.filter((x) => x.id !== id));
                  showToast.info('Removed blocking rule.');
                }}
              />
            )}
          />
        ) : (
          <Text size="xs" c="dimmed" ta="center" py="md">
            No blocking rules configured. Compose a rule above or click &quot;Suggest Rules&quot;.
          </Text>
        )}
      </Stack>
    </Card>
  );
}
