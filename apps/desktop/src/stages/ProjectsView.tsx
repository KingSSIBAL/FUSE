/* eslint-disable react-refresh/only-export-components */
import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import { useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query';
import { z } from 'zod';
import { useForm } from '@mantine/form';
import { zodResolver } from 'mantine-form-zod-resolver';
import {
  Badge,
  Button,
  Card,
  Group,
  Modal,
  NativeSelect,
  NumberInput,
  Progress,
  Radio,
  SimpleGrid,
  Stack,
  Text,
  TextInput,
  Title
} from '@mantine/core';
import {
  AlertTriangle, RefreshCw, FolderOpen, HelpCircle, Database, Search, FolderPlus, Folder,
  Clock, Hash, CheckCircle, AlertCircle, ArrowUpRight, HardDrive, Cpu, Activity, CheckCircle2,
  FolderGit2, ArrowRight, ArrowLeft, Check, LogOut,
} from 'lucide-react';
import { open } from '@tauri-apps/plugin-dialog';
import { useEngine } from '@/context/EngineContext';
import { unwrap, type ApiClient } from '@/api/client';
import {
  createProjectApiV1ProjectsCreatePost,
  getPredictStatusApiV1PredictStatusGet,
  getProjectConfigApiV1ProjectsConfigGet,
  getProjectStagesApiV1ProjectsStagesGet,
  getProjectStatusApiV1ProjectsStatusGet,
  healthCheckApiV1HealthGet,
  listProjectDatasetsApiV1ProjectsDatasetsGet,
  listRecentProjectsApiV1ProjectsGet,
  loadProjectDatasetApiV1ProjectsDatasetsDatasetIdLoadPost,
  openProjectApiV1ProjectsOpenPost,
  systemInfoApiV1SystemInfoGet,
  updateProjectSettingsApiV1ProjectsSettingsPut,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useReviewStore } from '@/state/useReviewStore';
import {
  clampSeed,
  closeActiveWorkspace,
  getProjectStateEpoch,
  useUIStore,
  persistLinkModeChange,
  persistSeedChange,
  type LinkMode,
  type PipelineStage,
  type ProjectMetadata
} from '@/state/useUIStore';
import { syncActiveModelMetadata } from '@/hooks/useJobEventSync';
import { IntroDialog } from '@/components/onboarding/IntroDialog';
import { PipelineVisualizer } from '@/components/pipeline/PipelineVisualizer';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { asStr, formatBytes } from '@/lib/format';
import { showToast } from '@/lib/toast';

export interface ProjectCardItem extends ProjectMetadata {
  lastOpened?: string |
  undefined;
  totalRows?: number |
  undefined;
}
export interface ProjectListProps {
  projects: ProjectCardItem[];
  onNewProject: () => void;
  onOpenDirectory?: ((directPath?: string) => void) |
  undefined;
  onOpenBenchmark?: (() => void) |
  undefined;
  isOpeningProject?: boolean |
  undefined;
}
export interface SplinkPreset {
  id: string;
  title: string;
  desc: string;
  linkMode: LinkMode;
  rows: number;
  clusters: number;
}
export interface NewProjectWizardProps { isOpen: boolean; onClose: () => void; }

export const SPLINK_PRESETS: readonly SplinkPreset[] = [
  {
    id: 'fake_1000',
    title: 'fake_1000 — Synthetic Person Dedupe',
    desc: '1,000 rows · 251 clusters · first_name, surname, dob, city, email.',
    linkMode: 'dedupe_only',
    rows: 1000,
    clusters: 251
  },
  {
    id: 'febrl3',
    title: 'febrl3 — FEBRL Demographic Dedupe',
    desc: '5,000 rows · 2,000 clusters · given_name, surname, date_of_birth, postcode, suburb.',
    linkMode: 'dedupe_only',
    rows: 5000,
    clusters: 2000
  },
  {
    id: 'febrl3_link_and_dedupe',
    title: 'febrl3 (3a + 3b) — Two-Source Link & Dedupe',
    desc: '5,000 rows · 2,000 clusters · Simultaneous dedupe & cross-source linkage.',
    linkMode: 'link_and_dedupe',
    rows: 5000,
    clusters: 2000
  },
  {
    id: 'febrl4',
    title: 'febrl4 (4a + 4b) — Two-Source Record Linkage',
    desc: '10,000 rows · 5,000 clusters · Two-table linkage across febrl4a & febrl4b.',
    linkMode: 'link_only',
    rows: 10000,
    clusters: 5000
  },
  {
    id: 'historical_50k',
    title: 'historical_50k — 19th-Century UK Census Dedupe',
    desc: '50,578 rows · 5,156 clusters · Census name, birth_place, dob, postcode_fake, occupation.',
    linkMode: 'dedupe_only',
    rows: 50578,
    clusters: 5156
  },
  {
    id: 'transactions_origin_destination',
    title: 'transactions_origin_destination — Financial Linkage',
    desc: '90,652 rows · 45,326 clusters · Two-table transaction memo, date, and amount linkage.',
    linkMode: 'link_only',
    rows: 90652,
    clusters: 45326
  },
];

export const normalizePath = (p?: string | null): string => (p ?? '').replace(/\\/g, '/').toLowerCase();

const MODE_LABELS: Record<LinkMode, string> = {
  dedupe_only: 'Dedupe Only',
  link_only: 'Link Only',
  link_and_dedupe: 'Link & Dedupe'
};
const LINK_MODES: ReadonlyArray<{ id: LinkMode; title: string; desc: string }> = [
  { id: 'dedupe_only', title: 'Dedupe Only', desc: 'Find duplicates within a single source table (1 file).' },
  { id: 'link_only', title: 'Link Only', desc: 'Link records across distinct tables without internal dedupe.' },
  { id: 'link_and_dedupe', title: 'Link & Dedupe', desc: 'Find duplicates within and between multiple tables.' },
];
const STEP_TITLES = ['Name & Workspace Directory', 'Select Entity Link Mode', 'Clerical Reviewer & Storage'];
const NewProjectSchema = z.object({
  name: z.string().trim().min(
    1,
    'Please enter a project name.'
  ),
  path: z.string(),
  linkMode: z.enum([
    'dedupe_only',
    'link_only',
    'link_and_dedupe'
  ]),
  reviewer: z.string(),
  seed: z.number().int().min(0).max(2147483647)
});
const asNum = (v: unknown, fb = 0): number => (typeof v === 'number' ? v : fb);

const parseMode = (v: unknown): LinkMode => {
  const m = asStr(
    v,
    'dedupe_only'
  );
  return m === 'link' ||
    m === 'link_only'
    ? 'link_only'
    : m === 'link_and_dedupe'
      ? 'link_and_dedupe'
      : 'dedupe_only';
};
const sanitizeFolderSlug = (name: string): string => name.toLowerCase().replace(
  /[^a-z0-9_-]+/g,
  '_'
).replace(
  /^_+|_+$/g,
  ''
) ||
  'project';
const getStoredReviewer = (): string => {
  try {
    return localStorage.getItem('fuse_reviewer_name') ??
      '';
  } catch {
    return '';
  }
};
const syncReviewer = (raw?: unknown): void => {
  const r = typeof raw === 'string' ? raw.trim() : '';
  if (!r) return;
  useReviewStore.setState({ reviewerId: r });
  try { localStorage.setItem('fuse_reviewer_name', r); } catch { /* ignore */ }
};
const STAGE_MAP: Record<string, PipelineStage> = {
  ingest: 'ingest', normalize: 'ingest',
  blocking: 'matching', comparisons: 'matching', training: 'matching', matching: 'matching',
  review: 'review', dashboard: 'review',
  export: 'outputs', outputs: 'outputs',
};
function activateWorkspace(queryClient: QueryClient, meta: ProjectMetadata, subStep: string = 'sources'): void {
  useReviewStore.getState().resetReviewStore();
  syncReviewer(getStoredReviewer());
  useJobStore.getState().clearJobs();
  useJobProgressStore.getState().resetProgress();
  void queryClient.resetQueries();
  const s = useUIStore.getState();
  s.setSelectedProject(meta.id, meta);
  s.closeModal();
  s.setActiveStage('ingest', subStep);
}

export function useProjectsLoader(client: ApiClient | null) {
  const queryClient = useQueryClient();
  const [loadingPresetId, setLoadingPresetId] = useState<string | null>(null);
  const [isOpeningProject, setIsOpeningProject] = useState(false);
  const openingRef = useRef(false);
  const openSeqRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      openingRef.current = false;
      openSeqRef.current += 1;
    };
  }, []);

  const { data: projectsList = [], isLoading, isError, error, refetch, isRefetching } = useQuery<ProjectCardItem[]>({
    queryKey: queryKeys.projects.list(), enabled: Boolean(client),
    queryFn: async () => (!client ? [] : unwrap(await listRecentProjectsApiV1ProjectsGet({ client })).map((p) => {
      const legacy = p as unknown as Record<string, unknown>;
      const rawRows = p.row_count ?? legacy.total_rows ?? legacy.totalRows;
      const hasModel = Boolean(p.has_model ?? legacy.hasModel);
      const rawVer = p.active_model_version ?? legacy.activeModelVersion;
      const numVer = typeof rawVer === 'number'
        ? rawVer
        : typeof rawVer === 'string'
          ? parseInt(
            rawVer.replace(
              /\D/g,
              ''
            ),
            10
          ) ||
          null
          : null;
      return {
        id: asStr(p.id || p.name, 'proj'), name: asStr(p.name, 'Untitled Project'), path: asStr(p.path, ''),
        linkMode: parseMode(p.link_mode ?? legacy.linkMode), activeModelVersion: hasModel ? (numVer ?? 1) : null,
        isModelApplied: Boolean(p.is_model_applied ?? legacy.isModelApplied),
        hasSources: Boolean(p.has_sources ?? legacy.hasSources),
        isProfiled: Boolean(p.is_profiled ?? legacy.isProfiled),
        isNormalized: Boolean(p.is_normalized ?? legacy.isNormalized),
        hasModel, hasPredictions: Boolean(p.has_predictions ?? legacy.hasPredictions),
        hasClusters: Boolean(p.has_clusters ?? legacy.hasClusters),
        labelCount: asNum(p.label_count ?? legacy.labelCount),
        ...(typeof rawRows === 'number' ? { totalRows: rawRows } : {}),
        lastOpened: asStr(legacy.lastOpened ?? p.updated_at ?? p.created_at, 'Recent'),
      };
    })),
  });

  const handleLoadPreset = useCallback(async (preset: SplinkPreset, onSuccess?: () => void) => {
    if (openingRef.current) return;
    if (!client) { showToast.error('Engine client not connected. Cannot load preset.'); return; }
    openingRef.current = true;
    const seq = ++openSeqRef.current;
    const isStale = () => !mountedRef.current || openSeqRef.current !== seq;
    setLoadingPresetId(preset.id);
    setIsOpeningProject(true);
    try {
      const res = unwrap(await loadProjectDatasetApiV1ProjectsDatasetsDatasetIdLoadPost(
        preset.id,
        undefined,
        { create_or_switch: true },
        { client }
      )) as {
        path?: string;
        project_path?: string;
        profile_job_ids?: string[]
      };
      if (isStale()) return;
      const path = res?.path || res?.project_path || `projects/preset_${preset.id}`;
      const meta: ProjectMetadata = {
        id: path,
        name: preset.id,
        path,
        linkMode: preset.linkMode,
        seed: 42,
        activeModelVersion: null,
        isModelApplied: false,
        hasSources: true,
        isProfiled: !res?.profile_job_ids?.length,
        isNormalized: true,
        hasModel: false,
        hasPredictions: false,
        hasClusters: false,
        labelCount: 0,
        totalRows: preset.rows
      };
      activateWorkspace(queryClient, meta, 'profile');
      showToast.success(`Loaded Splink 5 preset "${preset.id}" (${preset.rows.toLocaleString()} rows).`);
      onSuccess?.();
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to load preset', err);
    } finally {
      if (openSeqRef.current === seq) {
        openingRef.current = false;
        if (mountedRef.current) {
          setLoadingPresetId(null);
          setIsOpeningProject(false);
        }
      }
    }
  }, [client, queryClient]);

  const handleOpenDirectory = useCallback(async (directPath?: string) => {
    if (openingRef.current) return;
    if (!client) { showToast.error('Engine client not connected.'); return; }
    openingRef.current = true;
    const seq = ++openSeqRef.current;
    const isStale = () => !mountedRef.current || openSeqRef.current !== seq;
    setIsOpeningProject(true);
    try {
      let selectedPath = directPath;
      if (!selectedPath) {
        try {
          const c = await open({ directory: true, multiple: false, title: 'Open FUSE Project Directory' });
          if (typeof c === 'string' && c.trim()) selectedPath = c.trim();
        } catch { /* ignore */ }
      }
      if (isStale() || !selectedPath) return;
      const res = unwrap(await openProjectApiV1ProjectsOpenPost(
        { path: selectedPath },
        undefined,
        { client }
      )) as unknown as Record<string, unknown>;
      if (isStale()) return;
      const path = asStr(res?.path, selectedPath);
      const [cfgRes, statusRes, stagesRes, predRes] = await Promise.allSettled([
        getProjectConfigApiV1ProjectsConfigGet({ client }).then((r) => unwrap(r) as unknown as Record<string, unknown>),
        getProjectStatusApiV1ProjectsStatusGet({ client }).then((r) => unwrap(r) as unknown as Record<string, unknown>),
        getProjectStagesApiV1ProjectsStagesGet({ client }).then(unwrap),
        getPredictStatusApiV1PredictStatusGet({ client }).then(unwrap),
      ]);
      if (isStale()) return;
      const cfg = cfgRes.status === 'fulfilled'
        ? cfgRes.value
        : null,
        st = statusRes.status === 'fulfilled'
          ? statusRes.value
          : null;
      const stg = stagesRes.status === 'fulfilled'
        ? stagesRes.value
        : null,
        pred = predRes.status === 'fulfilled'
          ? predRes.value
          : null;
      const linkMode = parseMode(cfg?.link_mode ?? cfg?.linkMode ?? res?.link_mode ?? res?.linkMode);
      const cfgSources = Array.isArray(cfg?.sources) ? (cfg.sources as Array<Record<string, unknown>>) : [];
      const srcLen = cfgSources.length;
      const hasSources = Boolean(res?.has_sources ??
        res?.hasSources) ||
        asNum(
          st?.sources_count,
          srcLen
        ) > 0 ||
        srcLen > 0;
      const hasPredictions = Boolean(res?.has_predictions ??
        res?.hasPredictions) ||
        asNum(pred?.scored_pairs_count) > 0 ||
        Boolean(pred?.full_ready ||
          pred?.pool_ready);
      const hasClusters = Boolean(res?.has_clusters ?? res?.hasClusters) || asNum(pred?.clusters_count) > 0;
      const hasModel = Boolean((res?.has_model ?? res?.hasModel) || pred?.model_version) || hasPredictions;
      const rawVer = pred?.model_version ?? res?.active_model_version ?? res?.activeModelVersion;
      const numVer = typeof rawVer === 'number'
        ? rawVer
        : typeof rawVer === 'string'
          ? parseInt(
            rawVer.replace(
              /\D/g,
              ''
            ),
            10
          ) ||
          null
          : null;
      const isProfiled = Boolean(res?.is_profiled ??
        res?.isProfiled) ||
        hasPredictions ||
        hasClusters ||
        (hasSources &&
          Boolean(stg?.stages?.ingest &&
            !stg.stages.ingest.stale));
      const normalizeStale = Boolean(stg?.stages?.normalize?.stale);
      const isNormalized = !normalizeStale &&
        (Boolean(res?.is_normalized ??
          res?.isNormalized) ||
          (Array.isArray(cfg?.macros) &&
            cfg.macros.length > 0) ||
          hasModel ||
          (Array.isArray(cfg?.blocking) &&
            cfg.blocking.length > 0) ||
          (Array.isArray(cfg?.comparisons) &&
            cfg.comparisons.length > 0) ||
          hasPredictions ||
          hasClusters);
      const rawRows = res?.row_count ?? res?.total_rows ?? st?.total_records;
      const summedRows = cfgSources.reduce(
        (
          acc,
          s
        ) => acc + (typeof s.row_count === 'number'
          ? s.row_count
          : typeof s.rowCount === 'number'
            ? s.rowCount
            : 0),
        0
      );
      const totalRows = typeof rawRows === 'number'
        ? rawRows
        : cfgSources.some((s) => typeof s.row_count === 'number' ||
          typeof s.rowCount === 'number')
          ? summedRows
          : undefined;
      const seed = typeof cfg?.seed === 'number' && Number.isFinite(cfg.seed) ? clampSeed(cfg.seed) : 42;
      const meta: ProjectMetadata = {
        id: path, name: asStr(
          cfg?.name,
          asStr(
            res?.name,
            path.split(/[\\/]/).filter(Boolean).pop() ??
            'Project'
          )
        ), path, linkMode, seed,
        activeModelVersion: hasModel
          ? (numVer ??
            1)
          : null, isModelApplied: Boolean(res?.is_model_applied ??
            res?.isModelApplied) ||
            (hasModel &&
              (hasPredictions ||
                hasClusters)),
        hasSources, isProfiled, isNormalized,
        hasModel, hasPredictions, hasClusters, labelCount: asNum(res?.label_count ?? st?.labels_count),
        ...(typeof totalRows === 'number' ? { totalRows } : {}),
      };
      activateWorkspace(queryClient, meta, 'sources');
      const openEpoch = getProjectStateEpoch();
      void syncActiveModelMetadata(
        client,
        () => getProjectStateEpoch() !== openEpoch ||
          useUIStore.getState().selectedProject !== meta.id
      );
      syncReviewer(cfg?.default_reviewer);
      for (const [k, entry] of Object.entries(stg?.stages ?? {})) {
        const feStage = STAGE_MAP[k];
        if (feStage && entry?.stale && useUIStore.getState().isStageUnlocked(feStage)) {
          useUIStore.getState().setStageStatus(feStage, 'stale', entry.reason ?? undefined);
        }
      }
      showToast.success(`Opened project "${meta.name}".`);
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to open project directory', err);
    } finally {
      if (openSeqRef.current === seq) {
        openingRef.current = false;
        if (mountedRef.current) setIsOpeningProject(false);
      }
    }
  }, [client, queryClient]);

  return {
    projectsList,
    loadingPresetId,
    isOpeningProject,
    handleLoadPreset,
    handleOpenDirectory,
    isLoading,
    isError,
    error,
    refetch,
    isRefetching
  };
}

export function NewProjectWizard({ isOpen, onClose }: NewProjectWizardProps): React.JSX.Element {
  const { client } = useEngine(), queryClient = useQueryClient();
  const [step, setStep] = useState(1), [isSubmitting, setIsSubmitting] = useState(false);
  const form = useForm<{
    name: string;
    path: string;
    linkMode: LinkMode;
    reviewer: string;
    seed: number
  }>({
    initialValues: {
      name: '',
      path: '',
      linkMode: 'dedupe_only',
      reviewer: getStoredReviewer(),
      seed: 42
    },
    validate: zodResolver(NewProjectSchema)
  });
  const formRef = useRef(form), wasOpenRef = useRef(false);
  formRef.current = form;
  useEffect(() => {
    if (isOpen && !wasOpenRef.current) {
      const stored = getStoredReviewer();
      if (stored) formRef.current.setFieldValue('reviewer', stored);
    }
    wasOpenRef.current = isOpen;
  }, [isOpen]);
  const handleClose = () => { setStep(1); form.reset(); onClose(); };
  const handleBrowse = async () => {
    try {
      const sel = await open({
        directory: true,
        multiple: false,
        title: 'Choose Project Directory'
      });
      if (typeof sel === 'string')
        form.setFieldValue(
          'path',
          sel
        );
    }
    catch { form.setFieldValue('path', `C:/FUSE_Projects/${sanitizeFolderSlug(form.values.name || 'new_project')}`); }
  };
  const handleFinish = async () => {
    const parsed = NewProjectSchema.safeParse(form.values);
    if (!parsed.success) { showToast.error(parsed.error.issues[0]?.message ?? 'Please enter a project name.'); return; }
    const vals = parsed.data;
    setIsSubmitting(true);
    let id = `proj_${String(Date.now())}`,
      path = vals.path.trim() ||
        `projects/${sanitizeFolderSlug(vals.name)}`,
      settingsSaved = true;
    try {
      if (client) {
        const res = unwrap(await createProjectApiV1ProjectsCreatePost(
          {
            name: vals.name,
            path,
            description: ''
          },
          { client }
        ));
        if (typeof res?.id === 'string') id = res.id;
        if (typeof res?.path === 'string' && res.path.trim()) path = res.path.trim();
        await updateProjectSettingsApiV1ProjectsSettingsPut(
          {
            link_mode: vals.linkMode,
            ...(vals.reviewer.trim()
              ? { default_reviewer: vals.reviewer.trim() }
              : {}),
            ...(vals.seed !== 42
              ? { seed: vals.seed }
              : {})
          },
          { client }
        ).catch(() => {
          settingsSaved = false;
          showToast.warning('Project created, but link mode could not be saved.');
        });
      }
      const proj: ProjectMetadata = {
        id,
        name: vals.name,
        path,
        linkMode: vals.linkMode,
        seed: settingsSaved
          ? vals.seed
          : 42,
        activeModelVersion: null,
        isModelApplied: false,
        hasSources: false,
        isProfiled: false,
        isNormalized: false,
        hasModel: false,
        hasPredictions: false,
        hasClusters: false,
        labelCount: 0
      };
      activateWorkspace(queryClient, proj);
      syncReviewer(vals.reviewer);
      showToast.success(`Project "${proj.name}" created successfully.`);
      handleClose();
    } catch (err: unknown) { showToast.problem('Failed to create project', err); }
    finally { setIsSubmitting(false); }
  };
  const finishRef = useRef(handleFinish);
  finishRef.current = handleFinish;
  useEffect(() => {
    if (!isOpen || step !== 3 || isSubmitting) return;
    const onSave = (e: Event) => {
      const modal = useUIStore.getState().activeModal;
      if (modal !== null && modal !== 'new_project') return;
      e.preventDefault();
      void finishRef.current();
    };
    window.addEventListener('fuse:save-active', onSave);
    return () => { window.removeEventListener('fuse:save-active', onSave); };
  }, [isOpen, step, isSubmitting]);
  return (
    <Modal
      opened={isOpen}
      onClose={handleClose}
      title={<Text
        fw={700}
        size="sm"
      >
        {`Step ${String(step)} of 3 — ${STEP_TITLES[step - 1] ??
          ''}`}
      </Text>}
      centered
    >
      <Stack gap="sm">
        {step === 1 && (<>
          <TextInput
            label="Project Name"
            placeholder="e.g. Customer Master Dedupe"
            size="xs"
            {...form.getInputProps('name')}
          />
          <Group gap="xs" align="flex-end">
            <TextInput
              label="Project Folder"
              placeholder="Select or enter folder path..."
              size="xs"
              className="flex-1 font-mono"
              {...form.getInputProps('path')}
            />
            <Button
              size="xs"
              variant="default"
              leftSection={<Folder className="w-3.5 h-3.5" />}
              onClick={() => void handleBrowse()}
            >Browse</Button>
          </Group>
        </>)}
        {step === 2 &&
          <Radio.Group
            value={form.values.linkMode}
            onChange={(v) => form.setFieldValue(
              'linkMode',
              v as LinkMode
            )}
            aria-label="Entity Link Mode"
          >
            <Stack gap="xs">
              {LINK_MODES.map((m) => <Radio
                key={m.id}
                value={m.id}
                label={m.title}
                description={m.desc}
                size="xs"
              />)}
            </Stack>
          </Radio.Group>}
        {step === 3 && (<>
          <TextInput
            label="Default Reviewer Handle"
            placeholder="e.g. Analyst"
            size="xs"
            {...form.getInputProps('reviewer')}
          />
          <NumberInput
            label="Random Sampling Seed"
            description="Master seed for sampling, active learning, and model training"
            size="xs"
            min={0}
            max={2147483647}
            allowDecimal={false}
            aria-label="Random Sampling Seed"
            value={form.values.seed}
            onChange={(val) => form.setFieldValue(
              'seed',
              typeof val === 'number' &&
                Number.isFinite(val)
                ? clampSeed(val)
                : 42
            )}
          />
        </>)}
        <Group justify="space-between" pt="xs">
          <Button
            variant="subtle"
            size="xs"
            leftSection={<ArrowLeft className="w-3.5 h-3.5" />}
            disabled={step === 1 ||
              isSubmitting}
            onClick={() => setStep((s) => Math.max(
              1,
              s - 1
            ))}
          >Back</Button>
          {step < 3
            ? <Button
              size="xs"
              rightSection={<ArrowRight className="w-3.5 h-3.5" />}
              disabled={step === 1 &&
                !form.values.name.trim()}
              onClick={() => setStep((s) => s + 1)}
            >Continue</Button>
            : <Button
              size="xs"
              rightSection={<Check className="w-3.5 h-3.5" />}
              loading={isSubmitting}
              onClick={() => void handleFinish()}
            >Create Workspace</Button>}
        </Group>
      </Stack>
    </Modal>
  );
}

export function ProjectList({
  projects,
  onNewProject,
  onOpenDirectory,
  onOpenBenchmark,
  isOpeningProject = false
}: ProjectListProps): React.JSX.Element {
  const [searchTerm, setSearchTerm] = useState('');
  const selectedProject = useUIStore((s) => s.selectedProject);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const q = searchTerm.toLowerCase(),
    filtered = projects.filter((p) => p.name.toLowerCase().includes(q) ||
      (p.path ||
        '').toLowerCase().includes(q));
  const handleOpen = (project: ProjectCardItem) => {
    if (isOpeningProject) return;
    if (selectedProject === project.id) { setActiveStage('ingest', 'sources'); return; }
    if (project.path) onOpenDirectory?.(project.path);
  };
  return (
    <Stack gap="md">
      <Group justify="space-between" wrap="wrap" gap="sm">
        <TextInput
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.currentTarget.value)}
          placeholder="Filter projects by name or path..."
          aria-label="Filter projects"
          leftSection={<Search className="w-4 h-4" />}
          size="xs"
          className="flex-1 max-w-sm"
        />
        <Group gap="xs">
          {onOpenBenchmark &&
            <Button
              size="xs"
              variant="light"
              data-testid="open-preset-modal-btn"
              disabled={isOpeningProject}
              onClick={onOpenBenchmark}
              aria-haspopup="dialog"
            >Try a Splink 5 Preset</Button>}
          {onOpenDirectory &&
            <Button
              size="xs"
              variant="default"
              disabled={isOpeningProject}
              leftSection={<FolderOpen className="w-3.5 h-3.5" />}
              onClick={() => onOpenDirectory()}
            >Open Folder</Button>}
          <Button
            size="xs"
            data-testid="new-project-btn"
            leftSection={<FolderPlus className="w-3.5 h-3.5" />}
            onClick={onNewProject}
            aria-haspopup="dialog"
            aria-label="Create new project"
          >New Project</Button>
        </Group>
      </Group>
      {filtered.length > 0 ? (
        <SimpleGrid cols={{ base: 1, md: 2, lg: 3 }} spacing="md">{filtered.map((p) => {
          const statusText = p.hasClusters
            ? 'Export Ready'
            : p.hasModel
              ? `Model v${String(p.activeModelVersion ??
                1)}`
              : p.isProfiled
                ? 'Profiled'
                : 'Draft Workspace';
          const countText = p.totalRows !== undefined
            ? p.totalRows.toLocaleString()
            : p.labelCount > 0
              ? `${String(p.labelCount)} labels`
              : 'Empty';
          return (
            <Card
              key={p.id}
              withBorder
              padding="sm"
              radius="md"
              className={selectedProject === p.id
                ? 'border-primary ring-1 ring-primary/40'
                : ''}
            >
              <Group
                justify="space-between"
                wrap="nowrap"
                mb={4}
              >
                <Group
                  gap={6}
                  wrap="nowrap"
                  className="min-w-0"
                >
                  <Folder className="w-4 h-4 text-primary shrink-0" />
                  <Text
                    size="sm"
                    fw={600}
                    truncate
                  >
                    {p.name}
                  </Text>
                </Group>
                <Badge
                  variant="outline"
                  size="xs"
                >
                  {MODE_LABELS[p.linkMode]}
                </Badge>
              </Group>
              <Text size="xs" c="dimmed" truncate className="font-mono" mb="xs">{p.path || 'In-Memory Project'}</Text>
              <Group
                justify="space-between"
                pt="xs"
                className="border-t border-border text-xs text-muted-foreground"
              >
                <span className="inline-flex items-center gap-1 font-mono tabular-nums">
                  <Hash className="w-3.5 h-3.5" />
                  {countText}
                </span>
                <span className="inline-flex items-center gap-1">
                  <Clock className="w-3.5 h-3.5" />
                  {p.lastOpened ||
                    'Recent'}
                </span>
              </Group>
              <Group
                justify="space-between"
                mt="xs"
              >
                <span className="inline-flex items-center gap-1 text-xs font-medium">
                  {p.hasClusters ||
                    p.hasModel ||
                    p.isProfiled
                    ? <CheckCircle className="w-3.5 h-3.5 text-primary" />
                    : <AlertCircle className="w-3.5 h-3.5 text-muted-foreground" />}
                  {statusText}
                </span>
                <Button
                  size="compact-xs"
                  variant="default"
                  disabled={isOpeningProject}
                  rightSection={<ArrowUpRight className="w-3 h-3" />}
                  onClick={() => {
                    handleOpen(p);
                  }}
                >Open</Button>
              </Group>
            </Card>
          );
        })}</SimpleGrid>
      ) : (
        <Card
          withBorder
          padding="xl"
          radius="md"
          className="text-center"
        >
          <FolderOpen className="w-8 h-8 mx-auto text-muted-foreground mb-2" />
          <Text
            size="sm"
            fw={600}
          >No projects found</Text>
          <Text
            size="xs"
            c="dimmed"
            mt={4}
          >
            {searchTerm
              ? 'No projects matched your search criteria.'
              : 'Start with New Project above, or try a Splink 5 preset to explore with sample data.'}
          </Text>
        </Card>
      )}
    </Stack>
  );
}

const Meter = ({
  label,
  value,
  text,
  warn = false
}: {
  label: string;
  value: number;
  text: string;
  warn?: boolean
}) => (
  <Progress
    aria-label={label}
    aria-valuenow={value}
    aria-valuemin={0}
    aria-valuemax={100}
    aria-valuetext={text}
    value={value}
    size="sm"
    color={warn
      ? 'orange'
      : 'teal'}
  />
);

export function SystemGovernorCards(): React.JSX.Element {
  const { endpoint, status, client } = useEngine();
  const ready = status === 'online' && Boolean(client);
  const {
    data: health,
    isFetching
  } = useQuery({
    queryKey: queryKeys.system.health(),
    queryFn: async ({ signal }) => unwrap(await healthCheckApiV1HealthGet({
      client: client ??
        undefined,
      skipAuth: true,
      signal
    })),
    enabled: ready,
    refetchInterval: 10000
  });
  const { data: sys } = useQuery({
    queryKey: queryKeys.system.info(),
    queryFn: async ({ signal }) => unwrap(await systemInfoApiV1SystemInfoGet({
      client: client ??
        undefined,
      signal
    })),
    enabled: ready,
    refetchInterval: 15000
  });
  const { data: proj } = useQuery({
    queryKey: queryKeys.projects.status(),
    queryFn: async ({ signal }) => unwrap(await getProjectStatusApiV1ProjectsStatusGet({
      client: client ??
        undefined,
      signal
    })),
    enabled: ready,
    retry: false,
    refetchInterval: 15000
  });
  const ramUsed = typeof sys?.ram_total_bytes === 'number' &&
    typeof sys?.ram_available_bytes === 'number'
    ? Math.max(
      0,
      sys.ram_total_bytes - sys.ram_available_bytes
    )
    : 0;
  const ramPct = sys?.ram_total_bytes ? Math.min(100, Math.round((ramUsed / sys.ram_total_bytes) * 100)) : 0;
  const dbUsed = sys?.duckdb_memory_usage_bytes ??
    0,
    dbLimit = sys?.duckdb_memory_limit_bytes ??
      0,
    dbPct = dbLimit > 0
      ? Math.min(
        100,
        Math.round((dbUsed / dbLimit) * 100)
      )
      : 0;
  const diskFree = proj?.is_open !== false &&
    typeof proj?.disk_free_bytes === 'number'
    ? proj.disk_free_bytes
    : typeof sys?.disk_free_bytes === 'number'
      ? sys.disk_free_bytes
      : null;
  const diskBytes = diskFree ?? 0;
  const totalDiskBytes = typeof proj?.disk_total_bytes === 'number' &&
    proj.disk_total_bytes > 0
    ? proj.disk_total_bytes
    : 50 * 1024 ** 3;
  const diskPct = totalDiskBytes > 0 ? Math.min(100, Math.max(0, Math.round((diskBytes / totalDiskBytes) * 100))) : 0;
  const lowDisk = diskFree !== null && diskFree < 2 * 1024 ** 3;
  return (
    <SimpleGrid cols={{ base: 1, md: 2, lg: 4 }} spacing="md">
      <Card withBorder padding="sm" radius="md">
        <Group
          justify="space-between"
          mb="xs"
        >
          <Group gap={6}>
            <HardDrive className="w-4 h-4 text-primary" />
            <Text
              size="xs"
              fw={600}
            >Memory governor</Text>
          </Group>
          <Badge
            size="xs"
            color={sys?.is_low_memory
              ? 'orange'
              : 'teal'}
            variant="light"
          >
            {sys?.is_low_memory
              ? 'Low RAM'
              : 'Optimal'}
          </Badge>
        </Group>
        <Stack gap="xs">
          <div>
            <Group
              justify="space-between"
              mb={4}
            >
              <Text
                size="xs"
                c="dimmed"
              >Physical RAM used</Text>
              <Text
                size="xs"
                className="font-mono tabular-nums"
              >{ramPct}%</Text>
            </Group>
            <Meter
              label="Physical RAM utilization"
              value={ramPct}
              text={`${String(ramPct)}% (${formatBytes(ramUsed)} of ${formatBytes(sys?.ram_total_bytes)})`}
              warn={Boolean(sys?.is_low_memory)}
            />
          </div>
          <div>
            <Group
              justify="space-between"
              mb={4}
            >
              <Text
                size="xs"
                c="dimmed"
              >DuckDB memory clamp</Text>
              <Text
                size="xs"
                fw={600}
                className="font-mono tabular-nums"
              >
                {formatBytes(dbLimit)}
              </Text>
            </Group>
            <Meter
              label="DuckDB buffer pool allocation"
              value={dbPct}
              text={`${String(dbPct)}% (${formatBytes(dbUsed)} of ${formatBytes(dbLimit)})`}
            />
          </div>
        </Stack>
      </Card>
      <Card withBorder padding="sm" radius="md">
        <Group
          justify="space-between"
          mb="xs"
        >
          <Group gap={6}>
            <FolderGit2 className="w-4 h-4 text-primary" />
            <Text
              size="xs"
              fw={600}
            >Temp &amp; storage governor</Text>
          </Group>
          <Badge
            size="xs"
            color={lowDisk
              ? 'orange'
              : 'teal'}
            variant="light"
          >
            {lowDisk
              ? 'Low Disk'
              : 'Optimal'}
          </Badge>
        </Group>
        <Stack gap="xs">
          <Group justify="space-between">
            <Text
              size="xs"
              c="dimmed"
            >Available disk space</Text>
            <Text
              size="xs"
              fw={600}
              className="font-mono tabular-nums"
            >
              {diskFree !== null
                ? formatBytes(diskFree)
                : 'Measuring...'}
            </Text>
          </Group>
          <Meter
            label="Available disk storage space"
            value={diskPct}
            text={diskFree !== null
              ? `${formatBytes(diskFree)} free disk space`
              : 'Measuring free disk space'}
            warn={lowDisk}
          />
          <Group justify="space-between">
            <Text
              size="xs"
              c="dimmed"
            >Spill guard: 2.0 GB</Text>
            <Text
              size="xs"
              c="dimmed"
              className="tabular-nums"
            >Threads: {sys?.threads ??
              0}</Text>
          </Group>
        </Stack>
      </Card>
      <Card withBorder padding="sm" radius="md">
        <Group
          justify="space-between"
          mb="xs"
        >
          <Group gap={6}>
            <Cpu className="w-4 h-4 text-primary" />
            <Text
              size="xs"
              fw={600}
            >Process supervisor</Text>
          </Group>
          <Badge
            size="xs"
            variant="light"
          >Job Object</Badge>
        </Group>
        <Stack gap={4} className="text-xs">
          <Group justify="space-between">
            <Text
              size="xs"
              c="dimmed"
            >Assigned port</Text>
            <Text
              size="xs"
              fw={600}
              className="font-mono tabular-nums"
            >
              {endpoint?.port ??
                'N/A'}
            </Text>
          </Group>
          <Group justify="space-between">
            <Text
              size="xs"
              c="dimmed"
            >Sidecar PID</Text>
            <Text
              size="xs"
              fw={600}
              className="font-mono tabular-nums"
            >
              {endpoint?.pid ??
                sys?.pid ??
                'N/A'}
            </Text>
          </Group>
          <Group justify="space-between">
            <Text
              size="xs"
              c="dimmed"
            >Auth token</Text>
            <span className="inline-flex items-center gap-1 text-done font-medium"><CheckCircle2 className="w-3 h-3" />Bearer guarded</span>
          </Group>
        </Stack>
      </Card>
      <Card withBorder padding="sm" radius="md">
        <Group
          justify="space-between"
          mb="xs"
        >
          <Group gap={6}>
            <Activity className="w-4 h-4 text-primary" />
            <Text
              size="xs"
              fw={600}
            >Engine health</Text>
          </Group>
          <Badge
            size="xs"
            color="teal"
            variant="light"
          >
            {health?.status === 'ok'
              ? 'Healthy'
              : 'Pending'}
          </Badge>
        </Group>
        <Stack gap="xs">
          <Group gap="xs">
            <CheckCircle2 className="w-4 h-4 text-done shrink-0" />
            <div>
              <Text
                size="xs"
                fw={600}
              >FastAPI sidecar active</Text>
              <Text
                size="xs"
                c="dimmed"
              >REST routers mounted</Text>
            </div>
          </Group>
          <Group justify="space-between">
            <Text
              size="xs"
              c="dimmed"
            >Heartbeat: 10s</Text>
            <Text
              size="xs"
              c="dimmed"
            >
              {isFetching
                ? 'Syncing...'
                : 'Synchronized'}
            </Text>
          </Group>
        </Stack>
      </Card>
    </SimpleGrid>
  );
}

export function ProjectsView(): React.JSX.Element {
  const { status, retryConnect, error, client } = useEngine();
  const queryClient = useQueryClient();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const projectMetadata = useUIStore((s) => s.projectMetadata);
  const projectsSubStep = useUIStore((s) => s.activeSubStep.projects);
  const activeModal = useUIStore((s) => s.activeModal);
  const [showIntro, setShowIntro] = useState(false),
    [showNewWizard, setShowNewWizard] = useState(false),
    [showPresetModal, setShowPresetModal] = useState(false),
    [isClosing, setIsClosing] = useState(false);
  const {
    projectsList,
    loadingPresetId,
    isOpeningProject,
    handleLoadPreset,
    handleOpenDirectory,
    isLoading,
    isError,
    error: projectsError,
    refetch,
    isRefetching
  } = useProjectsLoader(client);

  const activeSeed = projectMetadata?.seed ?? 42;
  const [draftSeed, setDraftSeed] = useState<number | string>(activeSeed);
  useEffect(() => { setDraftSeed(activeSeed); }, [selectedProject, activeSeed]);
  const commitDraftSeed = () => {
    const num = typeof draftSeed === 'number' ? draftSeed : draftSeed.trim() === '' ? Number.NaN : Number(draftSeed);
    const next = Number.isFinite(num) ? clampSeed(num) : activeSeed;
    setDraftSeed(next);
    void persistSeedChange(client, next, queryClient);
  };
  const commitDraftSeedRef = useRef(commitDraftSeed);
  commitDraftSeedRef.current = commitDraftSeed;
  useEffect(() => {
    const onSave = (e: Event) => {
      if (
        useUIStore.getState().activeModal !== null ||
        showNewWizard ||
        showPresetModal ||
        showIntro ||
        !selectedProject ||
        !projectMetadata
      ) {
        return;
      }
      e.preventDefault();
      commitDraftSeedRef.current();
    };
    window.addEventListener('fuse:save-active', onSave);
    return () => { window.removeEventListener('fuse:save-active', onSave); };
  }, [showNewWizard, showPresetModal, showIntro, selectedProject, projectMetadata]);

  useEffect(
    () => {
      try {
        if (!localStorage.getItem('fuse_intro_completed'))
          setShowIntro(true);
      } catch {
        setShowIntro(true);
      }
    },
    []
  );

  const handleCloseWorkspace = async () => {
    setIsClosing(true);
    try {
      await closeActiveWorkspace(client, queryClient);
    } finally {
      setIsClosing(false);
    }
  };

  const projects: ProjectCardItem[] = selectedProject && projectMetadata
    ? [
      { ...projectMetadata, lastOpened: 'Active session' },
      ...projectsList.filter(
        (p) =>
          p.id !== selectedProject &&
          (!projectMetadata.path || normalizePath(p.path) !== normalizePath(projectMetadata.path)),
      ),
    ]
    : projectsList;
  const closePreset = () => { setShowPresetModal(false); useUIStore.getState().closeModal(); };
  const presetModalOpen = showPresetModal || activeModal === 'splink_preset';
  const { data: serverDatasets } = useQuery<Array<{
    name: string;
    description?: string;
    row_count?: number;
    cluster_count?: number;
    mode?: string
  }>>({
    queryKey: [...queryKeys.projects.list(), 'datasets'],
    enabled: Boolean(client) && presetModalOpen,
    retry: false,
    queryFn: async () => (client ? unwrap(await listProjectDatasetsApiV1ProjectsDatasetsGet({ client })) : []),
  });
  const presets = useMemo<readonly SplinkPreset[]>(() => {
    if (!Array.isArray(serverDatasets) || serverDatasets.length === 0) return SPLINK_PRESETS;
    const byId = new Map(SPLINK_PRESETS.map((p) => [p.id, p]));
    return serverDatasets.map((d) => {
      const fb = byId.get(d.name);
      return {
        id: d.name,
        title: fb?.title ?? d.name,
        desc: d.description || fb?.desc || '',
        linkMode: d.mode ? parseMode(d.mode) : (fb?.linkMode ?? 'dedupe_only'),
        rows: typeof d.row_count === 'number' && d.row_count > 0 ? d.row_count : (fb?.rows ?? 0),
        clusters: typeof d.cluster_count === 'number' && d.cluster_count >= 0 ? d.cluster_count : (fb?.clusters ?? 0),
      };
    });
  }, [serverDatasets]);

  return (
    <Stack gap="lg">
      <IntroDialog isOpen={showIntro} onClose={() => setShowIntro(false)} onComplete={syncReviewer} />
      <NewProjectWizard
        isOpen={showNewWizard ||
          activeModal === 'new_project'}
        onClose={() => {
          setShowNewWizard(false);
          useUIStore.getState().closeModal();
        }}
      />
      <Modal
        opened={presetModalOpen}
        onClose={closePreset}
        size="lg"
        centered
        title={<Group gap="xs">
          <Database className="w-4 h-4 text-primary" />
          <Text
            fw={700}
            size="sm"
          >Try a Bundled Splink 5 Dataset Preset</Text>
        </Group>}
      >
        <Stack gap="xs">
          <Text
            size="xs"
            c="dimmed"
          >Select an offline Splink 5 reference dataset with pre-filled schema, cleaning macros, blocking rules, and ground-truth clusters.</Text>
          {presets.map((p) => (
            <Card key={p.id} withBorder padding="sm" radius="md">
              <Group justify="space-between" wrap="nowrap" gap="sm">
                <div>
                  <Group gap="xs" mb={2}>
                    <Text size="xs" fw={700} className="font-mono">{p.title}</Text>
                    <Badge size="xs" variant="light">{p.linkMode}</Badge>
                    <Badge
                      size="xs"
                      variant="outline"
                      className="font-mono"
                    >{p.rows.toLocaleString()} rows · {p.clusters.toLocaleString()} clusters</Badge>
                  </Group>
                  <Text size="xs" c="dimmed">{p.desc}</Text>
                </div>
                <Button
                  size="xs"
                  data-testid={`load-preset-${p.id}-btn`}
                  disabled={isOpeningProject ||
                    loadingPresetId !== null}
                  loading={loadingPresetId === p.id}
                  onClick={() => void handleLoadPreset(
                    p,
                    () => setShowPresetModal(false)
                  )}
                  className="shrink-0"
                >Load Preset</Button>
              </Group>
            </Card>
          ))}
        </Stack>
      </Modal>
      {status === 'error' && (
        <Card withBorder padding="sm" role="alert" className="border-destructive/40 bg-destructive-tint">
          <Group justify="space-between">
            <Group gap="sm">
              <AlertTriangle className="w-5 h-5 text-destructive shrink-0" />
              <div>
                <Text
                  size="sm"
                  fw={600}
                  c="red"
                >Failed to establish connection with FUSE Engine</Text>
                <Text
                  size="xs"
                  c="dimmed"
                >
                  {error?.message}
                </Text>
              </div>
            </Group>
            <Button
              color="red"
              size="xs"
              leftSection={<RefreshCw className="w-3.5 h-3.5" />}
              onClick={() => void retryConnect()}
            >Retry Connection</Button>
          </Group>
        </Card>
      )}
      <Group justify="space-between" pb="xs" className="border-b border-border">
        <div>
          <Group gap="xs">
            <FolderOpen
              className="w-5 h-5 text-primary shrink-0"
              aria-hidden="true"
            />
            <Title
              order={1}
              fz={24}
              lh="32px"
              fw={600}
              className="text-foreground"
            >Workspaces &amp; Projects</Title>
          </Group>
          <Text
            size="xs"
            c="dimmed"
          >Offline entity resolution workbench: <GlossaryTerm term="dedupe_only">deduplication</GlossaryTerm>, <GlossaryTerm term="link_only">probabilistic linkage</GlossaryTerm>, and active learning</Text>
        </div>
        <Group gap="xs">
          <Button
            variant="default"
            size="xs"
            onClick={() => void refetch()}
            disabled={isLoading ||
              isRefetching}
            aria-label="Refresh projects list"
            leftSection={<RefreshCw className={`w-3.5 h-3.5 ${isLoading ||
              isRefetching
              ? 'animate-spin'
              : ''}`} />}
          >Refresh</Button>
          <Button
            variant="default"
            size="xs"
            onClick={() => setShowIntro(true)}
            aria-haspopup="dialog"
            aria-expanded={showIntro}
            aria-label="Open FUSE Tour dialog"
            leftSection={<HelpCircle className="w-3.5 h-3.5 text-primary" />}
          >FUSE Tour</Button>
        </Group>
      </Group>
      {selectedProject && projectMetadata && (
        <Card withBorder padding="sm" radius="md">
          <Group justify="space-between" mb={4} wrap="wrap" gap="xs">
            <Title order={2} fz={18} lh="28px" fw={600}>Active Workspace: {projectMetadata.name}</Title>
            <Group gap="xs">
              <Text
                size="xs"
                c="dimmed"
                className="font-mono"
              >Mode: <GlossaryTerm
                  term={projectMetadata.linkMode}
                  displayText={projectMetadata.linkMode}
                /></Text>
              <NativeSelect
                size="xs"
                aria-label="Active workspace link mode"
                data-testid="active-project-link-mode-select"
                value={projectMetadata.linkMode}
                data={[
                  'dedupe_only',
                  'link_only',
                  'link_and_dedupe'
                ]}
                onChange={(e) => void persistLinkModeChange(
                  client,
                  e.currentTarget.value as LinkMode
                )}
              />
              <Text size="xs" c="dimmed" className="font-mono">Seed:</Text>
              <NumberInput
                size="xs"
                w={110}
                min={0}
                max={2147483647}
                allowDecimal={false}
                hideControls
                aria-label="Active workspace random seed"
                data-testid="active-project-seed-input"
                value={draftSeed}
                onChange={setDraftSeed}
                onBlur={commitDraftSeed}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' &&
                    !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    commitDraftSeed();
                  }
                }}
              />
              <Button
                size="xs"
                variant="default"
                data-testid="close-workspace-btn"
                loading={isClosing}
                leftSection={<LogOut className="w-3.5 h-3.5" />}
                onClick={() => void handleCloseWorkspace()}
              >Close Workspace</Button>
            </Group>
          </Group>
          <Text size="xs" c="dimmed" className="font-mono" mb="xs">Path: {projectMetadata.path || 'In-Memory'}</Text>
          <div className="min-h-[14rem] w-full rounded-lg bg-muted/80 border border-border">
            <PipelineVisualizer
              activeStage="projects"
              onStageSelect={(st) => useUIStore.getState().setActiveStage(st)}
            />
          </div>
        </Card>
      )}
      {isLoading && projects.length === 0 ? (
        <div role="status" aria-live="polite" aria-label="Loading projects...">
          <span className="sr-only">Loading projects...</span>
          <SimpleGrid cols={{ base: 1, md: 2, lg: 3 }} spacing="md">
            {[0, 1, 2].map((idx) => (
              <Card key={idx} withBorder padding="sm" radius="md" aria-hidden="true">
                <div className="h-4 w-2/3 rounded bg-muted mb-2" />
                <div className="h-3 w-4/5 rounded bg-muted/70 mb-3" />
                <div className="h-3 w-1/2 rounded bg-muted/70 pt-2" />
              </Card>
            ))}
          </SimpleGrid>
        </div>
      ) : isError ? (
        <Card
          withBorder
          padding="sm"
          role="alert"
          className="border-destructive/40"
        >
          <Group justify="space-between">
            <Text
              size="xs"
              c="red"
            >
              {projectsError instanceof Error
                ? projectsError.message
                : 'Failed to load projects.'}
            </Text>
            <Button
              color="red"
              size="xs"
              onClick={() => void refetch()}
            >Retry</Button>
          </Group>
        </Card>
      ) : (
        <ProjectList
          projects={projects}
          isOpeningProject={isOpeningProject}
          onNewProject={() => setShowNewWizard(true)}
          onOpenBenchmark={() => setShowPresetModal(true)}
          onOpenDirectory={(p) => void handleOpenDirectory(p)}
        />
      )}
      <details
        open={projectsSubStep === 'settings'}
        className="pt-2"
      >
        <summary className="min-h-[28px] inline-flex items-center rounded px-1 text-xs font-semibold text-muted-foreground cursor-pointer select-none mb-3 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary">Diagnostics: engine &amp; memory governor</summary>
        <SystemGovernorCards />
      </details>
    </Stack>
  );
}
