export const EMPTY_PARAMS: Readonly<Record<string, never>> = Object.freeze({});

const normalizeModelVersion = (v?: string | number | null): string => (v != null ? String(v) : 'active');

export const queryKeys = {
  system: { health: () => ['system', 'health'] as const, info: () => ['system', 'info'] as const },
  jobs: { all: ['jobs'] as const, detail: (jobId: string) => ['jobs', 'detail', jobId] as const },
  projects: {
    list: () => ['projects', 'list'] as const, status: () => ['projects', 'status'] as const,
    config: (projectId?: string) => (projectId
      ? ([
        'projects',
        'config',
        projectId
      ] as const)
      : ([
        'projects',
        'config'
      ] as const)),
  },
  tables: { all: ['tables'] as const },
  sources: { all: ['sources'] as const },
  profile: { all: ['profile'] as const },
  normalize: { all: ['normalize'] as const, macros: () => ['normalize', 'macros'] as const },
  blocking: { all: ['blocking'] as const },
  comparisons: {
    all: ['comparisons'] as const,
    list: (projectId?: string |
      null) => (projectId !== undefined
        ? ([
          'comparisons',
          'list',
          projectId
        ] as const)
        : ([
          'comparisons',
          'list'
        ] as const)),
  },
  training: {
    all: ['training'] as const,
    models: (
      offset = 0,
      limit = 50
    ) => [
      'training',
      'models',
      {
        offset,
        limit
      }
    ] as const
  },
  predict: { all: ['predict'] as const, status: () => ['predict', 'status'] as const },
  review: { all: ['review'] as const, rounds: () => ['review', 'rounds'] as const },
  dashboard: {
    all: ['dashboard'] as const, kpis: (modelVersion?: string |
      number |
      null) => [
        'dashboard',
        'kpis',
        normalizeModelVersion(modelVersion)
      ] as const,
    clusterMetrics: (modelVersion?: string |
      number |
      null) => [
        'dashboard',
        'cluster-metrics',
        normalizeModelVersion(modelVersion)
      ] as const,
  },
  outputs: {
    all: ['outputs'] as const, modelPackage: (modelVersion?: string |
      number |
      null) => [
        'outputs',
        'model-package',
        normalizeModelVersion(modelVersion)
      ] as const,
    clusters: (
      modelVersion?: string |
        number |
        null,
      projectId?: string |
        null
    ) => (projectId !== undefined
      ? ([
        'outputs',
        'clusters',
        normalizeModelVersion(modelVersion),
        projectId
      ] as const)
      : ([
        'outputs',
        'clusters',
        normalizeModelVersion(modelVersion)
      ] as const)),
  },
  charts: {
    all: ['charts'] as const,
    spec: (
      kind: string,
      params?: Record<string, string |
        undefined>
    ) => [
      'charts',
      'spec',
      kind,
      params ??
      EMPTY_PARAMS
    ] as const
  },
} as const;
