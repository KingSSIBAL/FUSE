// @vitest-environment node
import { describe, it, expect } from 'vitest';
import { EMPTY_PARAMS, queryKeys } from './queryKeys';

describe('queryKeys builders with and without optional parameters', () => {
  it('builds consistent tuple keys across optional projectId, modelVersion, and params', () => {
    expect(queryKeys.system.health()).toEqual(['system', 'health']);
    expect(queryKeys.system.info()).toEqual(['system', 'info']);
    expect(queryKeys.jobs.detail('j1')).toEqual(['jobs', 'detail', 'j1']);
    expect(queryKeys.projects.list()).toEqual(['projects', 'list']);
    expect(queryKeys.projects.status()).toEqual(['projects', 'status']);
    expect(queryKeys.projects.config()).toEqual(['projects', 'config']);
    expect(queryKeys.projects.config('p1')).toEqual(['projects', 'config', 'p1']);
    expect(queryKeys.normalize.macros()).toEqual(['normalize', 'macros']);
    expect(queryKeys.comparisons.list()).toEqual(['comparisons', 'list']);
    expect(queryKeys.comparisons.list('p1')).toEqual(['comparisons', 'list', 'p1']);
    expect(queryKeys.comparisons.list(null)).toEqual(['comparisons', 'list', null]);
    expect(queryKeys.training.models()).toEqual(['training', 'models', { offset: 0, limit: 50 }]);
    expect(queryKeys.training.models(10, 25)).toEqual(['training', 'models', { offset: 10, limit: 25 }]);
    expect(queryKeys.predict.status()).toEqual(['predict', 'status']);
    expect(queryKeys.review.rounds()).toEqual(['review', 'rounds']);
    expect(queryKeys.dashboard.kpis()).toEqual(['dashboard', 'kpis', 'active']);
    expect(queryKeys.dashboard.kpis(2)).toEqual(['dashboard', 'kpis', '2']);
    expect(queryKeys.dashboard.clusterMetrics(null)).toEqual(['dashboard', 'cluster-metrics', 'active']);
    expect(queryKeys.outputs.modelPackage('v3')).toEqual(['outputs', 'model-package', 'v3']);
    expect(queryKeys.outputs.clusters(1)).toEqual(['outputs', 'clusters', '1']);
    expect(queryKeys.outputs.clusters(null, 'p1')).toEqual(['outputs', 'clusters', 'active', 'p1']);
    expect(queryKeys.charts.spec('match_weights')).toEqual(['charts', 'spec', 'match_weights', EMPTY_PARAMS]);
    expect(queryKeys.charts.spec('match_weights', { v: '1' })).toEqual(['charts', 'spec', 'match_weights', { v: '1' }]);
  });
});
