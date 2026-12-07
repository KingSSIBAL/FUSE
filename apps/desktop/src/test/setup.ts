import { beforeAll, afterEach, afterAll, expect, vi } from 'vitest';
import { cleanup, configure } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { setupServer } from 'msw/node';
import * as axeMatchers from 'vitest-axe/matchers';
import type { AxeMatchers } from 'vitest-axe/matchers';
import {
  buildBenchmarkErrorsResponse,
  buildChartResponse,
  buildComparisonPaletteResponse,
  buildDashboardCurvesResponse,
  buildHealthResponse,
  buildModelComparisonResponse,
  buildPagedJobsResponse,
  buildPagedModelsResponse,
  buildPairsPreviewResponse,
  buildProfileResponse,
  buildProjectConfig,
  buildProjectStatusResponse,
  buildSystemInfoResponse,
  buildTableSchemaResponse,
  typedProblemResponse,
  getCompareModelsApiV1DashboardCompareModelsGetMockHandler,
  getGetChartSpecApiV1ChartsKindGetMockHandler,
  getGetComparisonPaletteApiV1ComparisonsPaletteGetMockHandler,
  getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler,
  getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler,
  getGetProfileApiV1ProfileGetMockHandler,
  getGetProjectConfigApiV1ProjectsConfigGetMockHandler,
  getGetProjectStatusApiV1ProjectsStatusGetMockHandler,
  getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler,
  getHealthCheckApiV1HealthGetMockHandler,
  getListComparisonsApiV1ComparisonsGetMockHandler,
  getListComparisonTemplatesApiV1ComparisonsTemplatesGetMockHandler,
  getListJobsApiV1JobsGetMockHandler,
  getListModelsApiV1TrainingModelsGetMockHandler,
  getListProjectDatasetsApiV1ProjectsDatasetsGetMockHandler,
  getListRecentProjectsApiV1ProjectsGetMockHandler,
  getListTablesApiV1TablesGetMockHandler,
  getPreviewScoredPairsApiV1PredictPairsGetMockHandler,
  getRootHealthCheckHealthGetMockHandler,
  getSystemInfoApiV1SystemInfoGetMockHandler,
  seedTestFaker,
} from './mswTyped';

declare module 'vitest' {
  // eslint-disable-next-line @typescript-eslint/no-empty-object-type
  interface Assertion extends AxeMatchers {}
  // eslint-disable-next-line @typescript-eslint/no-empty-object-type
  interface AsymmetricMatchersContaining extends AxeMatchers {}
}

expect.extend(axeMatchers);
configure({ asyncUtilTimeout: 10000 });

export const server = setupServer(
  http.options('*', () => new HttpResponse(null, { status: 204 })),
  getRootHealthCheckHealthGetMockHandler(() => buildHealthResponse()),
  getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
  http.get(
    '*/api/v1/jobs/events',
    () => new HttpResponse('', { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
  ),
  getSystemInfoApiV1SystemInfoGetMockHandler(() => buildSystemInfoResponse()),
  getGetProjectStatusApiV1ProjectsStatusGetMockHandler(() => buildProjectStatusResponse()),
  getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() => buildProjectConfig()),
  getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
  getListRecentProjectsApiV1ProjectsGetMockHandler(() => []),
  getListProjectDatasetsApiV1ProjectsDatasetsGetMockHandler(() => []),
  getListModelsApiV1TrainingModelsGetMockHandler(() => buildPagedModelsResponse()),
  getListTablesApiV1TablesGetMockHandler(() => []),
  getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) =>
    buildTableSchemaResponse({ table_name: String(params.tableName) }),
  ),
  getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
  getListComparisonsApiV1ComparisonsGetMockHandler(() => []),
  getGetComparisonPaletteApiV1ComparisonsPaletteGetMockHandler(() => buildComparisonPaletteResponse()),
  getListComparisonTemplatesApiV1ComparisonsTemplatesGetMockHandler(() => []),
  getCompareModelsApiV1DashboardCompareModelsGetMockHandler(() => buildModelComparisonResponse()),
  getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler(() => buildDashboardCurvesResponse()),
  getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler(() => buildBenchmarkErrorsResponse()),
  getPreviewScoredPairsApiV1PredictPairsGetMockHandler(() => buildPairsPreviewResponse()),
  getGetChartSpecApiV1ChartsKindGetMockHandler(({ params }) =>
    buildChartResponse({ kind: String(params.kind) }),
  ),
  http.post('*/api/v1/grid/query', () =>
    typedProblemResponse({ status: 404, title: 'Table not mounted' }),
  ),
);

(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;

interface HappyDomInstance {
  setURL?: (url: string) => void;
  setInnerWidth?: (width: number) => void;
  setInnerHeight?: (height: number) => void;
  settings?: {
    disableIframePageLoading?: boolean;
    handleDisabledFileLoadingAsSuccess?: boolean;
  };
}

const happy =
  (globalThis as { happyDOM?: HappyDomInstance }).happyDOM ??
  (typeof window !== 'undefined' ? (window as { happyDOM?: HappyDomInstance }).happyDOM : undefined);
if (happy) {
  happy.setURL?.('http://127.0.0.1:8001/');
  happy.setInnerWidth?.(1600);
  happy.setInnerHeight?.(900);
  if (happy.settings) {
    happy.settings.disableIframePageLoading = true;
    happy.settings.handleDisabledFileLoadingAsSuccess = true;
  }
}

if (typeof HTMLIFrameElement !== 'undefined') {
  const origIframeDispatch = HTMLIFrameElement.prototype.dispatchEvent;
  HTMLIFrameElement.prototype.dispatchEvent = function (ev: Event): boolean {
    if (ev.type === 'error' && !(ev as ErrorEvent).message) return true;
    return origIframeDispatch.call(this, ev);
  };
}

if (typeof globalThis.localStorage?.setItem !== 'function') {
  const store = new Map<string, string>();
  const memoryStorage: Storage = {
    get length() {
      return store.size;
    },
    clear() {
      store.clear();
    },
    getItem(key: string) {
      return store.get(key) ?? null;
    },
    key(index: number) {
      return Array.from(store.keys())[index] ?? null;
    },
    removeItem(key: string) {
      store.delete(key);
    },
    setItem(key: string, value: string) {
      store.set(key, String(value));
    },
  };
  Object.defineProperty(globalThis, 'localStorage', { value: memoryStorage, configurable: true, writable: true });
  if (typeof window !== 'undefined') {
    Object.defineProperty(window, 'localStorage', { value: memoryStorage, configurable: true, writable: true });
  }
}

if (typeof globalThis.ResizeObserver === 'undefined') {
  globalThis.ResizeObserver = class ResizeObserver {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
  };
}

if (typeof window !== 'undefined' && typeof window.matchMedia !== 'function') {
  Object.defineProperty(window, 'matchMedia', {
    writable: true,
    value: (query: string) => ({
      matches: query === '(prefers-reduced-motion: reduce)',
      media: query,
      onchange: null,
      addListener: () => {},
      removeListener: () => {},
      addEventListener: () => {},
      removeEventListener: () => {},
      dispatchEvent: () => false,
    }),
  });
}

if (typeof Element !== 'undefined') {
  Element.prototype.hasPointerCapture ??= () => false;
  Element.prototype.setPointerCapture ??= () => {};
  Element.prototype.releasePointerCapture ??= () => {};
  Element.prototype.scrollIntoView ??= () => {};
}

beforeAll(() => {
  seedTestFaker(42);
  // MSW v3 uses onUnhandledFrame: 'error' (replacing MSW v2's onUnhandledRequest: 'error').
  server.listen({ onUnhandledFrame: 'error' });
});

afterEach(() => {
  cleanup();
  server.resetHandlers();
  seedTestFaker(42);
  globalThis.localStorage.clear();
  vi.unstubAllGlobals();
});

afterAll(() => {
  server.close();
});
