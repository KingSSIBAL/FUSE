import { beforeAll, afterEach, afterAll, expect, vi } from 'vitest';
import type { SetupServer } from 'msw/node';
import type { AxeMatchers } from 'vitest-axe/matchers';

declare module 'vitest' {
  // eslint-disable-next-line @typescript-eslint/no-empty-object-type
  interface Assertion extends AxeMatchers {}
  // eslint-disable-next-line @typescript-eslint/no-empty-object-type
  interface AsymmetricMatchersContaining extends AxeMatchers {}
}

let server!: SetupServer;
export { server };

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  const [
    { cleanup, configure },
    { http, HttpResponse },
    { setupServer },
    axeMatchers,
    mswTyped,
  ] = await Promise.all([
    import('@testing-library/react'),
    import('msw'),
    import('msw/node'),
    import('vitest-axe/matchers'),
    import('./mswTyped'),
  ]);

  expect.extend(axeMatchers);
  configure({ asyncUtilTimeout: 10000 });

  server = setupServer(
    http.options('*', () => new HttpResponse(null, { status: 204 })),
    mswTyped.getRootHealthCheckHealthGetMockHandler(() => mswTyped.buildHealthResponse()),
    mswTyped.getHealthCheckApiV1HealthGetMockHandler(() => mswTyped.buildHealthResponse()),
    http.get(
      '*/api/v1/jobs/events',
      () => new HttpResponse('', { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
    ),
    mswTyped.getSystemInfoApiV1SystemInfoGetMockHandler(() => mswTyped.buildSystemInfoResponse()),
    mswTyped.getGetProjectStatusApiV1ProjectsStatusGetMockHandler(() => mswTyped.buildProjectStatusResponse()),
    mswTyped.getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() => mswTyped.buildProjectConfig()),
    mswTyped.getListJobsApiV1JobsGetMockHandler(() => mswTyped.buildPagedJobsResponse()),
    mswTyped.getListRecentProjectsApiV1ProjectsGetMockHandler(() => []),
    mswTyped.getListProjectDatasetsApiV1ProjectsDatasetsGetMockHandler(() => []),
    mswTyped.getListModelsApiV1TrainingModelsGetMockHandler(() => mswTyped.buildPagedModelsResponse()),
    mswTyped.getListTablesApiV1TablesGetMockHandler(() => []),
    mswTyped.getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) =>
      mswTyped.buildTableSchemaResponse({ table_name: String(params.tableName) }),
    ),
    mswTyped.getGetProfileApiV1ProfileGetMockHandler(() => mswTyped.buildProfileResponse()),
    mswTyped.getListComparisonsApiV1ComparisonsGetMockHandler(() => []),
    mswTyped.getGetComparisonPaletteApiV1ComparisonsPaletteGetMockHandler(() =>
      mswTyped.buildComparisonPaletteResponse(),
    ),
    mswTyped.getListComparisonTemplatesApiV1ComparisonsTemplatesGetMockHandler(() => []),
    mswTyped.getCompareModelsApiV1DashboardCompareModelsGetMockHandler(() => mswTyped.buildModelComparisonResponse()),
    mswTyped.getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler(() => mswTyped.buildDashboardCurvesResponse()),
    mswTyped.getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler(() => mswTyped.buildBenchmarkErrorsResponse()),
    mswTyped.getPreviewScoredPairsApiV1PredictPairsGetMockHandler(() => mswTyped.buildPairsPreviewResponse()),
    mswTyped.getGetChartSpecApiV1ChartsKindGetMockHandler(({ params }) =>
      mswTyped.buildChartResponse({ kind: String(params.kind) }),
    ),
    http.post('*/api/v1/grid/query', () =>
      mswTyped.typedProblemResponse({ status: 404, title: 'Table not mounted' }),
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
    (window as { happyDOM?: HappyDomInstance }).happyDOM;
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
    Object.defineProperty(window, 'localStorage', { value: memoryStorage, configurable: true, writable: true });
  }

  if (typeof globalThis.ResizeObserver === 'undefined') {
    globalThis.ResizeObserver = class ResizeObserver {
      observe(): void {}
      unobserve(): void {}
      disconnect(): void {}
    };
  }

  if (typeof window.matchMedia !== 'function') {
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
    mswTyped.seedTestFaker(42);
    // MSW v3 uses onUnhandledFrame: 'error' (replacing MSW v2's onUnhandledRequest: 'error').
    server.listen({ onUnhandledFrame: 'error' });
  });

  afterEach(() => {
    cleanup();
    server.resetHandlers();
    mswTyped.seedTestFaker(42);
    globalThis.localStorage.clear();
    vi.unstubAllGlobals();
  });

  afterAll(() => {
    server.close();
  });
}
