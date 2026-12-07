import React, { useEffect, useRef, useState, useMemo } from 'react';
import type { VisualizationSpec, EmbedOptions, Result } from 'vega-embed';
import { BarChart3, AlertTriangle } from 'lucide-react';
import { FUSE_DARK_CHART_THEME, FUSE_LIGHT_CHART_THEME } from './fuseVegaTheme';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';

const DEFAULT_OPTS: EmbedOptions = Object.freeze({});
interface VegaRuntime {
  embed: typeof import('vega-embed').default;
  offlineLoader: ReturnType<typeof import('vega').loader> |
  undefined;
}
let runtimePromise: Promise<VegaRuntime> | null = null;

function loadVegaRuntime(): Promise<VegaRuntime> {
  if (!runtimePromise) {
    runtimePromise = Promise.all([import('vega-embed'), import('vega')]).then(([embedMod, vegaMod]) => {
      let offlineLoader: ReturnType<typeof vegaMod.loader> | undefined;
      if (typeof vegaMod.loader === 'function') {
        const loader = vegaMod.loader(), orig = loader.sanitize.bind(loader);
        loader.sanitize = (
          uri: string,
          opts?: unknown
        ) => (typeof uri !== 'string' ||
          (!uri.startsWith('data:') &&
            !uri.startsWith('blob:')))
            ? Promise.reject(new Error('External network requests are blocked in offline mode'))
            : orig(uri, opts as Parameters<typeof orig>[1]);
        offlineLoader = loader;
      }
      return { embed: embedMod.default, offlineLoader };
    }).catch((err: unknown) => { runtimePromise = null; throw err; });
  }
  return runtimePromise;
}

const DARK_TEXT_SWAPS = new Set(['black', '#000', '#000000', '#0f172a', '#333', '#333333']);

function mapColorToken(k: string, raw: string, isDark: boolean): string {
  const low = raw.trim().toLowerCase();
  if (k === 'color' || k === 'fill' || k === 'stroke' || k === 'value') {
    if (low === 'red' || low === '#ff0000') return '#C2410C';
    if (low === 'green' || low === '#008000' || low === '#00ff00') return '#0072B2';
    if (low === 'grey' || low === 'gray') return '#94A3B8';
  }
  if (!isDark && (k === 'color' || k === 'fill' || k === 'value') && low === '#e2e8f0') return '#0F172A';
  if (isDark &&
    (k === 'color' ||
      k === 'fill' ||
      k === 'labelColor' ||
      k === 'titleColor') &&
    DARK_TEXT_SWAPS.has(low))
    return '#f8fafc';
  if (isDark && (k === 'value' || k === 'gridColor')) {
    if (low === '#ddd' || low === '#dddddd' || low === '#e2e8f0') return '#1F2937';
    if (low === '#aaa' || low === '#aaaaaa') return '#334155';
  }
  return raw;
}

function adaptColors(node: unknown, isDark: boolean): unknown {
  if (!node || typeof node !== 'object') return node;
  if (Array.isArray(node)) return node.map((i) => adaptColors(i, isDark));
  const rec = node as Record<string, unknown>;
  const isNumDomain = Array.isArray(rec['domain']) &&
    rec['domain'].length > 0 &&
    rec['domain'].every((d) => typeof d === 'number');
  const out: Record<string, unknown> = isNumDomain &&
    'range' in rec &&
    rec['clamp'] === undefined
    ? { clamp: true }
    : {};
  for (const [k, v] of Object.entries(rec)) {
    if (k === 'datasets' || k === 'data') out[k] = v;
    else if (typeof v === 'string') out[k] = mapColorToken(k, v, isDark);
    else if (k === 'range' &&
      Array.isArray(v))
      out[k] = v.map((i) => (typeof i === 'string'
        ? mapColorToken(
          'color',
          i,
          isDark
        )
        : adaptColors(
          i,
          isDark
        )));
    else out[k] = adaptColors(v, isDark);
  }
  return out;
}

function mergeConfig(base: Record<string, unknown>, override?: Record<string, unknown>): Record<string, unknown> {
  if (!override) return base;
  const out: Record<string, unknown> = { ...base };
  for (const [k, v] of Object.entries(override)) {
    const cur = out[k];
    out[k] = cur && v && typeof cur === 'object' && typeof v === 'object' && !Array.isArray(cur) && !Array.isArray(v)
      ? mergeConfig(cur as Record<string, unknown>, v as Record<string, unknown>)
      : v;
  }
  return out;
}

export interface VegaChartProps {
  spec: VisualizationSpec | Record<string, unknown> | string | null | undefined;
  options?: EmbedOptions | undefined; height?: number | string | undefined; width?: number | string | undefined;
  className?: string | undefined; isLoading?: boolean | undefined; isDark?: boolean | undefined;
  onViewCreated?: ((result: Result) => void) | undefined; onError?: ((error: Error) => void) | undefined;
  actions?: boolean | { export?: boolean; source?: boolean; compiled?: boolean; editor?: boolean } | undefined;
  title?: string | undefined; description?: string | undefined;
}

export function VegaChart({
  spec,
  options = DEFAULT_OPTS,
  height = 280,
  width = '100%',
  className = '',
  isLoading = false,
  isDark: propDark,
  onViewCreated,
  onError,
  actions = false,
  title,
  description
}: VegaChartProps): React.JSX.Element {
  const containerRef = useRef<HTMLDivElement>(null), viewRef = useRef<Result | null>(null);
  const [renderError, setRenderError] = useState<string | null>(null), [isRendering, setIsRendering] = useState(false);
  const [overrideLowMemory, setOverrideLowMemory] = useState(false);
  const storeTheme = useUIStore((s) => s.theme), isDark = propDark ?? storeTheme === 'dark';
  const isLowMemory = useJobStore((s) => s.isLowMemory);
  const pausedByMemory = isLowMemory && !overrideLowMemory;
  const onCreatedRef = useRef(onViewCreated);
  onCreatedRef.current = onViewCreated;
  const onErrRef = useRef(onError);
  onErrRef.current = onError;

  useEffect(() => { if (!isLowMemory) setOverrideLowMemory(false); }, [isLowMemory]);

  const specKey = useMemo(
    () => {
      if (!spec)
        return '';
      if (typeof spec === 'string')
        return spec;
      try {
        return JSON.stringify(spec);
      } catch {
        return '';
      }
    },
    [spec]
  );
  const isDefaultOpts = options === DEFAULT_OPTS;
  const optionsKey = useMemo(
    () => {
      if (isDefaultOpts)
        return '';
      try {
        return JSON.stringify(options);
      } catch {
        return '';
      }
    },
    [options, isDefaultOpts]
  );
  const stableSpecRef = useRef<{ key: string; hasSpec: boolean; value: VegaChartProps['spec'] }>({
    key: specKey,
    hasSpec: Boolean(spec),
    value: spec,
  });
  if (
    stableSpecRef.current.key !== specKey ||
    stableSpecRef.current.hasSpec !== Boolean(spec) ||
    (specKey === '' && stableSpecRef.current.value !== spec)
  ) {
    stableSpecRef.current = { key: specKey, hasSpec: Boolean(spec), value: spec };
  }
  const stableSpec = stableSpecRef.current.value;
  const stableOptsRef = useRef<{ key: string; isDefault: boolean; value: EmbedOptions }>({
    key: optionsKey,
    isDefault: isDefaultOpts,
    value: options,
  });
  if (
    stableOptsRef.current.key !== optionsKey ||
    stableOptsRef.current.isDefault !== isDefaultOpts ||
    (!isDefaultOpts && optionsKey === '' && stableOptsRef.current.value !== options)
  ) {
    stableOptsRef.current = { key: optionsKey, isDefault: isDefaultOpts, value: options };
  }
  const stableOpts = stableOptsRef.current.value;
  const offset = title || description ? 60 : 0;
  const chartHeight = typeof height === 'number' ? Math.max(1, height - offset) : undefined;

  useEffect(() => {
    let cancelled = false;
    const el = containerRef.current;
    const cleanup = () => {
      if (viewRef.current) {
        try {
          viewRef.current.finalize();
        } catch { /* ignore */ }
        viewRef.current = null;
      }
    };
    cleanup();
    if (el) el.innerHTML = '';
    if (!stableSpec || !el || pausedByMemory) { setRenderError(null); setIsRendering(false); return; }
    setIsRendering(true);
    setRenderError(null);
    let parsedObj: Record<string, unknown>;
    try {
      const raw: unknown = typeof stableSpec === 'string' ? JSON.parse(stableSpec) : stableSpec;
      if (!raw ||
        typeof raw !== 'object' ||
        Array.isArray(raw))
        throw new Error('Vega specification must be a JSON object');
      parsedObj = raw as Record<string, unknown>;
    } catch (err: unknown) {
      const e = err instanceof Error ? err : new Error(String(err));
      setIsRendering(false); setRenderError(e.message || 'Invalid Vega chart specification'); onErrRef.current?.(e);
      return;
    }
    const multi = ['vconcat', 'hconcat', 'concat', 'facet', 'repeat'].some((k) => k in parsedObj);
    const stepW = typeof parsedObj['width'] === 'object' && parsedObj['width'] !== null;
    const base: Record<string, unknown> = {
      ...(!multi &&
        !stepW
        ? {
          width: 'container',
          ...(chartHeight !== undefined
            ? { height: chartHeight }
            : {}),
          autosize: {
            type: 'fit',
            contains: 'padding'
          }
        }
        : {}),
      ...parsedObj
    };
    if (!multi && !stepW && typeof base['width'] === 'number') base['width'] = 'container';
    const processed = adaptColors(base, isDark) as VisualizationSpec;
    const baseTheme = isDark ? FUSE_DARK_CHART_THEME : FUSE_LIGHT_CHART_THEME;
    const optConfig = typeof stableOpts.config === 'object' &&
      stableOpts.config !== null
      ? (stableOpts.config as Record<string, unknown>)
      : undefined;
    const mergedConfig = mergeConfig(baseTheme, optConfig);
    loadVegaRuntime().then(({ embed, offlineLoader }) => {
      if (cancelled) return;
      return embed(
        el,
        processed,
        {
          actions,
          ast: true,
          defaultStyle: true,
          renderer: 'svg',
          ...stableOpts,
          config: mergedConfig,
          ...(offlineLoader
            ? { loader: offlineLoader }
            : {})
        }
      ).then((res) => {
        if (cancelled) { res.finalize(); return; }
        viewRef.current = res;
        setIsRendering(false);
        onCreatedRef.current?.(res);
      });
    }).catch((err: unknown) => {
      if (cancelled) return;
      cleanup(); el.innerHTML = '';
      const e = err instanceof Error ? err : new Error(String(err));
      setIsRendering(false); setRenderError(e.message || 'Failed to render Vega chart'); onErrRef.current?.(e);
    });
    return () => { cancelled = true; cleanup(); if (el) el.innerHTML = ''; };
  }, [stableSpec, stableOpts, chartHeight, actions, isDark, pausedByMemory]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    let t: ReturnType<typeof setTimeout> | null = null;
    const obs = new ResizeObserver(() => {
      if (t)
        clearTimeout(t);
      t = setTimeout(
        () => {
          if (viewRef.current) {
            try {
              void viewRef.current.view.resize().runAsync().catch(() => { });
            } catch { /* ignore */ }
          }
        },
        100
      );
    });
    obs.observe(el);
    return () => { if (t) clearTimeout(t); obs.disconnect(); };
  }, []);

  return (
    <div
      className={`flex flex-col p-4 rounded-xl bg-card border border-border shadow-sm ${className}`}
      style={{ width }}
    >
      {(title ||
        description) &&
        <div className="mb-3 space-y-1">
          {title &&
            <h3 className="text-base leading-6 font-semibold text-foreground">
              {title}
            </h3>}
          {description &&
            <p className="text-xs text-muted-foreground">
              {description}
            </p>}
        </div>}
      <div className="relative flex-1 min-h-[160px] flex items-start justify-center overflow-auto">
        {!pausedByMemory && (isLoading || isRendering) && (
          <div
            role="status"
            aria-label="Loading chart"
            data-testid="vega-chart-skeleton"
            className="absolute inset-0 z-10 flex flex-col justify-end gap-2 bg-card p-4"
          >
            <div className="flex flex-1 items-end gap-2 pt-2">
              <div className="h-2/5 flex-1 rounded-sm bg-muted" />
              <div className="h-4/5 flex-1 rounded-sm bg-muted" />
              <div className="h-3/5 flex-1 rounded-sm bg-muted" />
              <div className="h-full flex-1 rounded-sm bg-muted" />
              <div className="h-1/2 flex-1 rounded-sm bg-muted" />
            </div>
            <div className="h-2 w-full rounded-sm bg-muted" />
          </div>
        )}
        {pausedByMemory && (
          <div
            role="status"
            className="my-auto flex flex-col items-center justify-center p-4 text-center space-y-2 bg-stale-tint border border-stale/40 rounded-lg max-w-md"
          >
            <AlertTriangle className="w-5 h-5 text-stale" aria-hidden="true" />
            <div className="text-xs font-semibold text-foreground">Chart rendering paused (low memory)</div>
            <p className="text-xs text-muted-foreground">Host memory is low. Heavy SVG rendering is paused to keep the workbench responsive.</p>
            <button
              type="button"
              onClick={() => setOverrideLowMemory(true)}
              className="min-h-[28px] px-3 py-1.5 text-xs font-medium rounded-md bg-card border border-border text-foreground hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >Render chart anyway</button>
          </div>
        )}
        {!spec &&
          !pausedByMemory &&
          !isLoading &&
          !isRendering &&
          <div className="my-auto flex flex-col items-center justify-center py-10 text-muted-foreground space-y-2">
            <BarChart3
              className="w-8 h-8 opacity-40"
              aria-hidden="true"
            />
            <span className="text-xs">No chart specification provided</span>
          </div>}
        {renderError &&
          !pausedByMemory &&
          <div className="my-auto flex flex-col items-center justify-center p-4 text-center space-y-2 bg-destructive-tint border border-destructive/30 rounded-lg max-w-md">
            <AlertTriangle
              className="w-5 h-5 text-destructive"
              aria-hidden="true"
            />
            <div className="text-xs font-semibold text-destructive">Vega Rendering Error</div>
            <p className="text-xs text-destructive/80 font-mono break-all">
              {renderError}
            </p>
          </div>}
        <div
          ref={containerRef}
          className={`w-full flex items-start justify-center ${renderError ||
            !spec ||
            pausedByMemory
            ? 'hidden'
            : ''}`}
          style={{
            minHeight: chartHeight ??
              height
          }}
        />
      </div>
    </div>
  );
}
