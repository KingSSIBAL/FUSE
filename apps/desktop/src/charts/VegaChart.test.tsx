import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { EmbedOptions, Result } from 'vega-embed';
import { renderWithMantine } from '@/test/utils';
import { useJobStore } from '@/state/useJobStore';
import {
  FUSE_DARK_CHART_THEME,
  FUSE_LIGHT_CHART_THEME,
  OKABE_ITO_PALETTE,
  DIVERGING_MATCH_WEIGHT_PALETTE,
  hasVegaSpecData,
} from './fuseVegaTheme';

const { embedSpy, finalizeSpies, sanitizeOrig } = vi.hoisted(() => ({
  embedSpy: vi.fn(),
  finalizeSpies: [] as Array<ReturnType<typeof vi.fn>>,
  sanitizeOrig: vi.fn((uri: string) => Promise.resolve({ href: uri })),
}));

vi.mock('vega-embed', () => ({
  default: (el: HTMLElement, spec: unknown, opts: EmbedOptions) => embedSpy(el, spec, opts) as Promise<Result>,
}));

vi.mock('vega', () => ({
  loader: () => ({ sanitize: sanitizeOrig }),
}));

import { VegaChart } from './VegaChart';

function resetVegaSpies(): void {
  useJobStore.getState().resetJobStore();
  embedSpy.mockReset();
  finalizeSpies.length = 0;
  embedSpy.mockImplementation(() => {
    const finalize = vi.fn();
    finalizeSpies.push(finalize);
    return Promise.resolve({
      finalize,
      view: { resize: () => ({ runAsync: () => Promise.resolve() }) },
    } as unknown as Result);
  });
}

describe('VegaChart teardown (C-12) & fuseVegaTheme Okabe-Ito tokens (S-15)', () => {
  beforeEach(resetVegaSpies);

  it('passes FUSE_LIGHT_CHART_THEME / FUSE_DARK_CHART_THEME and calls view.finalize() on spec swap & unmount', async () => {
    const specA = { mark: 'bar', data: { values: [{ x: 1, y: 2 }] } };
    const specB = { mark: 'line', data: { values: [{ x: 1, y: 5 }] } };

    const { rerender, unmount } = renderWithMantine(<VegaChart spec={specA} isDark={false} />);

    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));
    const firstOpts = embedSpy.mock.calls[0]?.[2] as EmbedOptions | undefined;
    expect(firstOpts?.config).toEqual(FUSE_LIGHT_CHART_THEME);
    expect(firstOpts?.actions).toBe(false);

    const loader = firstOpts?.loader as { sanitize: (uri: string) => Promise<unknown> } | undefined;
    await expect(loader?.sanitize('https://vega.github.io/data.json')).rejects.toThrow(/offline mode/i);
    await expect(loader?.sanitize('data:application/json,{}')).resolves.toEqual({ href: 'data:application/json,{}' });

    rerender(<VegaChart spec={specB} isDark={true} />);
    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(2));
    expect(finalizeSpies[0]).toHaveBeenCalledTimes(1);
    const secondOpts = embedSpy.mock.calls[1]?.[2] as EmbedOptions | undefined;
    expect(secondOpts?.config).toEqual(FUSE_DARK_CHART_THEME);

    unmount();
    expect(finalizeSpies[1]).toHaveBeenCalledTimes(1);
  });

  it('enforces Okabe-Ito colorblind-safe palette, dark sequential ramp inversion, and dark diverging tokens', () => {
    expect(OKABE_ITO_PALETTE[0]).toBe('#0072B2');
    expect(DIVERGING_MATCH_WEIGHT_PALETTE).toEqual(['#C2410C', '#94A3B8', '#0072B2']);
    const lightRange = FUSE_LIGHT_CHART_THEME.range as { ramp: string[]; diverging: string[] };
    const darkRange = FUSE_DARK_CHART_THEME.range as { ramp: string[]; diverging: string[] };
    expect(lightRange.ramp).toEqual(['#CCFBF1', '#0F766E', '#134E4A']);
    expect(lightRange.diverging).toEqual(['#C2410C', '#94A3B8', '#0072B2']);
    expect(darkRange.ramp).toEqual(['#134E4A', '#0F766E', '#2DD4BF', '#CCFBF1']);
    expect(darkRange.diverging).toEqual(['#FB923C', '#64748B', '#60A5FA']);
    expect((FUSE_DARK_CHART_THEME.header as Record<string, unknown>).labelColor).toBe('#f8fafc');
    expect((FUSE_LIGHT_CHART_THEME.header as Record<string, unknown>).labelColor).toBe('#0F172A');
    expect(hasVegaSpecData({ data: { values: [] } })).toBe(false);
    expect(hasVegaSpecData({ data: { values: [{ a: 1 }] } })).toBe(true);
  });

  it('adapts dark-mode inline text/grid colors and clamps only numeric domain scales', async () => {
    const darkSpec = {
      mark: 'bar',
      data: { values: [{ k: 'red', v: -12 }] },
      encoding: {
        x: { field: 'v', axis: { labelColor: 'black', gridColor: '#ddd' } },
        color: { field: 'v', scale: { domain: [-10, 0, 10], range: ['red', '#bbbbbb', 'green'] } },
        shape: { field: 'k', scale: { domain: ['a', 'b'], range: ['circle', 'square'] } },
      },
    };
    const { unmount } = renderWithMantine(<VegaChart spec={darkSpec} isDark={true} />);
    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));
    const processed = embedSpy.mock.calls[0]?.[1] as {
      encoding: {
        x: { axis: { labelColor: string; gridColor: string } };
        color: { scale: { clamp?: boolean; range: string[] } };
        shape: { scale: { clamp?: boolean } };
      };
    };
    expect(processed.encoding.x.axis).toEqual({ labelColor: '#f8fafc', gridColor: '#1F2937' });
    expect(processed.encoding.color.scale.clamp).toBe(true);
    expect(processed.encoding.color.scale.range).toEqual(['#C2410C', '#bbbbbb', '#0072B2']);
    expect(processed.encoding.shape.scale.clamp).toBeUndefined();
    unmount();
  });
});

describe('VegaChart responsive layout & dataset detection', () => {
  beforeEach(resetVegaSpies);

  it('overrides fixed integer width with container on single-view specs and preserves multi-view width', async () => {
    const singleSpec = { mark: 'bar', width: 400, data: { values: [{ x: 1 }] } };
    const { rerender, unmount } = renderWithMantine(<VegaChart spec={singleSpec} />);
    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));
    const processedSingle = embedSpy.mock.calls[0]?.[1] as Record<string, unknown>;
    expect(processedSingle.width).toBe('container');

    const multiSpec = { vconcat: [{ mark: 'bar' }], width: 400 };
    rerender(<VegaChart spec={multiSpec} />);
    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(2));
    const processedMulti = embedSpy.mock.calls[1]?.[1] as Record<string, unknown>;
    expect(processedMulti.width).toBe(400);
    unmount();
  });

  it('checks datasets and falls back to data.values across object, array, and layered forms', () => {
    expect(hasVegaSpecData({ datasets: {}, data: { values: [{ a: 1 }] } })).toBe(true);
    expect(hasVegaSpecData({ datasets: {}, data: { values: [] } })).toBe(false);
    expect(hasVegaSpecData({ datasets: { table: [{ a: 1 }] } })).toBe(true);
    expect(hasVegaSpecData({ datasets: { table: [] }, data: { values: [{ a: 1 }] } })).toBe(true);

    expect(hasVegaSpecData({ data: [] })).toBe(false);
    expect(hasVegaSpecData({ data: [{ values: [] }] })).toBe(false);
    expect(hasVegaSpecData({ data: [{ values: [{ x: 1 }] }] })).toBe(true);
    expect(hasVegaSpecData({ data: [{ x: 1, y: 2 }] })).toBe(true);
    expect(hasVegaSpecData({ data: [{ url: 'https://example.com/data.json' }] })).toBe(true);

    expect(hasVegaSpecData({ data: {} })).toBe(false);
    expect(hasVegaSpecData({ data: { values: { a: 1, b: 2 } } })).toBe(true);
    expect(hasVegaSpecData({ data: { url: 'data/records.csv' } })).toBe(true);
    expect(hasVegaSpecData({ data: { name: 'source_table' } })).toBe(true);
    expect(hasVegaSpecData({ data: { sequence: { start: 0, stop: 10 } } })).toBe(true);

    expect(hasVegaSpecData({ datasets: {} })).toBe(false);
    expect(hasVegaSpecData({ datasets: { table: [] } })).toBe(false);
    expect(hasVegaSpecData({ datasets: { table: [] }, data: {} })).toBe(false);
    expect(hasVegaSpecData({ datasets: { table: [{ id: 1 }] }, data: {} })).toBe(true);

    expect(hasVegaSpecData({ layer: [{ data: { values: [] } }] })).toBe(false);
    expect(hasVegaSpecData({ layer: [{ data: { values: [{ id: 1 }] } }] })).toBe(true);
    expect(hasVegaSpecData({ datasets: { d1: [] }, data: { name: 'd1' } })).toBe(false);
    expect(hasVegaSpecData({ datasets: { d1: [{ id: 1 }] }, data: { name: 'd1' } })).toBe(true);
    expect(hasVegaSpecData({ datasets: { d1: [] }, layer: [{ data: { name: 'd1' } }] })).toBe(false);
    expect(hasVegaSpecData({ datasets: { d1: [] }, vconcat: [{ data: { name: 'd1' } }] })).toBe(false);
    expect(hasVegaSpecData({ datasets: { d1: [], d2: [{ id: 1 }] }, hconcat: [{ data: { name: 'd1' } }, { data: { name: 'd2' } }] })).toBe(true);
    expect(hasVegaSpecData({ datasets: { d1: [] }, spec: { data: { name: 'd1' } } })).toBe(false);
    expect(hasVegaSpecData({ datasets: { d1: [] }, data: { name: 'd2' } })).toBe(false);
    expect(hasVegaSpecData({ datasets: { d1: [{ id: 1 }] }, data: { name: 'd2' } })).toBe(false);
    expect(hasVegaSpecData({ datasets: { d1: [{ id: 1 }] }, layer: [{ data: { name: 'd2' } }] })).toBe(false);
  });
});

describe('VegaChart options merging, low-memory guard & height calculation', () => {
  beforeEach(resetVegaSpies);

  it('merges fuseVegaTheme into embed options when custom options are provided', async () => {
    const spec = { mark: 'bar', data: { values: [{ job: 'indexing', progress: 80 }] } };
    const customOpts: EmbedOptions = {
      renderer: 'canvas',
      tooltip: { theme: 'custom-job-theme' },
    };

    const { unmount } = renderWithMantine(<VegaChart spec={spec} isDark={true} options={customOpts} />);

    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));
    const passedOpts = embedSpy.mock.calls[0]?.[2] as EmbedOptions | undefined;

    expect(passedOpts?.config).toEqual(FUSE_DARK_CHART_THEME);
    const cfg = passedOpts?.config as
      | { background?: string; font?: string; range?: { category?: string[]; diverging?: string[] } }
      | undefined;
    expect(cfg?.background).toBe('transparent');
    expect(cfg?.font).toBe("'Inter Variable', system-ui, -apple-system, sans-serif");
    expect(cfg?.range?.category).toContain('#0072B2');
    expect(cfg?.range?.category).toContain('#E69F00');
    expect(cfg?.range?.diverging).toEqual(['#FB923C', '#64748B', '#60A5FA']);
    expect(passedOpts?.renderer).toBe('canvas');
    expect(passedOpts?.tooltip).toEqual({ theme: 'custom-job-theme' });
    expect(passedOpts?.ast).toBe(true);

    unmount();
  });

  it('pauses rendering and finalizes active view on isLowMemory with an override that resets when memory recovers', async () => {
    const user = userEvent.setup();
    const spec = { mark: 'bar', data: { values: [{ x: 1 }] } };
    const { unmount } = renderWithMantine(<VegaChart spec={spec} isDark={false} />);

    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));

    act(() => {
      useJobStore.getState().handleJobEvent({ event_type: 'governor.low_memory' });
    });
    await waitFor(() => expect(finalizeSpies[0]).toHaveBeenCalledTimes(1));
    const overrideBtn = screen.getByRole('button', { name: 'Render chart anyway' });
    expect(overrideBtn).toBeInstanceOf(HTMLElement);

    await user.click(overrideBtn);
    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(2));

    act(() => {
      useJobStore.getState().dismissLowMemoryAlert();
    });
    await waitFor(() => expect(useJobStore.getState().isLowMemory).toBe(false));
    act(() => {
      useJobStore.getState().handleJobEvent({ event_type: 'governor.low_memory' });
    });
    await waitFor(() => expect(screen.getByRole('button', { name: 'Render chart anyway' })).toBeInstanceOf(HTMLElement));

    unmount();
  });

  it('JSON-parses string specs before embed, reports invalid JSON strings, and merges options.config onto FUSE theme', async () => {
    const jsonSpec = JSON.stringify({ mark: 'point', width: 320, data: { values: [{ x: 2 }] } });
    const cfgOpts: EmbedOptions = { config: { axis: { labelAngle: -45 } } as NonNullable<EmbedOptions['config']> };
    const { rerender, unmount } = renderWithMantine(<VegaChart spec={jsonSpec} isDark={false} options={cfgOpts} />);

    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));
    const passedSpec = embedSpy.mock.calls[0]?.[1] as Record<string, unknown>;
    const passedOpts = embedSpy.mock.calls[0]?.[2] as EmbedOptions | undefined;
    expect(typeof passedSpec).toBe('object');
    expect(passedSpec.width).toBe('container');
    const mergedCfg = passedOpts?.config as
      | { font?: string; axis?: { labelAngle?: number; labelFontSize?: number } }
      | undefined;
    expect(mergedCfg?.font).toBe(FUSE_LIGHT_CHART_THEME.font);
    expect(mergedCfg?.axis?.labelAngle).toBe(-45);
    expect(mergedCfg?.axis?.labelFontSize).toBe(12);

    const onError = vi.fn();
    rerender(<VegaChart spec="{not-valid-json" onError={onError} />);
    await waitFor(() => expect(onError).toHaveBeenCalledTimes(1));
    expect(screen.getByText('Vega Rendering Error')).toBeInstanceOf(HTMLElement);

    unmount();
  });

  it('subtracts title/description offset from container minHeight and omits height for CSS string heights', async () => {
    const spec = { mark: 'bar', data: { values: [{ x: 1 }] } };
    const { rerender, unmount } = renderWithMantine(<VegaChart spec={spec} title="Titled Chart" height={280} />);

    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));
    const numEl = embedSpy.mock.calls[0]?.[0] as HTMLElement;
    const numSpec = embedSpy.mock.calls[0]?.[1] as Record<string, unknown>;
    expect(numSpec.height).toBe(220);
    expect(numEl.style.minHeight).toBe('220px');

    rerender(<VegaChart spec={spec} title="Titled Chart" height="100%" />);
    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(2));
    const strEl = embedSpy.mock.calls[1]?.[0] as HTMLElement;
    const strSpec = embedSpy.mock.calls[1]?.[1] as Record<string, unknown>;
    expect('height' in strSpec).toBe(false);
    expect(strEl.style.minHeight).toBe('100%');

    unmount();
  });

  it('renders h3 card heading (never h4) and static skeleton placeholder without spinner when loading', () => {
    const { container, unmount } = renderWithMantine(
      <VegaChart spec={null} title="Card Chart Heading" description="Distribution summary" isLoading={true} />,
    );
    const heading = screen.getByRole('heading', { level: 3, name: 'Card Chart Heading' });
    expect(heading).toBeInstanceOf(HTMLElement);
    expect(container.querySelector('h4')).toBeNull();
    expect(screen.getByTestId('vega-chart-skeleton')).toBeInstanceOf(HTMLElement);
    expect(container.querySelector('.animate-spin')).toBeNull();
    unmount();
  });
});

describe('VegaChart color swaps, error branches & ResizeObserver', () => {
  beforeEach(resetVegaSpies);

  it('covers light/dark color swaps, non-object specs, embed rejection, callbacks, and ResizeObserver', async () => {
    const onViewCreated = vi.fn();
    const onError = vi.fn();
    const resizeCalls = vi.fn(() => ({ runAsync: () => Promise.resolve() }));
    const resizeHolder: { fn: (() => void) | null } = { fn: null };
    const origRO = globalThis.ResizeObserver;
    globalThis.ResizeObserver = class {
      constructor(cb: ResizeObserverCallback) {
        resizeHolder.fn = () => cb([], this as unknown as ResizeObserver);
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    };

    try {
      embedSpy.mockImplementationOnce(() => {
        const finalize = vi.fn();
        finalizeSpies.push(finalize);
        return Promise.resolve({ finalize, view: { resize: resizeCalls } } as unknown as Result);
      });
      const lightSpec = {
        mark: 'bar',
        data: { values: [{ x: 1 }] },
        encoding: {
          color: { value: '#e2e8f0' },
          fill: { value: 'gray' },
          stroke: { scale: { range: ['#aaa', { nested: 'red' }] } },
        },
      };
      const { rerender, unmount } = renderWithMantine(
        <VegaChart spec={lightSpec} isDark={false} onViewCreated={onViewCreated} onError={onError} />,
      );
      await waitFor(() => expect(onViewCreated).toHaveBeenCalledTimes(1));
      const pLight = embedSpy.mock.calls[0]?.[1] as { encoding: { color: { value: string }; fill: { value: string } } };
      expect(pLight.encoding.color.value).toBe('#0F172A');
      expect(pLight.encoding.fill.value).toBe('#94A3B8');

      vi.useFakeTimers();
      resizeHolder.fn?.();
      resizeHolder.fn?.();
      vi.advanceTimersByTime(120);
      vi.useRealTimers();
      expect(resizeCalls).toHaveBeenCalledTimes(1);

      // JSON array spec rejected
      rerender(<VegaChart spec="[1, 2, 3]" onError={onError} />);
      await waitFor(() => expect(onError).toHaveBeenCalledTimes(1));

      // embed() rejection handled cleanly
      embedSpy.mockRejectedValueOnce(new Error('SVG render exploded'));
      rerender(<VegaChart spec={{ mark: 'line', data: { values: [{ x: 2 }] } }} isDark={true} onError={onError} />);
      await waitFor(() => expect(screen.getByText('SVG render exploded')).toBeInstanceOf(HTMLElement));
      expect(onError).toHaveBeenCalledTimes(2);
      unmount();
    } finally {
      globalThis.ResizeObserver = origRO;
    }
  });
});
