/// <reference types="vitest" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';

const CHUNKS: Array<[RegExp | string, string]> = [
  [/[\\/]node_modules[\\/](react|react-dom|scheduler)[\\/]/, 'vendor-react'],
  [/[\\/]node_modules[\\/]vega-lite[\\/]/, 'vendor-vega-lite'],
  [/[\\/]node_modules[\\/](vega-embed|vega-themes|vega-tooltip|vega-interpreter|vega-schema-url-parser|json-stringify-pretty-compact)[\\/]/, 'vendor-vega-embed'],
  [/[\\/]node_modules[\\/](d3-[^\\/]+|delaunator|internmap|robust-predicates|topojson-client)[\\/]/, 'vendor-d3'],
  [/[\\/]node_modules[\\/]vega(-[^\\/]+)?[\\/]/, 'vendor-vega-core'],
  ['@dnd-kit', 'vendor-dndkit'],
  [/@tanstack\/(react-table|react-virtual)/, 'vendor-tanstack-grid'],
  ['@tanstack/react-query', 'vendor-tanstack-query'],
  [/@mantine\/(core|hooks)/, 'vendor-mantine-core'],
  [/@mantine\/(dates|form)|mantine-form-zod-resolver|dayjs/, 'vendor-mantine-forms'],
  ['@mantine/notifications', 'vendor-mantine-ext'],
  ['react-querybuilder', 'vendor-rqb'],
  ['lucide-react', 'vendor-icons'],
  ['@tauri-apps', 'vendor-tauri'],
  [/[\\/]node_modules[\\/].*zod/, 'vendor-zod'],
  [/(@microsoft\/fetch-event-source|zustand)/, 'vendor-state-api'],
];

const isStrykerSandbox =
  __dirname.includes('.stryker-tmp') ||
  process.cwd().includes('.stryker-tmp') ||
  process.argv.some((arg) => arg.includes('@stryker-mutator') || arg.includes('.stryker-tmp')) ||
  Boolean(process.env['STRYKER_MUTATOR_RUNNER']);

const pkgRoot = __dirname.includes('.stryker-tmp') ? path.resolve(__dirname, '../..') : __dirname;

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
      react: path.resolve(pkgRoot, 'node_modules/react'),
      'react-dom': path.resolve(pkgRoot, 'node_modules/react-dom'),
    },
    dedupe: ['react', 'react-dom'],
  },
  clearScreen: false,
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
  },
  envPrefix: ['VITE_', 'TAURI_'],
  build: {
    target: 'chrome105',
    minify: !process.env.TAURI_ENV_DEBUG ? 'esbuild' : false,
    sourcemap: !!process.env.TAURI_ENV_DEBUG,
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (!id.includes('node_modules') || /\.css($|\?)/.test(id)) return undefined;
          return CHUNKS.find(([m]) => (typeof m === 'string' ? id.includes(m) : m.test(id)))?.[1];
        },
      },
    },
  },
  test: {
    environment: 'happy-dom',
    environmentMatchGlobs: [
      ['src/charts/fuseVegaTheme.test.ts', 'node'],
      ['src/features/dashboard/clusterExplorerUtils.test.ts', 'node'],
      ['src/features/matching/blockingRuleSql.test.ts', 'node'],
      ['src/features/matching/comparisonLevelBuilders.test.ts', 'node'],
      ['src/features/matching/comparisonLevelEnvelope.test.ts', 'node'],
      ['src/features/review/labelValidator.test.ts', 'node'],
      ['src/hooks/useJobEventSyncMetadata.test.ts', 'node'],
      ['src/lib/format.test.ts', 'node'],
      ['src/lib/toast.test.ts', 'node'],
      ['src/stages/ingest/profileMappers.test.ts', 'node'],
      ['src/stages/review/reviewSessionHelpers.test.ts', 'node'],
      ['src/state/useJobProgressStore.test.ts', 'node'],
      ['src/state/useJobProgressStoreCoalescing.test.ts', 'node'],
      ['src/state/useReviewStoreUtils.test.ts', 'node'],
      ['src/state/workspacePersistence.test.ts', 'node'],
      ['src/state/workspacePersistenceRaces.test.ts', 'node'],
    ],
    ...(isStrykerSandbox
      ? {}
      : {
          pool: 'threads',
          poolOptions: { threads: { minThreads: 1, maxThreads: process.env['CI'] ? 4 : 6 } },
          testTimeout: 10000,
        }),
    include: isStrykerSandbox
      ? [
          'src/api/client.test.ts',
          'src/api/sse.test.ts',
          'src/hooks/useJobEventSync*.test.ts',
          'src/state/*.test.ts',
          'src/features/review/SltIframeBridge.test.tsx',
          'src/features/review/SltIframeBridge.guards.test.tsx',
          'src/features/review/labelValidator.test.ts',
          'src/hooks/useGlobalHotkeys.test.ts',
          'src/lib/columnUtils.test.ts',
        ]
      : ['src/**/*.{test,spec}.{ts,tsx}'],
    setupFiles: ['./src/test/setup.ts'],
    clearMocks: true,
    restoreMocks: true,
    exclude: ['e2e/**', 'e2e-tauri/**', 'node_modules/**', '.stryker-tmp/**'],
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json-summary'],
      include: ['src/**/*.{ts,tsx}'],
      exclude: [
        'src/api/generated/**',
        'src/bindings.ts',
        'src/test/**',
        'src/vite-env.d.ts',
        'src/main.tsx',
        '**/*.d.ts',
        '**/*.test.*',
        '**/*.spec.*',
      ],
      thresholds: {
        lines: 95,
        branches: 90,
      },
    },
    ...(isStrykerSandbox
      ? {
          server: {
            deps: {
              inline: ['react', 'react-dom', /@mantine\/.*/, /@tanstack\/.*/, /@react-querybuilder\/.*/],
            },
          },
        }
      : {}),
  },
});
