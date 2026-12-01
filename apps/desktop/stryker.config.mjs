export default {
  testRunner: 'vitest',
  checkers: ['typescript'],
  tsconfigFile: 'tsconfig.json',
  plugins: [
    '@stryker-mutator/vitest-runner',
    '@stryker-mutator/typescript-checker',
  ],
  mutate: [
    'src/state/**/*.ts',
    'src/hooks/**/*.ts',
    'src/api/client.ts',
    'src/api/sse.ts',
    'src/features/review/SltIframeBridge.tsx',
    'src/features/review/labelValidator.ts',
    'src/lib/columnUtils.ts',
    '!src/**/*.test.{ts,tsx}',
  ],
  ignoreStatic: true,
  mutator: {
    excludedMutations: ['StringLiteral'],
  },
  vitest: {
    configFile: 'vite.config.ts',
    related: true,
  },
  coverageAnalysis: 'perTest',
  concurrency: 6,
  timeoutMS: 5000,
  timeoutFactor: 1.5,
  cleanTempDir: 'always',
  reporters: ['clear-text', 'progress'],
  thresholds: {
    high: 90,
    low: 85,
    break: 90,
  },
};
