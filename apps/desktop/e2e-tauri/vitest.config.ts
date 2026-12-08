import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    include: ['e2e-tauri/**/*.test.ts'],
    clearMocks: true,
    restoreMocks: true,
    testTimeout: 15_000,
  },
});
