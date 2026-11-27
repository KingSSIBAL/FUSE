import { defineConfig } from 'orval';

export default defineConfig({
  fused: {
    input: '../../openapi.json',
    output: {
      mode: 'single',
      target: './src/api/generated/endpoints.ts',
      schemas: './src/api/generated/model',
      client: 'react-query',
      httpClient: 'fetch',
      clean: true,
      mock: {
        inline: false,
        generators: [
          {
            type: 'msw',
            delay: false,
            useExamples: true,
          },
        ],
      },
      override: {
        mock: {
          exactOptional: true,
        },
        mutator: {
          path: './src/api/client.ts',
          name: 'orvalFetch',
        },
      },
    },
  },
});
