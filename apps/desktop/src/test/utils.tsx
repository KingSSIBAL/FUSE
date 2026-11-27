import React from 'react';
import { render, type RenderOptions, type RenderResult } from '@testing-library/react';
import { MantineProvider } from '@mantine/core';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { EngineProvider } from '@/context/EngineContext';
import { type EngineEndpoint } from '@/api/client';

export const TEST_ENDPOINT: EngineEndpoint = {
  port: 8001,
  token: 'dev-token',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
};

export function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false, gcTime: 0, staleTime: 0 },
      mutations: { retry: false },
    },
  });
}

export function renderWithMantine(ui: React.ReactElement, options?: Omit<RenderOptions, 'wrapper'>): RenderResult {
  return render(ui, {
    wrapper: ({ children }) => <MantineProvider defaultColorScheme="light">{children}</MantineProvider>,
    ...options,
  });
}

export function renderWithProviders(
  ui: React.ReactElement,
  options?: Omit<RenderOptions, 'wrapper'> & { queryClient?: QueryClient | undefined },
): RenderResult & { queryClient: QueryClient } {
  const queryClient = options?.queryClient ?? createTestQueryClient();
  const res = render(ui, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={queryClient}>
        <EngineProvider>
          <MantineProvider defaultColorScheme="light">{children}</MantineProvider>
        </EngineProvider>
      </QueryClientProvider>
    ),
    ...options,
  });
  return { ...res, queryClient };
}
