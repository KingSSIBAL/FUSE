import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { act, cleanup, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  buildPagedJobsResponse,
  buildSystemInfoResponse,
  getListJobsApiV1JobsGetMockHandler,
  getSystemInfoApiV1SystemInfoGetMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { AppShell } from './AppShell';

function setupConsoleEnv(): void {
  localStorage.setItem('fuse_intro_completed', 'true');
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  server.use(
    getSystemInfoApiV1SystemInfoGetMockHandler(() => buildSystemInfoResponse()),
    getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
  );
}

async function teardownConsoleEnv(): Promise<void> {
  cleanup();
  await act(async () => {});
}

describe('SqlConsoleModal read-only DuckDB query execution & RFC 9457 403 guard', () => {
  beforeEach(setupConsoleEnv);
  afterEach(teardownConsoleEnv);

  it('enables TopBar SQL button when project is open, executes Orval query, renders rows/counts, and passes axe', async () => {
    const user = userEvent.setup();
    const capturedBodies: Array<{ sql: string; limit?: number }> = [];
    server.use(
      http.post('*/api/v1/queries/execute', async ({ request }) => {
        const body = (await request.json()) as { sql: string; limit?: number };
        capturedBodies.push(body);
        return HttpResponse.json({
          columns: ['table_name', 'row_count'],
          rows: [
            { table_name: 'src_customers', row_count: 1000 },
            { table_name: 'norm_customers', row_count: 1000 },
          ],
          row_count: 2,
          duration_ms: 4.2,
        });
      }),
    );

    const { container } = renderWithProviders(
      <AppShell>
        <div>Stage Body</div>
      </AppShell>,
    );

    const disabledBtn = await screen.findByTestId('open-sql-console-btn');
    expect((disabledBtn as HTMLButtonElement).disabled).toBe(true);

    act(() => {
      useUIStore.getState().setSelectedProject('proj_sql', {
        id: 'proj_sql',
        name: 'SQL Demo',
        path: 'C:/sql_demo',
        linkMode: 'dedupe_only',
        activeModelVersion: null,
        isModelApplied: false,
        hasSources: true,
        isProfiled: true,
        isNormalized: true,
        hasModel: false,
        hasPredictions: false,
        hasClusters: false,
        labelCount: 0,
      });
    });

    const openBtn = screen.getByTestId('open-sql-console-btn') as HTMLButtonElement;
    expect(openBtn.disabled).toBe(false);
    await user.click(openBtn);

    const runBtn = await screen.findByTestId('run-sql-query-btn');
    await user.click(runBtn);

    const meta = await screen.findByTestId('sql-console-meta');
    expect(meta.textContent).toContain('2 rows');
    expect(meta.textContent).toContain('2 columns');
    expect(screen.getByText('src_customers')).toBeInstanceOf(HTMLElement);
    expect(capturedBodies).toHaveLength(1);
    expect(capturedBodies[0]?.limit).toBe(100);
    expect(await axe(container)).toHaveNoViolations();
  });

  it('surfaces RFC 9457 403 SQL_READ_ONLY_VIOLATION remediation Alert and clears state on project switch', async () => {
    const user = userEvent.setup();
    server.use(
      http.post('*/api/v1/queries/execute', () =>
        typedProblemResponse({
          status: 403,
          code: 'SQL_READ_ONLY_VIOLATION',
          title: 'Write queries are forbidden',
          detail: 'Statement DROP TABLE is not allowed in read-only mode.',
          remediation: 'Only read-only SELECT expressions and approved macros are permitted.',
        }),
      ),
    );

    useUIStore.getState().setSelectedProject('proj_sql_guard', {
      id: 'proj_sql_guard',
      name: 'Guard Demo',
      path: 'C:/guard',
      linkMode: 'dedupe_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: true,
      isProfiled: false,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    useUIStore.getState().openModal('sql_console');

    const { container } = renderWithProviders(
      <AppShell>
        <div>Body</div>
      </AppShell>,
    );

    const runBtn = await screen.findByTestId('run-sql-query-btn');
    await user.click(runBtn);

    const alert = await screen.findByTestId('sql-console-error-alert');
    expect(alert.textContent).toContain('SQL_READ_ONLY_VIOLATION');
    expect(alert.textContent).toContain('Statement DROP TABLE is not allowed in read-only mode.');
    expect(alert.textContent).toContain('Remediation: Only read-only SELECT expressions and approved macros are permitted.');
    expect(await axe(container)).toHaveNoViolations();

    act(() => {
      useUIStore.getState().setSelectedProject('proj_sql_other');
      useUIStore.getState().openModal('sql_console');
    });
    await waitFor(() => {
      expect(screen.queryByTestId('sql-console-error-alert')).toBeNull();
    });
  });
});

describe('SqlConsoleModal project-switch race guard', () => {
  beforeEach(setupConsoleEnv);
  afterEach(teardownConsoleEnv);

  it('ignores stale in-flight SQL execution results after switching selectedProject', async () => {
    const user = userEvent.setup();
    let resolveQuery!: (res: Response) => void;

    server.use(
      http.post('*/api/v1/queries/execute', () => new Promise<Response>((resolve) => {
        resolveQuery = resolve;
      })),
    );

    useUIStore.getState().setSelectedProject('proj_sql_1');
    useUIStore.getState().openModal('sql_console');

    renderWithProviders(
      <AppShell>
        <div>Body</div>
      </AppShell>,
    );

    await user.click(await screen.findByTestId('run-sql-query-btn'));
    expect(typeof resolveQuery).toBe('function');

    act(() => {
      useUIStore.getState().setSelectedProject('proj_sql_2');
      useUIStore.getState().openModal('sql_console');
    });

    await act(async () => {
      resolveQuery(
        HttpResponse.json({
          columns: ['stale_col'],
          rows: [{ stale_col: 'leaked_from_proj_1' }],
          row_count: 1,
          truncated: false,
          elapsed_ms: 12.5,
        }),
      );
    });

    expect(screen.queryByText('leaked_from_proj_1')).toBeNull();
  });

  it('handles limit changes, singular row/col badges, null/boolean/object cell rendering, and non-403 errors', async () => {
    const user = userEvent.setup();
    const capturedLimits: Array<number | undefined> = [];
    let mode: 'singular' | 'err' = 'singular';

    server.use(
      http.post('*/api/v1/queries/execute', async ({ request }) => {
        const body = (await request.json()) as { limit?: number };
        capturedLimits.push(body.limit);
        if (mode === 'err') {
          return typedProblemResponse({
            status: 400,
            code: 'SYNTAX_ERROR',
            title: 'SQL Syntax Error',
            detail: 'Unexpected token near FROM',
          });
        }
        return HttpResponse.json({
          columns: ['single_col'],
          rows: [{ single_col: null }],
          row_count: 1,
          duration_ms: 1.5,
        });
      }),
    );

    useUIStore.getState().setSelectedProject('proj_sql_cells');
    useUIStore.getState().openModal('sql_console');
    renderWithProviders(<AppShell><div>Body</div></AppShell>);

    const limitSel = await screen.findByLabelText('SQL result row limit');
    await user.selectOptions(limitSel, '250');
    await user.click(screen.getByTestId('run-sql-query-btn'));

    const meta = await screen.findByTestId('sql-console-meta');
    expect(meta.textContent).toContain('1 row');
    expect(meta.textContent).toContain('1 column');
    expect(screen.getByText('null')).toBeInstanceOf(HTMLElement);
    expect(capturedLimits[0]).toBe(250);

    // Execute query returning boolean and object values
    server.use(
      http.post('*/api/v1/queries/execute', () =>
        HttpResponse.json({
          columns: ['flag', 'payload'],
          rows: [{ flag: false, payload: { k: 'v' } }],
          row_count: 1,
          duration_ms: 2.0,
        }),
      ),
    );
    await user.click(screen.getByTestId('run-sql-query-btn'));
    expect(await screen.findByText('false')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('{"k":"v"}')).toBeInstanceOf(HTMLElement);

    // Non-403 RFC 9457 error branch
    mode = 'err';
    server.use(
      http.post('*/api/v1/queries/execute', () =>
        typedProblemResponse({
          status: 400,
          code: 'SYNTAX_ERROR',
          title: 'SQL Syntax Error',
          detail: 'Unexpected token near FROM',
        }),
      ),
    );
    await user.click(screen.getByTestId('run-sql-query-btn'));
    const errAlert = await screen.findByTestId('sql-console-error-alert');
    expect(errAlert.textContent).toContain('SQL Syntax Error');
    expect(errAlert.textContent).toContain('Unexpected token near FROM');
  });
});
