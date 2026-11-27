import React from 'react';
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import type { ColumnDef } from '@tanstack/react-table';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { DataGrid } from '@/components/common/DataGrid';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { LazySqlCodeEditor } from '@/components/common/LazySqlCodeEditor';
import { SortableList } from '@/components/common/SortableList';
import { StageErrorFallback } from '@/components/ui/StageErrorFallback';
import * as clipboardMod from '@/lib/clipboard';

vi.mock('@/components/common/SqlCodeEditorInner', () => ({
  default: (): React.JSX.Element => {
    throw new Error('CodeMirror load failure');
  },
}));

function resetAllStores(): void {
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
}

describe('Common components: DataGrid & GlossaryTerm', () => {
  beforeEach(resetAllStores);

  it('renders > 100 rows cleanly via DataGrid virtualization and enforces 10,000-row cap banner only when sorted', () => {
    const rows = Array.from({ length: 150 }, (_, i) => ({ id: `rec_${i + 1}`, score: i * 0.5 }));
    const columns: Array<ColumnDef<Record<string, unknown>>> = [
      { accessorKey: 'id', header: 'Record ID' },
      { accessorKey: 'score', header: 'Score', meta: { isNumeric: true } },
    ];

    const { rerender } = renderWithProviders(
      <DataGrid data={rows} columns={columns} pageSize={150} totalRows={20000} pageIndex={67} onPageChange={() => {}} />,
    );

    expect(screen.getByRole('region', { name: 'Data Grid' })).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('rec_1')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/Reached 10,000-row sorted inspection cap/i)).toBeNull();

    rerender(
      <DataGrid
        data={rows}
        columns={columns}
        pageSize={150}
        totalRows={20000}
        pageIndex={67}
        sorting={[{ id: 'score', desc: false }]}
        onPageChange={() => {}}
      />,
    );
    expect(screen.getByText(/Reached 10,000-row sorted inspection cap/i)).toBeInstanceOf(HTMLElement);
  });

  it('GlossaryTerm uses aria-describedby pointing to a non-null element even when closed and passes axe', async () => {
    const { container } = renderWithProviders(<GlossaryTerm term="match_weight" displayText="Evidence Score" />);
    const termEl = screen.getByRole('button');
    expect(termEl.textContent).toBe('Evidence Score');
    expect(termEl.getAttribute('aria-label')).toBeNull();
    const descId = termEl.getAttribute('aria-describedby');
    expect(descId).not.toBeNull();
    const descEl = descId ? document.getElementById(descId) : null;
    expect(descEl).not.toBeNull();
    expect(descEl?.textContent).toContain('Match Weight');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('GlossaryTerm opens accessible Popover, deep-links via Learn more, handles Escape/outside click, and renders unknown terms', async () => {
    const user = userEvent.setup();
    const { container, rerender } = renderWithProviders(
      <div>
        <GlossaryTerm term="Dirichlet Shrinkage" displayText="Dirichlet prior" />
        <GlossaryTerm term="unknown_nonexistent_term" displayText="Plain fallback" />
      </div>,
    );

    expect(screen.getByText('Plain fallback').getAttribute('role')).toBeNull();
    const trigger = screen.getByRole('button', { name: 'Dirichlet prior' });
    expect(trigger.getAttribute('aria-expanded')).toBe('false');

    await user.click(trigger);
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    const dialog = screen.getByRole('dialog', { name: 'Dirichlet prior' });
    expect(dialog.textContent).toContain('Dirichlet-Multinomial Shrinkage');
    expect(dialog.textContent).toContain('alpha_0 = 20.0');
    expect(await axe(container)).toHaveNoViolations();

    const learnMoreBtn = screen.getByRole('button', { name: /Learn more/i });
    expect(learnMoreBtn.className).toContain('min-h-[28px]');
    await user.click(learnMoreBtn);

    expect(trigger.getAttribute('aria-expanded')).toBe('false');
    expect(useUIStore.getState().activeModal).toBe('docs');
    expect(useUIStore.getState().modalPayload).toEqual({ tab: 'glossary', term: 'dirichlet_shrinkage' });

    fireEvent.keyDown(trigger, { key: 'Enter' });
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    fireEvent.keyDown(trigger, { key: 'Escape' });
    expect(trigger.getAttribute('aria-expanded')).toBe('false');

    fireEvent.mouseEnter(trigger);
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    fireEvent.mouseLeave(trigger, { relatedTarget: document.body });
    fireEvent.pointerDown(document.body);
    expect(trigger.getAttribute('aria-expanded')).toBe('false');

    rerender(<GlossaryTerm term="hairball_gate" defaultOpen />);
    expect(screen.getByRole('dialog', { name: 'hairball_gate' })).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Oversized Hairball Gate')).toBeInstanceOf(HTMLElement);
  });

  it('DataGrid performs client-side sorting when totalRows > data.length but onSortingChange is omitted', async () => {
    const user = userEvent.setup();
    const rows = [{ id: 'b_row', val: 2 }, { id: 'a_row', val: 1 }];
    const columns: Array<ColumnDef<{ id: string; val: number }>> = [{ accessorKey: 'id', header: 'ID' }, { accessorKey: 'val', header: 'Val' }];
    renderWithProviders(<DataGrid data={rows} columns={columns} totalRows={100} pageSize={10} />);
    await user.click(screen.getByRole('columnheader', { name: 'ID' }));
    const tableRows = screen.getAllByRole('row');
    expect(tableRows[1]?.textContent).toContain('a_row');
    expect(tableRows[2]?.textContent).toContain('b_row');
  });

  it('DataGrid resets to page 0 on sort, handles pageSize <= 0 without NaN, and forwards shiftKey on keyboard multi-sort', () => {
    const rows = [
      { id: 'r1', group: 'B', score: 2 },
      { id: 'r2', group: 'A', score: 3 },
      { id: 'r3', group: 'A', score: 1 },
    ];
    const columns: Array<ColumnDef<{ id: string; group: string; score: number }>> = [
      { accessorKey: 'id', header: 'ID' },
      { accessorKey: 'group', header: 'Group' },
      { accessorKey: 'score', header: 'Score' },
    ];

    const onPageChange = vi.fn();
    const { rerender } = renderWithProviders(
      <DataGrid data={rows} columns={columns} pageSize={0} pageIndex={1} onPageChange={onPageChange} />,
    );
    expect(screen.queryByText(/NaN/)).toBeNull();
    expect(screen.getByText('r1')).toBeInstanceOf(HTMLElement);

    rerender(<DataGrid data={rows} columns={columns} pageSize={1} pageIndex={1} onPageChange={onPageChange} />);
    const groupHeader = screen.getByRole('columnheader', { name: 'Group' });
    fireEvent.keyDown(groupHeader, { key: 'Enter' });
    expect(onPageChange).toHaveBeenCalledWith(0);

    const scoreHeader = screen.getByRole('columnheader', { name: 'Score' });
    fireEvent.keyDown(scoreHeader, { key: ' ', shiftKey: true });
    expect(groupHeader.getAttribute('aria-sort')).toBe('ascending');
    expect(scoreHeader.getAttribute('aria-sort')).toBe('descending');
  });
});

describe('Common components: StageErrorFallback, SortableList & LazySqlCodeEditor', () => {
  beforeEach(resetAllStores);

  it('StageErrorFallback renders RFC 9457 details, guards [object Object], scrubs PII on copy, and recovers stages', async () => {
    const user = userEvent.setup();
    const copySpy = vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValue(true);
    const resetSpy = vi.fn();
    useUIStore.getState().setSelectedProject('proj_err', {
      id: 'proj_err', name: 'Err', path: 'C:/err', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: false, hasClusters: false, labelCount: 0,
    });
    useUIStore.getState().setActiveStage('matching', 'training');

    const rfcErr = {
      problem: {
        title: 'Query Rejected',
        status: 403,
        detail: 'Cannot access C:\\Users\\alice: Bearer secret123',
        remediation: 'Use a read-only SELECT query.',
        request_id: 'req_77',
        job_id: 'job_88',
        code: 'SQL_403',
      },
    };
    const { container, rerender } = renderWithProviders(<StageErrorFallback error={rfcErr} resetErrorBoundary={resetSpy} />);
    expect(screen.getByText('Query Rejected')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Use a read-only SELECT query.')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole('button', { name: 'Copy Diagnostic JSON' }));
    await waitFor(() => expect(copySpy).toHaveBeenCalledTimes(1));
    const copied = copySpy.mock.calls[0]?.[0] ?? '';
    const parsedCopy = JSON.parse(copied) as Record<string, unknown>;
    expect(parsedCopy.detail).toBe('Cannot access C:\\Users\\<REDACTED_USER>: Bearer [REDACTED_TOKEN]');
    expect(copied).not.toContain('alice');
    expect(copied).not.toContain('secret123');
    expect(parsedCopy.request_id).toBe('req_77');

    rerender(<StageErrorFallback error={{ detail: '[object Object]' }} resetErrorBoundary={resetSpy} />);
    expect(screen.getByText('An unexpected error occurred.')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('button', { name: 'Return to Projects' }));
    expect(useUIStore.getState().activeStage).toBe('projects');
    expect(resetSpy).toHaveBeenCalledTimes(1);

    copySpy.mockRestore();
  });

  it('SortableList enforces pinned boundaries and reorders items via Move Up/Down buttons', async () => {
    const user = userEvent.setup();
    const items = [
      { id: 'pin-top', label: 'Pinned Header', pinned: true },
      { id: 'a', label: 'Alpha', pinned: false },
      { id: 'b', label: 'Beta', pinned: false },
      { id: 'pin-bot', label: 'Pinned Footer', pinned: true },
    ];
    const onReorder = vi.fn();

    const { container } = renderWithProviders(
      <SortableList
        items={items}
        getId={(x) => x.id}
        getLabel={(x) => x.label}
        isPinned={(x) => x.pinned}
        onReorder={onReorder}
        renderItem={(item, controls) => (
          <div>
            <span>{item.label}</span>
            {controls.moveButtons}
          </div>
        )}
      />,
    );

    expect((screen.getByRole('button', { name: 'Move Pinned Header up' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Move Pinned Header down' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Move Alpha up' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Move Beta down' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Move Pinned Footer up' }) as HTMLButtonElement).disabled).toBe(true);

    await user.click(screen.getByRole('button', { name: 'Move Alpha down' }));
    expect(onReorder).toHaveBeenCalledWith(
      [items[0], items[2], items[1], items[3]],
      'Moved Alpha to position 3 of 4',
    );
    expect(screen.getByText('Moved Alpha to position 3 of 4').getAttribute('role')).toBe('status');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('LazySqlCodeEditor degrades to textarea fallback via local ErrorBoundary when CodeMirror fails', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const onChange = vi.fn();
    const onSubmit = vi.fn();

    renderWithProviders(
      <LazySqlCodeEditor value="l.id = r.id" onChange={onChange} onSubmit={onSubmit} ariaLabel="Blocking SQL" />,
    );

    await waitFor(() => {
      expect(errSpy).toHaveBeenCalled();
    });
    const textarea = await screen.findByRole('textbox', { name: 'Blocking SQL' });
    expect(textarea.tagName).toBe('TEXTAREA');
    expect(textarea.className).not.toContain('focus:outline-none');
    expect(textarea.className).toContain('focus-visible:ring-2');
    expect(textarea.className).toContain('focus-visible:ring-ring');
    fireEvent.change(textarea, { target: { value: 'l.name = r.name' } });
    fireEvent.keyDown(textarea, { key: 'Enter', ctrlKey: true });
    expect(onChange).toHaveBeenCalledWith('l.name = r.name');
    expect(onSubmit).toHaveBeenCalledTimes(1);
    errSpy.mockRestore();
  });
});
