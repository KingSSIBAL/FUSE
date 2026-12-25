import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { BeforeAfterDiffPreview } from './BeforeAfterDiffPreview';

describe('BeforeAfterDiffPreview rendering, source sampling, and error states', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('fetches live source sample, renders NULL/empty/MOD/EQ rows, supports source switching and Refresh Sample', async () => {
    const onSelectSource = vi.fn();
    let previewCalls = 0;

    server.use(
      http.get('*/api/v1/sources/:name/preview', () => {
        previewCalls += 1;
        return HttpResponse.json({
          rows: [{ full_name: '  ALICE  ' }, { full_name: '' }, { full_name: null }, { full_name: 42 }],
        });
      }),
      http.post('*/api/v1/normalize/macros/preview', () =>
        HttpResponse.json({
          rows: [
            { input_value: '  ALICE  ', output_value: 'alice' },
            { input_value: '', output_value: '' },
            { input_value: null, output_value: null },
          ],
        }),
      ),
    );

    renderWithProviders(
      <BeforeAfterDiffPreview
        column="full_name"
        outputColumn="full_name_norm"
        steps={[{ type: 'trim' }, { type: 'lowercase' }]}
        availableSources={['src_a', 'src_b']}
        selectedSource="src_a"
        onSelectSource={onSelectSource}
      />,
    );

    expect(await screen.findByText('alice')).toBeInstanceOf(HTMLElement);
    expect(screen.getAllByText('NULL').length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText('"" (empty)').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('MOD')).toBeInstanceOf(HTMLElement);
    expect(screen.getAllByText('EQ').length).toBe(2);
    expect(previewCalls).toBe(1);

    // Switch preview sample source
    fireEvent.change(screen.getByLabelText('Preview sample source'), { target: { value: 'src_b' } });
    expect(onSelectSource).toHaveBeenCalledWith('src_b');

    // Click Refresh Sample forces bypass of source sample cache
    fireEvent.click(screen.getByRole('button', { name: 'Refresh Sample' }));
    await waitFor(() => expect(previewCalls).toBe(2));
  });

  it('falls back to DEFAULT_SAMPLES + input_values/output_values format and displays error alert on 400', async () => {
    let fail = false;
    server.use(
      http.get('*/api/v1/sources/:name/preview', () => HttpResponse.json({ rows: [] })),
      http.post('*/api/v1/normalize/macros/preview', () => {
        if (fail) return HttpResponse.json({ detail: 'Invalid regex' }, { status: 400 });
        return HttpResponse.json({
          rows: [],
          input_values: ['  JOHN DOE  '],
          output_values: ['john doe'],
        });
      }),
    );

    renderWithProviders(<BeforeAfterDiffPreview column="name" selectedSource="empty_src" />);
    expect(await screen.findByText('sample')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('john doe')).toBeInstanceOf(HTMLElement);

    fail = true;
    fireEvent.click(screen.getByRole('button', { name: 'Refresh Sample' }));
    const errEl = await screen.findByTestId('macro-preview-error');
    expect(errEl.textContent).toContain('Preview invalid:');
  });

  it('immediately re-fetches macro preview when refreshVersion increments', async () => {
    let previewPostCount = 0;
    server.use(
      http.get('*/api/v1/sources/:name/preview', () =>
        HttpResponse.json({ rows: [{ company_name: 'acme corp' }] }),
      ),
      http.post('*/api/v1/normalize/macros/preview', () => {
        previewPostCount += 1;
        return HttpResponse.json({
          rows: [
            {
              input_value: 'acme corp',
              output_value: previewPostCount === 1 ? 'acme corp' : 'acme Corporation',
            },
          ],
        });
      }),
    );

    const { rerender } = renderWithProviders(
      <BeforeAfterDiffPreview
        column="company_name"
        steps={[{ type: 'synonym_lookup', params: { category: 'company_suffixes' } }]}
        selectedSource="src_a"
        refreshVersion={0}
      />,
    );

    expect(await screen.findByText('EQ')).toBeInstanceOf(HTMLElement);
    expect(previewPostCount).toBe(1);

    rerender(
      <BeforeAfterDiffPreview
        column="company_name"
        steps={[{ type: 'synonym_lookup', params: { category: 'company_suffixes' } }]}
        selectedSource="src_a"
        refreshVersion={1}
      />,
    );

    expect(await screen.findByText('acme Corporation')).toBeInstanceOf(HTMLElement);
    expect(previewPostCount).toBe(2);
  });
});
