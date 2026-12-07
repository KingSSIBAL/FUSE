import { describe, expect, it, vi } from 'vitest';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithMantine } from '@/test/utils';
import { ModelParamDiffCard, type ComparisonDiff } from './ModelParamDiffCard';

const SAMPLE_COMPARISONS: ComparisonDiff[] = [
  {
    column: 'first_name',
    levels: [
      {
        label: 'Exact match',
        m_left: 0.85,
        m_right: 0.9,
        m_delta: 0.05,
        u_left: 0.0005,
        u_right: 0.0008,
        u_delta: 0.0003,
        weight_delta: 0.42,
        changed: true,
      },
      {
        label: 'Fuzzy match',
        m_left: 5e-5,
        m_right: 0,
        m_delta: -5e-5,
        u_left: -0,
        u_right: 5e-14,
        u_delta: 0,
        weight_delta: -0.15,
        changed: true,
      },
      {
        label: 'Tiny increase',
        m_left: 0.0002,
        m_right: 0.00025,
        m_delta: 5e-5,
        u_left: 0.0009,
        u_right: 0.0004,
        u_delta: -0.0005,
        weight_delta: 0.1,
        changed: false,
      },
      {
        label: 'Missing params',
        m_left: null,
        m_right: Number.NaN,
        m_delta: null,
        u_left: null,
        u_right: null,
        u_delta: null,
        weight_delta: null,
        changed: false,
      },
    ],
  },
];

describe('ModelParamDiffCard: empty, error, and filter states', () => {
  it('renders empty model list guidance, error alert, and empty table messages for both filter modes', () => {
    const onLeft = vi.fn();
    const onRight = vi.fn();
    const onChanged = vi.fn();

    const { rerender } = renderWithMantine(
      <ModelParamDiffCard
        modelList={[]}
        leftVer=""
        rightVer=""
        changedOnly={false}
        cmpError={new Error('compare failed')}
        metricDeltas={[]}
        priorDiff={undefined}
        comparisons={[]}
        onSelectLeft={onLeft}
        onSelectRight={onRight}
        onChangedOnly={onChanged}
      />,
    );

    expect(screen.getByRole('alert').textContent).toMatch(/compare failed/i);
    expect(screen.getByText(/Train at least one model version/i)).toBeInstanceOf(HTMLElement);
    expect(screen.queryByLabelText('Left model version')).toBeNull();

    rerender(
      <ModelParamDiffCard
        modelList={['v1', 'v2']}
        leftVer="v1"
        rightVer="v2"
        changedOnly={false}
        cmpError={null}
        metricDeltas={[]}
        priorDiff={undefined}
        comparisons={[]}
        onSelectLeft={onLeft}
        onSelectRight={onRight}
        onChangedOnly={onChanged}
      />,
    );
    expect(screen.getByText(/No comparison parameter metadata available/i)).toBeInstanceOf(HTMLElement);

    rerender(
      <ModelParamDiffCard
        modelList={['v1', 'v2']}
        leftVer="v1"
        rightVer="v2"
        changedOnly={true}
        cmpError={null}
        metricDeltas={[]}
        priorDiff={undefined}
        comparisons={[{ column: 'city', levels: [{ ...SAMPLE_COMPARISONS[0]!.levels[3]!, changed: false }] }]}
        onSelectLeft={onLeft}
        onSelectRight={onRight}
        onChangedOnly={onChanged}
      />,
    );
    expect(screen.getByText(/No m\/u probability changes detected/i)).toBeInstanceOf(HTMLElement);
  });
});

describe('ModelParamDiffCard: formatting branches and interactive controls', () => {
  it('formats standard, micro, scientific, zero, and null probabilities/priors and invokes callbacks', async () => {
    const user = userEvent.setup();
    const onLeft = vi.fn();
    const onRight = vi.fn();
    const onChanged = vi.fn();

    const { rerender } = renderWithMantine(
      <ModelParamDiffCard
        modelList={['v1', 'v2', 'v3']}
        leftVer="v1"
        rightVer="v2"
        changedOnly={false}
        cmpError={null}
        metricDeltas={[
          ['f1', 0.04],
          ['precision', -0.02],
          ['recall', 0.0001],
        ]}
        priorDiff={{ left: 2e-5, right: 0.0012, delta: 5e-5 }}
        comparisons={SAMPLE_COMPARISONS}
        onSelectLeft={onLeft}
        onSelectRight={onRight}
        onChangedOnly={onChanged}
      />,
    );

    expect(screen.getByRole('table', { name: 'Model parameter differences' })).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/Prior λ: 2\.00e-5 → 0\.001200 \(\+5\.00e-5\)/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/5\.00e-5 → 0\.000/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/-5\.00e-5/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('+5.00e-5')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/0\.000500 → 0\.000800/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/-0\.000500/)).toBeInstanceOf(HTMLElement);
    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(2);

    await user.selectOptions(screen.getByLabelText('Left model version'), 'v2');
    await user.selectOptions(screen.getByLabelText('Right model version'), 'v3');
    await user.click(screen.getByLabelText('Changed only'));
    expect(onLeft).toHaveBeenCalledWith('v2');
    expect(onRight).toHaveBeenCalledWith('v3');
    expect(onChanged).toHaveBeenCalledWith(true);

    rerender(
      <ModelParamDiffCard
        modelList={['v1', 'v2']}
        leftVer="v1"
        rightVer="v2"
        changedOnly={true}
        cmpError={null}
        metricDeltas={[['f1', 0.01]]}
        priorDiff={{ left: null, right: -0, delta: -2e-5 }}
        comparisons={SAMPLE_COMPARISONS}
        onSelectLeft={onLeft}
        onSelectRight={onRight}
        onChangedOnly={onChanged}
      />,
    );
    expect(screen.getByText(/Prior λ: — → 0\.000000 \(-2\.00e-5\)/)).toBeInstanceOf(HTMLElement);

    rerender(
      <ModelParamDiffCard
        modelList={['v1', 'v2']}
        leftVer="v1"
        rightVer="v2"
        changedOnly={true}
        cmpError={null}
        metricDeltas={[['f1', 0.01]]}
        priorDiff={{ left: 0.02, right: 0.01, delta: -0.01 }}
        comparisons={SAMPLE_COMPARISONS}
        onSelectLeft={onLeft}
        onSelectRight={onRight}
        onChangedOnly={onChanged}
      />,
    );
    expect(screen.getByText(/Prior λ: 0\.020000 → 0\.010000 \(-0\.010000\)/)).toBeInstanceOf(HTMLElement);

    rerender(
      <ModelParamDiffCard
        modelList={['v1', 'v2']}
        leftVer="v1"
        rightVer="v2"
        changedOnly={true}
        cmpError={null}
        metricDeltas={[['f1', 0.01]]}
        priorDiff={{ left: 0.01, right: 0.03, delta: 0.02 }}
        comparisons={SAMPLE_COMPARISONS}
        onSelectLeft={onLeft}
        onSelectRight={onRight}
        onChangedOnly={onChanged}
      />,
    );
    expect(screen.getByText(/Prior λ: 0\.010000 → 0\.030000 \(\+0\.020000\)/)).toBeInstanceOf(HTMLElement);

    rerender(
      <ModelParamDiffCard
        modelList={['v1', 'v2']}
        leftVer="v1"
        rightVer="v2"
        changedOnly={true}
        cmpError={null}
        metricDeltas={[['f1', 0.01]]}
        priorDiff={{ left: 0.01, right: 0.01, delta: null }}
        comparisons={SAMPLE_COMPARISONS}
        onSelectLeft={onLeft}
        onSelectRight={onRight}
        onChangedOnly={onChanged}
      />,
    );
    expect(screen.getByText(/Prior λ: 0\.010000 → 0\.010000 \(—\)/)).toBeInstanceOf(HTMLElement);
  });
});
