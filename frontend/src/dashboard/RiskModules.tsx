import type { ReactNode } from 'react'
import './risk_modules.css'
import { Bars } from './charts'
import { useData } from './client'
import { count, fixed, pct, signed } from './format'
import { ErrorState, Explain, Loading, Panel, Pill, SessionNote } from './ui'

type Dated<T> = { data: T; source: string; first: string; last: string }
type Probability = {
  brier_skill: number
  skill_interval: [number, number]
  roc_auc: number
  accuracy: number
  persistence_accuracy: number
  breakout_precision?: number
  breakout_recall?: number
  delivery_cutoff?: number
}
type Evidence = import('./risk_first_data').RiskProof & {
  badges: Record<string, string>
  delivery: Dated<Probability>
  liquidity: Dated<Probability>
  volatility: Dated<{
    model_accuracy: number
    tau: number
    trailing_accuracy: number
    model_hard_accuracy: number
    trailing_hard_accuracy: number
    matched_return_accuracy: number
  }>
  floor: Dated<{
    coverage: number
    quartile_coverage: number[]
    pinball: number
    mean_width: number
    rows: number
  }>
  portfolio: Dated<
    { group: string; windows: number; single_mae: number; sample_mae: number; model_mae: number }[]
  >
  deferred: { module: string; reason: string; source: string; reference: string }[]
  probability_source: string
}

function Reference<T>({ value, extra }: { value: Dated<T>; extra?: string }) {
  return (
    <div className="sr-risk-source">
      <SessionNote asOf={value.last} start={value.first} label="Historical test" />
      <code>{value.source}</code>
      {extra && <code>{extra}</code>}
    </div>
  )
}
function ProbabilityEvidence({
  title,
  value,
  extra,
  subtitle,
  children,
}: {
  title: string
  value: Dated<Probability>
  extra: string
  subtitle: string
  children?: ReactNode
}) {
  const v = value.data
  return (
    <tr>
      <th scope="row">
        {title} <Pill>{subtitle}</Pill>
        <Reference value={value} extra={extra} />
      </th>
      <td>
        {signed(v.brier_skill)} Brier skill versus calibrated persistence
        <small>
          95% interval {signed(v.skill_interval[0])} to {signed(v.skill_interval[1])} · ROC-AUC{' '}
          {fixed(v.roc_auc, 4)}
        </small>
      </td>
      <td>
        {pct(v.accuracy)} accuracy versus {pct(v.persistence_accuracy)} persistence
        {v.breakout_precision !== undefined && (
          <small>
            Breakout watch precision {pct(v.breakout_precision)} · recall {pct(v.breakout_recall)} · F1{' '}
            {v.breakout_recall != null && v.breakout_precision + v.breakout_recall > 0
              ? pct(
                  (2 * v.breakout_precision * v.breakout_recall) / (v.breakout_precision + v.breakout_recall),
                )
              : undefined}
          </small>
        )}
        {children}
      </td>
    </tr>
  )
}
export function RiskEvidence({ mode }: { mode: 'evidence' | 'methodology' | 'portfolio' }) {
  const { value, error, retry } = useData<Evidence>('/risk-evidence')
  const d = value?.data
  if (error)
    return (
      <Panel title="Risk evidence">
        <ErrorState message={error} retry={retry} />
      </Panel>
    )
  if (!d) return <Loading />
  if (mode === 'methodology')
    return (
      <Panel title="Rejected / Deferred Research">
        <Explain label="Deferred and rejected modules">
          <div className="sr-scroll-table">
            <table>
              <thead>
                <tr>
                  <th>Research module</th>
                  <th>Decision evidence</th>
                </tr>
              </thead>
              <tbody>
                {d.deferred.map((row) => (
                  <tr key={row.module}>
                    <th scope="row">{row.module}</th>
                    <td>
                      {row.reason}
                      <small>
                        <code>{row.source}</code> · {row.reference}
                      </small>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Explain>
      </Panel>
    )
  if (mode === 'portfolio') {
    const g = d.portfolio.data
    const range = (values: number[]) => pct(Math.min(...values)) + '–' + pct(Math.max(...values))
    return (
      <Panel title="Portfolio diversification" sub="Descriptive diversification effect">
        <Reference value={d.portfolio} />
        <p>
          Daily volatility forecast MAE was {range(g.map((r) => r.single_mae))} at single-stock scale and{' '}
          {range(g.map((r) => r.sample_mae))} for 10–25 stock portfolios using sample covariance. Each
          portfolio group contains {count(Math.min(...g.map((r) => r.windows)))}–
          {count(Math.max(...g.map((r) => r.windows)))} complete windows. This illustrates lower errors at
          portfolio scale. The results provide no evidence of model superiority over sample covariance.
        </p>
        <Bars
          label="Descriptive daily volatility MAE by portfolio formation and size"
          mode="percent"
          names={['Mean single-stock error', 'Portfolio sample covariance']}
          rows={g.map((row) => ({
            label: row.group.replace('random_equal_weight_', 'Random ').replace('top_ranked_', 'Top-ranked '),
            values: [row.single_mae, row.sample_mae],
          }))}
        />
      </Panel>
    )
  }
  const vol = d.volatility.data
  const floor = d.floor.data
  return (
    <Panel
      title="Verified risk model scorecard"
      sub="Retrospective comparisons on the saved evaluation samples."
    >
      <div className="sr-scroll-table">
        <table className="sr-risk-evidence">
          <thead>
            <tr>
              <th>Module and source</th>
              <th>Lead result</th>
              <th>Comparison</th>
            </tr>
          </thead>
          <tbody>
            <ProbabilityEvidence
              title="Settlement delivery share"
              value={d.delivery}
              extra={d.probability_source}
              subtitle={d.badges.delivery_churn}
            />
            <ProbabilityEvidence
              title="Liquidity impact probability"
              value={d.liquidity}
              extra={d.probability_source}
              subtitle={d.badges.liquidity_regime}
            >
              <small>
                Forward challenger · {signed(d.research.liquidity_challenger.brier_skill)} Brier skill ·{' '}
                {fixed(d.research.liquidity_challenger.roc_auc, 4)} ROC-AUC
              </small>
            </ProbabilityEvidence>
            <tr>
              <th scope="row">
                Pairwise volatility ranking <Pill>{d.badges.pairwise_risk_ranking}</Pill>
                <Reference value={d.volatility} />
              </th>
              <td>
                {pct(vol.model_accuracy)} pair ordering · τ {fixed(vol.tau, 4)}
                <small>
                  Hard pairs {pct(vol.model_hard_accuracy)} versus {pct(vol.trailing_hard_accuracy)} (
                  {signed(vol.model_hard_accuracy - vol.trailing_hard_accuracy, ' pp')})
                </small>
              </td>
              <td>
                {pct(vol.trailing_accuracy)} trailing 60-session volatility ·{' '}
                {pct(vol.matched_return_accuracy)} matched return model
                <small>
                  Research: range + Huber {pct(d.research.volatility_huber.metrics.pairwise_accuracy)}.
                  Yang–Zhang {pct(d.research.volatility_yz.metrics.pairwise_accuracy)} uses a separate
                  outcome.
                </small>
              </td>
            </tr>
            <tr>
              <th scope="row">
                Raw 10% downside return floor <Pill>{d.badges.raw_downside_floor}</Pill>
                <Reference value={d.floor} />
              </th>
              <td>
                <strong>Retrospective historical diagnostic</strong>
                <small>
                  {pct(floor.coverage)} coverage across {count(floor.rows)} rows · pinball loss{' '}
                  {fixed(floor.pinball, 6)}
                </small>
              </td>
              <td>
                Volatility quartiles {pct(Math.min(...floor.quartile_coverage))}–
                {pct(Math.max(...floor.quartile_coverage))} coverage
                <small>
                  Mean floor width {pct(floor.mean_width)} · baseline pinball {fixed(floor.har_pinball, 5)}{' '}
                  HAR and {fixed(floor.vol60_pinball, 5)} Vol60
                </small>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </Panel>
  )
}
