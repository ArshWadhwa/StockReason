import { ForwardPanel, ProofCharts } from './RiskFirst'
import type { RiskProof } from './risk_first_data'
import { RiskEvidence } from './RiskModules'
import { useState } from 'react'
import { Bars } from './charts'
import { useData } from './client'
import { cohortName, count, day, fixed, pct, signed } from './format'
import {
  Empty,
  ErrorState,
  Explain,
  InfoTip,
  Kpi,
  Loading,
  NumberValue,
  PageTitle,
  Panel,
  Pill,
  SessionNote,
} from './ui'
import { useDashboard } from './context'
import type { Basket, Evidence as EvidenceData, Win } from './types'

const basketMetrics = [
  { name: 'Top decile beat bottom decile', key: 'long_short_positive' },
  { name: 'Top decile beat NIFTY 50', key: 'beat_nifty_50' },
] as const
const wins = (d: Win) => (d.periods ? count(d.wins) + ' of ' + count(d.periods) : '—')
function BasketPair({ model, random }: { model: Win; random: Win }) {
  return (
    <div className="sr-pair">
      {[
        { name: 'Ranked deciles', v: model },
        { name: 'Random 10% baseline', v: random },
      ].map(({ name, v }, i) => (
        <div key={name}>
          <span>{name}</span>
          <span className={'sr-pair-track ' + (i ? 'random' : '')} aria-hidden="true">
            {v.win_rate !== null && <i style={{ width: 100 * v.win_rate + '%' }} />}
          </span>
          <strong title={v.periods ? pct(v.win_rate) : 'No comparable periods'}>{wins(v)}</strong>
        </div>
      ))}
    </div>
  )
}
function BasketColumn({ cohort, data }: { cohort: 'full' | 'liquid'; data: Basket }) {
  return (
    <div className="sr-basket-column">
      <h3>{cohortName(cohort)}</h3>
      <SessionNote asOf={data.end} start={data.start} label="Saved rebalance grid" />
      {basketMetrics.map(({ name, key }) => (
        <div className="sr-basket-metric" key={key}>
          <h4>{name}</h4>
          <BasketPair model={data.strategy[key]} random={data.random_equal_weight[key]} />
        </div>
      ))}
    </div>
  )
}
export default function Evidence({ mode = 'proof' }: { mode?: 'proof' | 'baskets' | 'returns' }) {
  const { cohort } = useDashboard()
  const { value, error, retry } = useData<EvidenceData>('/evidence')
  const proof = useData<RiskProof>('/risk-evidence')
  const limits = useData<import('./types').Limits>('/limits')
  const isProof = mode === 'proof'
  const returns = mode === 'returns'
  const [bins, setBins] = useState<'5' | '10'>('5')
  const data = value?.data
  const overall = data?.baseline[cohort].overall
  const bucket = data?.bins[cohort][bins]
  const periods = data?.baskets.observed
  return (
    <>
      {!returns&&<PageTitle
        title={isProof ? 'Proof & Benchmarks' : 'Alpha & Baskets'}
        sub={
          isProof
            ? 'Matched risk benchmarks, forward outcomes and walk-forward return evidence.'
            : 'Diversified cross-sectional rankings with stock-level risk context.'
        }
      >
        {data && <SessionNote start={data.start} asOf={data.end} label={cohortName(cohort)} />}
      </PageTitle>}
      {!returns&&(isProof ? (
        <>
          {proof.error ? (
            <ErrorState message={proof.error} retry={proof.retry} />
          ) : proof.value ? (
            <ProofCharts data={proof.value.data} />
          ) : (
            <Loading />
          )}
          <RiskEvidence mode="evidence" />
          <ForwardPanel expanded />
          <RiskEvidence mode="portfolio" />
          <h2>Return ranking walk-forward evidence</h2>
        </>
      ) : (
        <Panel title="How to read the basket evidence">
          <p>
            Single-stock direction matched {pct(limits.value?.data.unsuccessful.direction_score)} of outcomes
            in the archived evaluation. The cross-sectional ranker compares diversified baskets over 21
            sessions. Use the risk columns to inspect liquidity, variability and the forward-validation
            downside floor before exploring a basket.
          </p>
          <p className="sr-helper">
            Historical basket results below use the original saved baskets. The current eligibility screen has
            its own filters.
          </p>
        </Panel>
      ))}
      {error ? (
        <ErrorState message={error} retry={retry} />
      ) : !data || !bucket || !periods ? (
        <Loading />
      ) : (
        <>
          {data.maturity && (
            <div className="sr-evidence-maturity">
              Outcomes observed through {day(data.maturity.last_realized_session)} ·{' '}
              {count(data.maturity.dates_matured)} newly matured scoring dates ·{' '}
              {count(data.maturity.rows_matured)} new observed outcomes
            </div>
          )}
          <div className="sr-kpi-grid rf-kpis">
            <Kpi label="Mean daily Rank IC" value={fixed(overall?.ic,3)} sub={cohortName(cohort)}/>
            <Kpi label="Non-overlapping Rank IC" value={fixed(overall?.nonoverlap,3)} sub="One formation every 21 sessions"/>
            <Kpi label="Mean top–bottom spread" value={signed(overall?.spread,' pp')} sub="Average nominal decile difference"/>
            <Kpi label="Recorded returns" value="Before costs" sub="Trading costs, taxes and market impact are excluded"/>
          </div>
          {(isProof||returns) && (
            <Panel
              title="Rank IC by year"
              sub="How well the model’s ordering matched the actual ordering of 21-session returns. Above zero means the ranking carried information."
              tools={<InfoTip field="ic" label="Annual mean daily Rank IC" asOf={data.end} />}
            >
              <div className="sr-note-line">
                <SessionNote start={data.start} asOf={data.end} label={cohortName(cohort)} />
              </div>
              <Bars
                label="Annual daily Rank IC for selected universe"
                names={[cohortName(cohort)]}
                mean={overall?.ic}
                rows={Object.keys(data.baseline.full)
                  .filter((y) => y !== 'overall')
                  .sort()
                  .map((y) => ({ label: y, values: [data.baseline[cohort][y].ic] }))}
              />
            </Panel>
          )}
          <div className="sr-grid-two rf-grid">
            <Panel
              title="Realized return by relative rank"
              sub="Nominal close-to-close returns before costs. Each session contributes equally."
              tools={
                <div className="sr-inline">
                  <div className="sr-segment" role="group" aria-label="Rank bucket size">
                    <button aria-pressed={bins === '5'} onClick={() => setBins('5')}>
                      Quintiles
                    </button>
                    <button aria-pressed={bins === '10'} onClick={() => setBins('10')}>
                      Deciles
                    </button>
                  </div>
                  <InfoTip field="buckets" label="Return aggregation by rank bucket" asOf={bucket.end} />
                </div>
              }
            >
              <div className="sr-bucket-note">
                <SessionNote start={bucket.start} asOf={bucket.end} label={cohortName(cohort)} />
                <div>
                  Top minus bottom{' '}
                  <strong>
                    <NumberValue value={bucket.spread} format={(n) => signed(n, ' pp')} />
                  </strong>
                </div>
              </div>
              <Bars
                label={'Mean realized nominal return by ' + (bins === '5' ? 'quintile' : 'decile')}
                names={['Average realized return']}
                mode="percent"
                rows={bucket.bins.map((r) => ({
                  label: (bins === '5' ? 'Q' : 'D') + r.bin,
                  values: [r.mean],
                }))}
              />
              <p className="sr-helper">
                {bins === '5'
                  ? 'Q1 is the lowest group and Q5 the highest.'
                  : 'D1 is the lowest group and D10 the highest.'}
              </p>
            </Panel>
            <Panel
              title="Basket win rates"
              sub="Count outcomes across the same non-overlapping 21-session schedule."
              tools={
                <InfoTip
                  field="observed"
                  label="Basket formation and observed outcomes"
                  asOf={periods.cohorts[cohort].end}
                />
              }
            >
              <div className="sr-basket-grid">
                <BasketColumn cohort={cohort} data={periods.cohorts[cohort]}/>
              </div>
              <Explain label="Outcome policy and complete-leg sensitivity">
                <p>
                  Names enter top and bottom deciles before outcomes are read. The headline comparison
                  averages observed members after formation. The disjoint random draw uses the same cohort and
                  seed {periods.random.seed}. The return windows use saved nominal outcomes, with no
                  transaction costs or verified fills.
                </p>
                <div className="sr-scroll-table">
                  <table>
                    <thead>
                      <tr>
                        <th>Cohort</th>
                        <th>Observed · above median</th>
                        <th>Complete legs · top versus bottom</th>
                        <th>Complete legs · above NIFTY 50</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(['full', 'liquid'] as const).map((c) => {
                        const o = periods.cohorts[c],
                          d = data.baskets.complete.cohorts[c]
                        return (
                          <tr key={c}>
                            <td>{cohortName(c)}</td>
                            <td>
                              {wins(o.strategy.beat_universe_median)} / random{' '}
                              {wins(o.random_equal_weight.beat_universe_median)}
                            </td>
                            <td>
                              {wins(d.strategy.long_short_positive)} / random{' '}
                              {wins(d.random_equal_weight.long_short_positive)}
                            </td>
                            <td>
                              {wins(d.strategy.beat_nifty_50)} / random{' '}
                              {wins(d.random_equal_weight.beat_nifty_50)}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
                <div className="sr-info-prose">
                  The complete-leg full-universe count is too small for a useful hit-rate comparison.{' '}
                  <InfoTip field="complete" label="Complete-leg policy" />
                </div>
              </Explain>
            </Panel>
          </div>
          {(isProof||returns) && (
            <Panel
              title="Model comparison"
              sub="Saved walk-forward runs and a separately dated legacy replay."
              tools={<InfoTip field="ic" label="Model comparison measures" asOf={data.end} />}
            >
              {!data.comparison.length ? (
                <Empty title="No saved model comparisons" />
              ) : (
                <div className="sr-scroll-table">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Evaluation window</th>
                        <th>Daily Rank IC</th>
                        <th>21-session IC</th>
                        <th>Decile spread</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.comparison
                        .filter((row) => row.cohort === cohort)
                        .map((row) => (
                          <tr className={row.selected ? 'sr-selected-model' : ''} key={row.model}>
                            <td>
                              {row.model} {row.selected && <Pill>Selected</Pill>}
                              <InfoTip
                                label={row.model + ' source'}
                                source={row.source}
                                asOf={row.end}
                                definition={'Saved summary for ' + cohortName(row.cohort) + '.'}
                              />
                            </td>
                            <td>
                              <SessionNote asOf={row.end} start={row.start} label={cohortName(row.cohort)} />
                            </td>
                            <td>
                              <NumberValue
                                value={row.ic}
                                format={(v) => fixed(v, 3)}
                                reason="No cross-sectional variation or no saved measure."
                              />
                            </td>
                            <td>
                              <NumberValue value={row.nonoverlap_ic} format={(v) => fixed(v, 3)} />
                            </td>
                            <td>
                              <NumberValue value={row.spread} format={(v) => signed(v, ' pp')} />
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Panel>
          )}
        </>
      )}
    </>
  )
}
