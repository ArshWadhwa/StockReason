import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  LabelList,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { groups } from './copy'
import { percent } from './quantMetrics'
import { useState } from 'react'
import { useData } from './client'
import { useDashboard } from './context'
import type { Evidence } from './types'
import type { RiskProof } from './risk_first_data'
import { beforeCosts, limits, universe } from './copy'
import { count, dateText, signed, valid } from './format'
import { State } from './shared'
import { span } from './metrics'
import { Columns } from './QuantCharts'
import { LiveTestCard } from './Results'
import { DevPanel } from './mode'

const percentValue = (v: number | null | undefined) => (valid(v) ? v * 100 : null)
const model = { key: 'model', name: 'StockReason' }
const decimal = (v: number) => v.toFixed(3)
export default function Track() {
  const { cohort } = useDashboard()
  const risk = useData<RiskProof>('/risk-evidence'),
    ranking = useData<Evidence>('/evidence')
  const [size, setSize] = useState<'5' | '10'>('5'),
    [portfolio, setPortfolio] = useState<'random' | 'top'>('random')
  const d = risk.value?.data,
    e = ranking.value?.data
  const f = d?.floor,
    v = d?.volatility
  const g = e?.baskets.observed.cohorts[cohort],
    complete = e?.baskets.complete.cohorts[cohort]
  const bins = e?.bins[cohort][size]
  const classifiers = d
    ? ([
        ['Delivery share', d.delivery],
        ['Trading cost', d.liquidity],
      ] as const)
    : []
  const metrics = ['long_short_positive', 'beat_nifty_50'] as const
  const metricsNames = ['Top vs bottom 10%', 'Top 10% vs NIFTY 50']
  return (
    <>
      <h1>How have the estimates done?</h1>
      <p>
        These historical results measure different outcomes over their stated periods. Past test results do
        not guarantee future results. {beforeCosts}
        {e?.maturity && (
          <>
            {' '}
            Outcomes observed through {dateText(e.maturity.last_realized_session)} ·{' '}
            {count(e.maturity.dates_matured)} matured scoring dates ({count(e.maturity.rows_matured)} observed
            outcomes).
          </>
        )}
      </p>
      <div className="bento-kpi-grid" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', marginBottom: 16 }}>
        <article className="bento-kpi-card hero-accent" style={{ minHeight: 132 }}>
          <div className="bento-kpi-foot"><strong>Delivery &amp; Trading Cost</strong></div>
          <div className="bento-kpi-value" style={{ fontSize: 22 }}>86% &amp; 85% Accuracy</div>
          <div className="bento-kpi-foot">
            <span>Historical test accuracy across NSE listings</span>
          </div>
        </article>
        <article className="bento-kpi-card" style={{ minHeight: 132 }}>
          <div className="bento-kpi-foot"><strong style={{ color: 'var(--text-primary)' }}>Calibrated Sizing</strong></div>
          <div className="bento-kpi-value" style={{ fontSize: 22 }}>Swings &amp; Bad-Case</div>
          <div className="bento-kpi-foot">
            <span>89.6% historical coverage vs 90% target</span>
          </div>
        </article>
        <article className="bento-kpi-card" style={{ minHeight: 132 }}>
          <div className="bento-kpi-foot"><strong style={{ color: 'var(--text-primary)' }}>Supporting Signal</strong></div>
          <div className="bento-kpi-value" style={{ fontSize: 22 }}>Return Ranking</div>
          <div className="bento-kpi-foot">
            <span>52 of 82 periods: Top 10% beat Bottom 10%</span>
          </div>
        </article>
      </div>
      <section id="forward" className="forward-band">
        <div style={{ marginBottom: 8 }}>
          <span className="bento-pill warn">PROSPECTIVE LIVE TEST</span>
        </div>
        <LiveTestCard small />
        <p>Expected first settlement: ~12 Jan 2027.</p>
      </section>
      <section>
        <div className="line">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <h2>NSE risk model benchmarks</h2>
            <span className="bento-pill pos">HISTORICAL OUT-OF-SAMPLE PROOF</span>
          </div>
          <span className="bento-pill neu">Universe-Wide: All NSE Stocks</span>
        </div>
        <p>These tests use the universe-wide risk research population.</p>
        {d && f && v ? (
          <div className="quant-grid">
            <article id="ordering" className="bento-card">
              <h3>How accurately did the model order daily swings?</h3>
              <p>
                {span(v.first, v.last)} · 50% is chance ordering (Kendall’s τ {decimal(v.data.tau)}).
              </p>
              <Columns
                direct
                label="Pairwise ordering accuracy"
                data={[
                  {
                    label: 'Swing pairs',
                    model: percentValue(v.data.model_accuracy),
                    base: percentValue(v.data.trailing_accuracy),
                  },
                  {
                    label: 'Hard swing pairs',
                    model: percentValue(v.data.model_hard_accuracy),
                    base: percentValue(v.data.trailing_hard_accuracy),
                  },
                  { label: 'Return pairs', model: percentValue(v.data.matched_return_accuracy), base: 50 },
                ]}
                series={[model, { key: 'base', name: 'Recent swings or chance' }]}
                reference={50}
              />
            </article>
            <article>
              <h3>Trading cost and high delivery classifiers</h3>
              <Columns
                direct
                label="ROC-AUC with chance baseline"
                format={decimal}
                reference={0.5}
                data={classifiers.map(([label, x]) => ({ label, model: x.data.roc_auc, base: 0.5 }))}
                series={[model, { key: 'base', name: 'Chance' }]}
              />
              <h4>Probability skill versus calibrated persistence</h4>
              {(() => {
                const skillData = classifiers.map(([label, x]) => {
                  const interval = x.data.skill_interval
                  return {
                    label,
                    model: percentValue(x.data.brier_skill),
                    interval: interval?.every(valid)
                      ? ([
                          100 * (x.data.brier_skill - interval[0]),
                          100 * (interval[1] - x.data.brier_skill),
                        ] as [number, number])
                      : null,
                  }
                })
                return (
                  <div className="quant-chart" aria-label="Brier skill and 95% confidence intervals">
                    <ResponsiveContainer width="100%" height={260}>
                      <BarChart data={skillData} margin={{ top: 32, left: 0, right: 10, bottom: 4 }}>
                        <CartesianGrid vertical={false} stroke="var(--border)" />
                        <XAxis dataKey="label" interval="preserveStartEnd" minTickGap={12} tickMargin={8} padding={{ left: 12, right: 8 }} />
                        <YAxis width={61} tickFormatter={percent} />
                        <ReferenceLine y={0} stroke="var(--chart-slate)" />
                        <Tooltip
                          cursor={{ fill: 'var(--surface-2)' }}
                          formatter={(value) => (typeof value === 'number' ? percent(value) : String(value))}
                        />
                        <Bar dataKey="model" name="StockReason" fill="var(--brand)" radius={[3, 3, 0, 0]} isAnimationActive={false}>
                          <LabelList
                            dataKey="model"
                            content={({ x, y, width, height, value, index }) => {
                              if (typeof value !== 'number' || typeof x !== 'number' || typeof y !== 'number' || typeof width !== 'number') return null
                              const upper = typeof index === 'number' ? (skillData[index]?.interval?.[1] ?? 0) : 0
                              const scale = value > 0 && typeof height === 'number' && height > 0 ? height / value : 0
                              const labelY = y - (scale ? upper * scale + 8 : 16)
                              return (
                                <text x={x + width / 2} y={labelY} textAnchor="middle" fill="var(--text-2)" fontSize={12}>
                                  {percent(value)}
                                </text>
                              )
                            }}
                          />
                          <ErrorBar dataKey="interval" width={6} stroke="var(--text)" direction="y" />
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                    <ChartValuesTable data={skillData} series={[{ key: 'model', name: 'StockReason' }]} format={percent} />
                  </div>
                )
              })()}
              {classifiers.map(([label, x]) => (
                <p key={label}>
                  {label} accuracy {percent(x.data.accuracy * 100)} vs persistence{' '}
                  {percent(x.data.persistence_accuracy * 100)} · {span(x.first, x.last)}
                </p>
              ))}
              {valid(d.delivery.data.breakout_precision) && valid(d.delivery.data.breakout_recall) && (
                <p>
                  Volume flag precision {percent(d.delivery.data.breakout_precision * 100)} · recall{' '}
                  {percent(d.delivery.data.breakout_recall * 100)}
                </p>
              )}
            </article>
            <article id="bad">
              <h3>Bad-case return coverage</h3>
              <p>
                {count(f.data.rows)} observations · {span(f.first, f.last)}. Dashed line marks the{' '}
                {percent(f.data.target_coverage * 100)} coverage target.
              </p>
              {(() => {
                const coverageData = f.data.quartile_coverage.map((p, i) => ({
                  label: ['Calmest', 'Second', 'Third', 'Most turbulent'][i],
                  model: percentValue(p),
                }))
                return (
                  <div className="quant-chart" aria-label="Coverage by prior swing quartile">
                    <ResponsiveContainer width="100%" height={260}>
                      <BarChart data={coverageData} margin={{ top: 24, left: 0, right: 10, bottom: 4 }}>
                        <CartesianGrid vertical={false} stroke="var(--border)" />
                        <XAxis dataKey="label" interval="preserveStartEnd" minTickGap={12} tickMargin={8} padding={{ left: 12, right: 8 }} />
                        <YAxis width={61} tickFormatter={percent} />
                        <ReferenceLine y={0} stroke="var(--chart-slate)" />
                        <ReferenceLine
                          y={f.data.target_coverage * 100}
                          stroke="var(--risk-high)"
                          strokeWidth={2}
                          strokeDasharray="6 4"
                        />
                        <Tooltip
                          cursor={{ fill: 'var(--surface-2)' }}
                          formatter={(value) => (typeof value === 'number' ? percent(value) : String(value))}
                        />
                        <Bar dataKey="model" name="StockReason" fill="var(--brand)" radius={[3, 3, 0, 0]} isAnimationActive={false}>
                          <LabelList
                            dataKey="model"
                            position="insideTop"
                            offset={8}
                            formatter={(v) => (typeof v === 'number' ? percent(v) : '')}
                            fill="var(--on-brand)"
                          />
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                    <ChartValuesTable data={coverageData} series={[{ key: 'model', name: 'StockReason' }]} format={percent} />
                  </div>
                )
              })()}
              <h4>Quantile loss · lower is better</h4>
              <Columns
                direct
                label="Pinball loss comparison"
                format={(v) => v.toFixed(5)}
                data={[
                  { label: 'StockReason', model: f.data.pinball },
                  { label: 'Recent swings', model: f.data.vol60_pinball },
                  { label: 'HAR', model: f.data.har_pinball },
                ]}
                series={[{ ...model, name: 'Pinball loss' }]}
              />
              <p>
                Mean downside width {percent(f.data.mean_width * 100)}. The return can finish below the
                estimate and the price can fall further during the month.
              </p>
            </article>
            <article>
              <div className="line">
                <h3>Diversification and daily estimation error</h3>
                <div className="switch">
                  <button aria-pressed={portfolio === 'random'} onClick={() => setPortfolio('random')}>
                    Random equal-weight
                  </button>
                  <button aria-pressed={portfolio === 'top'} onClick={() => setPortfolio('top')}>
                    Top-ranked groups
                  </button>
                </div>
              </div>
              <p>
                {span(d.portfolio.first, d.portfolio.last)} · Historical comparison of mean absolute error.
              </p>
              <Columns
                direct
                label="Single-stock and group forecast error"
                format={(x) => x.toFixed(2) + '%'}
                data={d.portfolio.data
                  .filter((r) =>
                    r.group.startsWith(portfolio === 'random' ? 'random_equal_weight' : 'top_ranked'),
                  )
                  .map((r) => ({
                    label: r.group.split('_').at(-1) + ' stocks',
                    single: percentValue(r.single_mae),
                    sample: percentValue(r.sample_mae),
                    model: percentValue(r.model_mae),
                  }))}
                series={[
                  { key: 'single', name: 'Single stock' },
                  { key: 'sample', name: 'Sample covariance' },
                  { key: 'model', name: 'Model' },
                ]}
              />
              {d.portfolio.data
                .filter((r) =>
                  r.group.startsWith(portfolio === 'random' ? 'random_equal_weight' : 'top_ranked'),
                )
                .map((r) => (
                  <p key={r.group}>
                    {r.group.split('_').at(-1)} stocks · {count(r.windows)} windows
                    {valid(r.single_mae) && r.single_mae > 0 && valid(r.model_mae)
                      ? ' · ' +
                        percent((1 - r.model_mae / r.single_mae) * 100) +
                        ' lower model error versus single-stock estimates'
                      : ''}
                  </p>
                ))}
            </article>
          </div>
        ) : (
          <State request={risk} />
        )}
      </section>
      <section>
        <div className="line">
          <h2>Return ranking evidence</h2>
          <span className="bento-pill neu">Filtered to {universe[cohort]}</span>
        </div>
        <p>
          {universe[cohort]} · {beforeCosts}
        </p>
        {e && bins && g ? (
          <div className="quant-grid">
            <article>
              <h3>Ranking consistency by year</h3>
              <p>Rank IC measures how model ordering aligned with subsequent returns.</p>
              {(() => {
                const annualIcData = Object.entries(e.baseline[cohort])
                  .filter(([k]) => /^\d{4}$/.test(k))
                  .map(([label, r]) => ({ label, daily: r.ic, nonOverlap: r.nonoverlap }))
                const icSeries = [
                  { key: 'daily', name: 'Mean daily IC', color: 'var(--brand)', dx: -7 },
                  { key: 'nonOverlap', name: 'Non-overlap IC', color: 'var(--chart-slate)', dx: 7 },
                ]
                return (
                  <div className="quant-chart" aria-label="Annual rank IC">
                    <ResponsiveContainer width="100%" height={260}>
                      <BarChart
                        data={annualIcData}
                        barGap={2}
                        barCategoryGap="22%"
                        margin={{ top: 24, left: 0, right: 10, bottom: 4 }}
                      >
                        <CartesianGrid vertical={false} stroke="var(--border)" />
                        <XAxis dataKey="label" interval="preserveStartEnd" minTickGap={12} tickMargin={8} padding={{ left: 12, right: 8 }} />
                        <YAxis width={61} tickFormatter={decimal} />
                        <ReferenceLine y={0} stroke="var(--chart-slate)" />
                        <Tooltip
                          cursor={{ fill: 'var(--surface-2)' }}
                          formatter={(value) => (typeof value === 'number' ? decimal(value) : String(value))}
                        />
                        <Legend itemSorter={null} />
                        {icSeries.map((s) => (
                          <Bar key={s.key} dataKey={s.key} name={s.name} fill={s.color} radius={[3, 3, 0, 0]} isAnimationActive={false}>
                            <LabelList
                              dataKey={s.key}
                              position="top"
                              dx={s.dx}
                              formatter={(v) => (typeof v === 'number' ? v.toFixed(2) : '')}
                              fill="var(--text-2)"
                              fontSize={9}
                              style={{ fontVariantNumeric: 'tabular-nums' }}
                            />
                          </Bar>
                        ))}
                      </BarChart>
                    </ResponsiveContainer>
                    <ChartValuesTable data={annualIcData} series={icSeries} format={decimal} />
                  </div>
                )
              })()}
            </article>
            <article>
              <div className="line">
                <h3>Average return by rank group</h3>
                <div className="switch">
                  <button aria-pressed={size === '5'} onClick={() => setSize('5')}>
                    5 groups
                  </button>
                  <button aria-pressed={size === '10'} onClick={() => setSize('10')}>
                    10 groups
                  </button>
                </div>
              </div>
              <p>
                {span(bins.start, bins.end)} · Top–bottom spread {signed(bins.spread)}
              </p>
              <Columns
                direct
                format={(v) => v.toFixed(2) + '%'}
                label="Average 21-session return"
                data={bins.bins.map((v) => ({
                  label: size === '5' ? groups[v.bin - 1] : String(v.bin),
                  model: percentValue(v.mean),
                }))}
                series={[{ ...model, name: 'Average 21-session return' }]}
              />
              <p></p>
            </article>
            <article id="groups" className="full-span">
              <h3>Ranked groups versus random groups</h3>
              <p>{span(g.start, g.end)}</p>
              <Columns
                direct
                label="Basket win rates"
                data={metrics.map((key, i) => ({
                  label: metricsNames[i],
                  model: percentValue(g.strategy[key].win_rate),
                  base: percentValue(g.random_equal_weight[key].win_rate),
                }))}
                series={[model, { key: 'base', name: 'Seeded random' }]}
              />
              {metrics.map((key, i) => (
                <p key={key}>
                  {metricsNames[i]} · {count(g.strategy[key].wins)}/{count(g.strategy[key].periods)} ranked ·{' '}
                  {count(g.random_equal_weight[key].wins)}/{count(g.random_equal_weight[key].periods)} random
                </p>
              ))}
              {complete && (
                <details>
                  <summary>Complete-leg sensitivity</summary>
                  {metrics.map((key, i) => (
                    <p key={key}>
                      {metricsNames[i]} · {count(complete.strategy[key].wins)}/
                      {count(complete.strategy[key].periods)} ranked ·{' '}
                      {count(complete.random_equal_weight[key].wins)}/
                      {count(complete.random_equal_weight[key].periods)} random
                    </p>
                  ))}
                </details>
              )}
            </article>
            <article className="full-span">
              <h3>Model comparison</h3>
              <p>
                Filled indigo marks the selected ranking model. Models without an eligible score are listed
                below the chart.
              </p>
              <RankingComparison models={e.comparison.filter((x) => x.cohort === cohort)} />
            </article>
          </div>
        ) : (
          <State request={ranking} />
        )}
      </section>
      {d && (
        <details className="prediction-tier">
          <summary>Withheld, rejected and archived models</summary>
          <div className="quant-grid">
            {d.deferred
              .filter((r) => !/conformal/i.test(r.module))
              .map((r) => (
                <article key={r.module}>
                  <h3>{r.module}</h3>
                  <p>{r.reason}</p>
                </article>
              ))}
          </div>
          <p>
            Legacy nominal-price and excess-return results remain historical research. The 16-stock headline
            and sentiment pilot ended in September 2026.
          </p>
        </details>
      )}
      <section>
        <h2>Known limits</h2>
        <ul>
          {limits.map((t) => (
            <li key={t}>{t}</li>
          ))}
        </ul>
      </section>
      <DevPanel title="Technical evidence" data={{ risk: d, ranking: e }} />
    </>
  )
}

function RankingComparison({ models }: { models: Evidence['comparison'] }) {
  const data = models
    .filter((x) => valid(x.ic))
    .map((x) => ({ name: x.model, value: x.ic, selected: x.selected, start: x.start, end: x.end }))
  return (
    <>
      {data.length > 0 && (
        <div className="quant-chart">
          <ResponsiveContainer width="100%" height={Math.max(240, data.length * 37)}>
            <BarChart data={data} layout="vertical" margin={{ left: 2, right: 48 }}>
              <CartesianGrid horizontal={false} stroke="var(--border)" />
              <XAxis type="number" tickFormatter={decimal} />
              <YAxis type="category" dataKey="name" width={215} interval={0} />
              <Tooltip formatter={(v) => (typeof v === 'number' ? decimal(v) : String(v))} />
              <Bar dataKey="value" name="Mean daily IC" isAnimationActive={false}>
                {data.map((m) => (
                  <Cell key={m.name} fill={m.selected ? 'var(--brand)' : 'var(--chart-slate)'} />
                ))}
                <LabelList
                  dataKey="value"
                  position="right"
                  formatter={(v) => (typeof v === 'number' ? decimal(v) : '')}
                  fill="var(--text-2)"
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      <details>
        <summary>Model dates and values</summary>
        <ul>
          {models.map((m) => (
            <li key={m.model}>
              {m.model} · {m.selected ? 'Selected · ' : ''}
              {valid(m.ic) ? decimal(m.ic) : 'Unavailable'} · {span(m.start, m.end)}
            </li>
          ))}
        </ul>
      </details>
    </>
  )
}

function ChartValuesTable({
  data,
  series,
  format,
}: {
  data: { label: string; [key: string]: unknown }[]
  series: { key: string; name: string }[]
  format: (v: number) => string
}) {
  return (
    <details className="chart-values">
      <summary>Chart data</summary>
      <div className="structuredTable">
        <table>
          <thead>
            <tr>
              <th scope="col">Group</th>
              {series.map((s) => (
                <th scope="col" key={s.key}>
                  {s.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.map((r, i) => (
              <tr key={i}>
                <th scope="row">{r.label}</th>
                {series.map((s) => (
                  <td key={s.key}>{typeof r[s.key] === 'number' ? format(Number(r[s.key])) : '—'}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}
