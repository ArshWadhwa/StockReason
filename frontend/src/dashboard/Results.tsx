import { span, rate } from './metrics'
import { useData } from './client'
import { useDashboard } from './context'
import type { Evidence, Win } from './types'
import type { RiskProof, Summary } from './risk_first_data'
import { dateText, count, valid, pct, fixed } from './format'
import { State } from './shared'
import { Link } from './ui'
import { copy, missing, universe } from './copy'
export function Bar({
  label,
  v,
  base = false,
  text,
  max = 1,
}: {
  label: string
  v: number | null
  base?: boolean
  text?: string
  max?: number
}) {
  return (
    <div className="bar">
      <span>{label}</span>
      <span aria-hidden="true">
        <i
          className={base ? 'base' : ''}
          style={{ width: (valid(v) ? Math.min((Math.abs(v) / max) * 100, 100) : 0) + '%' }}
        />
      </span>
      <b>{text ?? rate(v)}</b>
    </div>
  )
}
export function FrequencyGrid({ value, aim }: { value: number; aim: number }) {
  if (!valid(value) || !valid(aim)) return <p>{missing}</p>
  const n = Math.round(value * 100)
  return (
    <>
      <p>
        <b>About {100 - n} in 100 outcomes fell below the floor.</b> Target {pct(1 - aim)}.
      </p>
      <div className="grid100" aria-hidden="true">
        {Array.from({ length: 100 }, (_, i) => (
          <i className={i < n ? 'covered' : 'breach'} key={i} />
        ))}
      </div>
    </>
  )
}
export function LiveTestCard({ small = false }: { small?: boolean }) {
  const request = useData<{
    summary: Summary
    receipts: {
      modules: Record<string, { sessions_matured: number | null; horizon_sessions: number | null }>
    }[]
    modules?: Record<string, { non_overlapping_matured_windows: number | null }>
  }>('/risk-forward')
  const d = request.value?.data
  if (!d) return <State request={request} />
  const s = d.summary,
    modules = d.receipts.at(-1)?.modules ?? {}
  const tracking = [
    'pairwise_risk_ranking',
    'raw_downside_floor',
    'liquidity_regime',
    'delivery_churn',
  ].filter((k) => k in modules).length
  return (
    <div className="forwardCompact">
      <h3>Forward validation · {tracking} public modules tracked</h3>
      <details>
        <summary>Progress by module</summary>
        <div className="forward-modules">
          {(
            [
              ['pairwise_risk_ranking', 'Expected swings'],
              ['raw_downside_floor', 'Bad-case return'],
              ['liquidity_regime', 'Trading cost'],
              ['delivery_churn', 'Delivery share'],
            ] as const
          ).map(([key, label]) => {
            const m = modules[key],
              windows = d.modules?.[key]?.non_overlapping_matured_windows
            return (
              <div key={key}>
                <b>{label}</b>
                {m ? (
                  <small>
                    {count(m.sessions_matured)}/{count(m.horizon_sessions)} sessions
                    {valid(windows) && valid(s.minimum_windows_for_review)
                      ? ' · ' + windows + '/' + s.minimum_windows_for_review + ' windows'
                      : ''}
                  </small>
                ) : (
                  <small>Unavailable</small>
                )}
              </div>
            )
          })}
        </div>
      </details>
      {!small && (
        <p>
          Bad-case test started {dateText(s.first_receipt_at_ist) ?? missing} ·{' '}
          <b>
            {count(s.sessions_matured)} / {count(s.horizon_sessions)}
          </b>{' '}
          sessions observed ·{' '}
          <b>
            {count(s.non_overlapping_matured_windows)} / {count(s.minimum_windows_for_review)}
          </b>{' '}
          independent review windows
        </p>
      )}
      {s.non_overlapping_matured_windows === 0 && <p>No prospective results yet.</p>}
    </div>
  )
}
const wins = (v: Win) =>
  valid(v.wins) && valid(v.periods) && v.periods ? count(v.wins) + copy.of + count(v.periods) : missing
export function ComparisonBar({ a, b }: { a: Win; b: Win }) {
  return (
    <>
      <Bar label={copy.model} v={a.win_rate} text={wins(a)} />
      <Bar label={copy.random} v={b.win_rate} text={wins(b)} base />
    </>
  )
}
export function ProofTeaser() {
  const { cohort } = useDashboard(),
    proof = useData<RiskProof>('/risk-evidence'),
    ev = useData<Evidence>('/evidence')
  const f = proof.value?.data.floor,
    g = ev.value?.data.baskets.observed.cohorts[cohort]
  return (
    <section>
      <h2>{copy.hasItWorkedBefore}</h2>
      <div className="trio teasers">
        <article>
          <h3>{copy.badCaseEstimate}</h3>
          {f ? (
            <>
              <FrequencyGrid value={f.data.coverage} aim={f.data.target_coverage} />
              <p>
                Retrospective · {count(f.data.rows)} stock-sessions · Average width {pct(f.data.mean_width)}.
              </p>
              <p>
                Pinball loss {fixed(f.data.pinball, 5)} vs HAR {fixed(f.data.har_pinball, 5)} and Vol60{' '}
                {fixed(f.data.vol60_pinball, 5)}. Lower is better.
              </p>
              <small>
                {copy.allStocks} {span(f.first, f.last)}
              </small>
            </>
          ) : (
            <State request={proof} />
          )}
          <Link href="/track-record#bad">{copy.seeCoverage}</Link>
        </article>
        <article>
          <h3>Risk &amp; return evidence</h3>
          {proof.value && (
            <p>
              Volatility ordering {pct(proof.value.data.volatility.data.model_accuracy)} vs{' '}
              {pct(proof.value.data.volatility.data.trailing_accuracy)} trailing and{' '}
              {pct(proof.value.data.volatility.data.matched_return_accuracy)} matched return ordering.
            </p>
          )}
          {g ? (
            <>
              <p>{copy.periodsWhenTheTop10BeatThe}</p>
              <ComparisonBar
                a={g.strategy.long_short_positive}
                b={g.random_equal_weight.long_short_positive}
              />
              <small>
                {universe[cohort]} · {span(g.start, g.end)}
              </small>
            </>
          ) : (
            <State request={ev} />
          )}
          <Link href="/track-record#groups">{copy.compareResults}</Link>
        </article>
        <article>
          <LiveTestCard small />
          <Link href="/track-record#forward">{copy.followTheTest}</Link>
        </article>
      </div>
    </section>
  )
}
