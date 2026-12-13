import type { Estimator } from './predictionTypes'
import { Suspense, lazy, useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { display } from './display'
import { useDashboard } from './context'
import { useData } from './client'
import type { Stock as Detail } from './types'
import { useScreener, type RiskProof } from './risk_first_data'
import { Link } from './ui'
import { join, summary, swing, cost } from './selectors'
import {
  cleanName,
  total,
  money,
  dailyMove,
  change,
  tone,
  probability,
  scale,
  share,
  signed,
  dateText,
  count,
  traded,
  valid,
} from './format'
import { swings, costs, groups, copy, universe, compare, labels, type Field, missing, mismatch } from './copy'
import { StockActions } from './PersonalActions'
import { ComparisonValue, PositionSizer, PredictionDossier } from './PredictionDossier'
import type { Prediction } from './predictionTypes'
import { useRows } from './useRows'
import { stockPath } from './context'
import { DevPanel } from './mode'
import { Warning, PositionRuler, InfoPopover, State, Value, Cutoff } from './shared'
const History = lazy(() => import('./History'))
export default function Stock({ symbol }: { symbol: string }) {
  const [baselines, setBaselines] = useState(false),
    [reference, setReference] = useState(true),
    [kind, setKind] = useState('Amount'),
    [input, setInput] = useState('50000')
  const { cohort, meta, search } = useDashboard()
  const path = '/stocks/' + encodeURIComponent(symbol) + '?cohort='
  const predictions = useData<Prediction>(
    symbol ? '/stocks/' + encodeURIComponent(symbol) + '/predictions' : '',
  )
  const peers = useRows('liquid')
  const proof = useData<RiskProof>('/risk-evidence')
  const initial = useData<Detail>(path + cohort)
  const outside = cohort === 'liquid' && initial.value?.data.ranked === null
  const all = useData<Detail>(outside ? path + 'full' : '')
  const risk = useScreener(outside)
  const detail = outside ? all : initial,
    d = detail.value?.data
  const back = (
    <div className="line">
      <Link
        href="/stocks"
        onClick={(e) => {
          if (history.state?.fromList && !e.metaKey && !e.ctrlKey) {
            e.preventDefault()
            history.back()
          }
        }}
      >
        <ArrowLeft size={16} /> {copy.backToStocks}
      </Link>
    </div>
  )
  if (!symbol)
    return (
      <>
        <h1>{copy.weDonTHaveThisSymbol}</h1>
        <button onClick={() => search()}>{copy.searchStocks}</button>
      </>
    )
  if (!d?.ranked || !risk.value || !meta)
    return (
      <>
        {back}
        <h1>{symbol}</h1>
        <State request={!d?.ranked ? detail : risk} />
        <button onClick={() => search()}>{copy.searchStocks}</button>
      </>
    )
  const riskRow = risk.value.data.rows.find((v) => v.symbol === symbol)
  if (
    detail.value?.as_of !== risk.value.as_of ||
    d.ranked.symbol !== symbol ||
    d.ranked.date !== detail.value?.as_of ||
    risk.value.data.forward.available_through !== detail.value?.as_of ||
    d.cohort !== (outside ? 'full' : cohort) ||
    (riskRow && (riskRow.return_rank !== d.ranked.rank || riskRow.quintile !== d.ranked.quintile))
  )
    return (
      <>
        <h1>{symbol}</h1>
        <State request={{ error: mismatch, retry: risk.retry }} />
      </>
    )
  const r = {
      ...join(d.ranked, riskRow),
      volatility_warning: d.volatility_warning ?? riskRow?.volatility_warning,
    },
    n = meta.lineage.horizon
  const warning = r.volatility_warning
  const s = swing(r),
    c = cost(r),
    f = warning ? null : r.raw_return_floor
  const amount = Number(input) * (kind === 'Shares' ? (r.close ?? 0) : 1)
  const equivalent =
    reference && valid(f) && valid(r.close) && r.close * (1 + f) >= 0 ? r.close * (1 + f) : null
  const deliveryCutoff = share(proof.value?.data.delivery.data.delivery_cutoff) ?? '55.2%'
  const o = predictions.value?.data.ownership
  const b60 = predictions.value?.data.beta_60
  const recent20d = valid(r.vol_20d) ? r.vol_20d / Math.sqrt(252) : null
  const swingSummary =
    valid(r.daily_rms_return) && valid(recent20d) && recent20d > 0
      ? (r.daily_rms_return - recent20d) / recent20d <= -0.1
        ? `Swings expected to cool from ±${(recent20d * 100).toFixed(2)}% to ${dailyMove(r.daily_rms_return)}`
        : (r.daily_rms_return - recent20d) / recent20d >= 0.1
          ? `Swings expected to heat up from ±${(recent20d * 100).toFixed(2)}% to ${dailyMove(r.daily_rms_return)}`
          : `Swings expected to stay steady around ${dailyMove(r.daily_rms_return)}`
      : valid(r.daily_rms_return)
        ? `Expected swings ${dailyMove(r.daily_rms_return)}`
        : 'Expected swings —'
  const betaRegime = valid(b60) ? (b60 < 0.8 ? 'defensive' : b60 > 1.2 ? 'aggressive' : 'market-like') : null
  const promoterPct = o?.promoter_pct ?? r.promoter_pct
  const fiiPct = o?.fii_pct ?? r.fii_pct
  const diiPct = o?.dii_pct
  const rawOtherPct = o?.other_pct
  const knownSum = [promoterPct, fiiPct, diiPct].reduce<number>(
    (sum, v) => sum + (valid(v) ? Number(v.toFixed(1)) : 0),
    0,
  )
  const otherPct =
    valid(rawOtherPct) && Math.abs(knownSum + rawOtherPct - 100) < 0.5
      ? Math.max(0, Number((100 - knownSum).toFixed(1)))
      : rawOtherPct
  const qoqText = (delta?: number | null) =>
    valid(delta)
      ? ` (${Math.abs(delta) < 0.05 ? '' : delta > 0 ? '+' : '−'}${Math.abs(delta).toFixed(1)} pp QoQ)`
      : ''
  const holders = [
    ['Promoters', promoterPct, o?.promoter_change_qoq ?? r.promoter_change_qoq],
    ['Foreign institutional', fiiPct, o?.fii_change_qoq ?? r.fii_change_qoq],
    ['Domestic institutional', diiPct, o?.dii_change_qoq ?? r.dii_change_qoq],
    ['Public and other holders', otherPct, null],
  ] as const
  const similar =
    !warning && valid(r.volatility_percentile)
      ? (peers.rows ?? [])
          .filter(
            (x) =>
              x.symbol !== symbol &&
              x.is_fund === false &&
              !x.volatility_warning &&
              valid(x.volatility_percentile),
          )
          .sort(
            (a, b) =>
              Math.abs(a.volatility_percentile! - r.volatility_percentile!) +
              25 * Math.abs(a.quintile - r.quintile) -
              Math.abs(b.volatility_percentile! - r.volatility_percentile!) -
              25 * Math.abs(b.quintile - r.quintile),
          )
          .slice(0, 4)
      : []
  const reviewed = (
    <span className="amber" title={warning?.reason}>
      Under review · Split boundary
    </span>
  )
  const baselinePanel = (id: Estimator) =>
    baselines && (
      <div className="inline-baselines">
        <b>Model and saved baselines</b>
        {predictions.value ? (
          <ComparisonValue id={id} entry={predictions.value.data.modules[id]} />
        ) : (
          <State request={predictions} />
        )}
      </div>
    )
  const metric = (key: Field, title: string) => (
    <h3>
      {title}
      {key === 'raw_return_floor' && <small className="forwardBadge">Forward validation</small>}
      <InfoPopover term={key} />
    </h3>
  )
  return (
    <>
      {back}
      <section className="line stockTitle">
        <div>
          <h1 title={r.name ?? undefined}>{r.name ? cleanName(r.name) : symbol}</h1>
          <p>
            {symbol} · {r.liquid ? universe.liquid : universe.full}
            {outside && (
              <span className="tag" title={copy.notInTheTop400RankedAgainst} style={{ marginLeft: 8 }}>
                Not in the Top 400
              </span>
            )}
            {r.is_fund && copy.fund}
          </p>
        </div>
        <div>
          <strong>{display(r, 'close')}</strong>
          <p>
            {copy.close} {dateText(r.close_date) ?? missing} {copy.label1Month} <Value r={r} k="ret_21d" />
          </p>
        </div>
      </section>
      <div className="line">
        <StockActions symbol={symbol} />
        <button aria-pressed={baselines} onClick={() => setBaselines(!baselines)}>
          {baselines ? 'Hide baselines' : 'Show baselines'}
        </button>
      </div>
      <Warning row={r} />
      <section className={warning ? 'answer caution' : 'answer'}>
        <h2>{copy.inShort}</h2>
        {warning ? (
          <p>{summary(r, n)}</p>
        ) : (
          <ul>
            <li>
              {swingSummary}
              {valid(f) ? ` · Bad-case 1M floor ${signed(f)}` : ''}
            </li>
            <li>
              Beta {valid(b60) ? `${b60.toFixed(2)}× (${betaRegime})` : '—'} ·{' '}
              {c !== null ? `${costs[c]} cost risk` : 'Trading cost —'}
              {valid(r.turnover_value) ? ` · ${traded(r.turnover_value)} turnover` : ''}
            </li>
            <li>
              Momentum 1M {change(r.ret_21d) ?? '—'}, 3M {change(r.ret_63d) ?? '—'} ·{' '}
              {groups[r.quintile - 1]} ({display(r, 'rank_change', d.prior_date)})
              {r.breakout_watch ? ' · Breakout watch' : ''}
            </li>
          </ul>
        )}
      </section>
      <section>
        <h2>
          {copy.riskForTheNext} {n} {copy.tradingDays}
        </h2>
        {!warning && <PositionSizer {...{ kind, setKind, input, setInput }} />}
        <div className="riskDossier">
          <article>
            {metric('volatility_percentile', 'Expected swings')}
            <strong className="large">{s !== null ? dailyMove(r.daily_rms_return) : '—'}</strong>
            {s !== null ? (
              <>
                <b className={'tag b' + s}>
                  {swings[s]} · {scale(r.volatility_percentile!)}/100
                </b>
                <p className="impact">
                  {amount > 0 && valid(r.daily_rms_return)
                    ? '±' + total(amount * r.daily_rms_return) + '/day'
                    : 'Enter a position'}
                </p>
              </>
            ) : (
              warning && (
                <b className="tag amber" title={warning.reason}>
                  Under review
                </b>
              )
            )}
            {s !== null && <PositionRuler value={scale(r.volatility_percentile!)} type="swing" />}
            <p>
              Recent daily move (20d) <Value r={r} k="vol_20d" />
            </p>
            {baselinePanel('pairwise_risk_ranking')}
          </article>
          <article>
            {metric('raw_return_floor', 'Bad-case 1-month return')}
            <strong className="large">{valid(f) ? signed(f) : '—'}</strong>
            {valid(f) ? (
              <>
                <b className="tag">21 sessions</b>
                <p className="impact">
                  {amount > 0 ? total(amount * f) + ' · ' : ''}
                  {valid(r.close) ? 'Floor ≈ ' + total(r.close * (1 + f)) : ''}
                </p>
              </>
            ) : (
              warning && (
                <b className="tag amber" title={warning.reason}>
                  Under review
                </b>
              )
            )}
            {valid(f) && (
              <div
                style={
                  {
                    '--brand': 'linear-gradient(90deg, var(--risk-high), var(--chart-rose))',
                  } as React.CSSProperties
                }
              >
                <PositionRuler
                  value={f}
                  type="bad"
                  median={
                    risk.value.data.summary_stats?.median_raw_return_floor ??
                    risk.value.data.median_raw_return_floor
                  }
                />
              </div>
            )}
            {baselinePanel('raw_downside_floor')}
          </article>
          <article>
            {metric('liquidity_probability', 'Trading cost risk')}
            <strong className="large">
              {!warning && valid(r.liquidity_probability) ? probability(r.liquidity_probability) : '—'}
            </strong>
            {!warning && c !== null ? (
              <b className={'tag b' + c}>{costs[c]}</b>
            ) : (
              warning && (
                <b className="tag amber" title={warning.reason}>
                  Under review
                </b>
              )
            )}
            {c !== null && <PositionRuler value={r.liquidity_probability! * 100} type="cost" />}
            <p>Probability of unusually costly trading over the next {n} trading days.</p>
            <p>
              Latest traded value <Value r={r} k="turnover_value" />
            </p>
            {baselinePanel('liquidity_regime')}
          </article>
          <article>
            {metric('settlement_delivery_probability', 'Settlement delivery share')}
            <strong className="large">
              {valid(r.settlement_delivery_probability) ? probability(r.settlement_delivery_probability) : '—'}
            </strong>
            {valid(r.settlement_delivery_probability) && (
              <>
                {r.breakout_watch === true ? (
                  <b className="tag b2">Breakout Watch</b>
                ) : r.settlement_delivery_probability >= 0.5 ? (
                  <b className="tag b0">Likely</b>
                ) : null}
                <p className="caption">Chance of ≥{deliveryCutoff} delivery</p>
              </>
            )}
            {valid(r.settlement_delivery_probability) && (
              <progress
                aria-label="Chance of high delivery"
                value={r.settlement_delivery_probability}
                max={1}
              />
            )}
            <p>
              Delivery share threshold · <Cutoff />
            </p>
            <dl>
              <div>
                <dt>Latest delivery share</dt>
                <dd>
                  <Value r={r} k="delivery_pct" />
                </dd>
              </div>
              <div>
                <dt>Volume vs usual</dt>
                <dd>
                  <Value r={r} k="volume_ratio" />
                </dd>
              </div>
            </dl>
            <p className="caption">
              Delivery share measures delivered versus intraday-netted turnover. It cannot identify who
              traded.
            </p>
            {baselinePanel('delivery_churn')}
          </article>
        </div>
        <p className="caption">
          {compare} <Link href="/track-record">View forward validation →</Link>
        </p>
      </section>
      <section className="rankBox">
        {baselines && (
          <p className="caption">
            Rank compares potential returns within this stock list. Risk estimates are calculated separately.
          </p>
        )}
        <h2>
          Model rank <InfoPopover term="quintile" />
        </h2>
        {warning ? (
          reviewed
        ) : (
          <>
            <div className="line">
              <Value r={r} k="quintile" />
              <span>
                {display(r, 'rank_change', d.prior_date)} · {share(r.percentile)} percentile
              </span>
            </div>
            <p>
              {
                [
                  'Bottom fifth: 0th–20th percentile.',
                  'Lower fifth: 20th–40th percentile.',
                  'Middle fifth: 40th–60th percentile.',
                  'Second-highest fifth: 60th–80th percentile.',
                  'Highest fifth: 80th–100th percentile.',
                ][r.quintile - 1]
              }
            </p>
          </>
        )}
      </section>
      <Suspense fallback={<State request={detail} />}>
        <History
          data={d}
          scenario={equivalent}
          scenarioToggle={
            valid(f) ? (
              <label className="scenario-toggle">
                <input type="checkbox" checked={reference} onChange={(e) => setReference(e.target.checked)} />
                Show 21d bad-case price line
              </label>
            ) : null
          }
        />
      </Suspense>
      <PredictionDossier symbol={symbol} />
      {!!similar.length && (
        <section>
          <h2>Similar-risk Top 400 listings</h2>
          <div className="quant-grid">
            {similar.map((item) => (
              <article key={item.symbol}>
                <div className="line">
                  <Link href={stockPath(item.symbol) + '?universe=liquid'}>{item.symbol}</Link>
                  <StockActions compact symbol={item.symbol} />
                </div>
                <small>
                  {cleanName(item.name ?? '')} · {money(item.close) ?? '—'} ·{' '}
                  <span className={tone(item.ret_21d)}>1M {change(item.ret_21d) ?? '—'}</span>
                  <br />
                  Swings {dailyMove(item.daily_rms_return) ?? '—'} · Bad case{' '}
                  {signed(item.raw_return_floor)}
                </small>
              </article>
            ))}
          </div>
        </section>
      )}
      <div className="riskDossier peersGrid">
        <section>
          <h2>Compared with other stocks</h2>
          <p>{copy.percentilesUseTheSavedComparisonGroupFor}</p>
          {(
            [
              'ret_21d',
              'ret_63d',
              'vol_20d',
              'vol_60d',
              'delivery_pct',
              'turnover_value',
              'fii_pct',
              'promoter_pct',
            ] as const
          ).map((k) => {
            const v =
              k === 'turnover_value' ? r.turnover_percentile : r[(k + '_percentile') as 'ret_21d_percentile']
            const affected = warning && (k.startsWith('vol_') || k.startsWith('ret_'))
            return (
              <div className="peer" key={k}>
                <b>
                  {k === 'fii_pct'
                    ? 'Foreign institutional ownership'
                    : k === 'promoter_pct'
                      ? 'Promoter ownership'
                      : labels[k]}
                </b>{' '}
                {k === 'fii_pct' || k === 'promoter_pct' ? (share(r[k]) ?? '—') : <Value r={r} k={k} />}
                {valid(v) && !affected && (
                  <>
                    <small>{count(v)}th percentile</small>
                    <progress
                      value={v}
                      max={100}
                      style={k.startsWith('vol_') ? { accentColor: 'var(--risk-high)' } : undefined}
                      aria-label={
                        k === 'fii_pct'
                          ? 'Foreign institutional ownership'
                          : k === 'promoter_pct'
                            ? 'Promoter ownership'
                            : labels[k]
                      }
                    />
                  </>
                )}
              </div>
            )
          })}
        </section>
        <section>
          <h2>Ownership and trading activity</h2>
          <p>Latest eligible quarterly filing for this session.</p>
          {holders.every(([, value]) => valid(value)) && (
            <div className="ownership-mix" aria-hidden="true">
              {holders.map(([label, value]) => (
                <i key={label} style={{ flex: value! }} />
              ))}
            </div>
          )}
          <dl className="ownership-legend">
            {holders.map(([label, value, qoq], i) => (
              <div key={label}>
                <dt>
                  <i className={'owner-' + i} />
                  {label}
                </dt>
                <dd
                  title={
                    label === 'Promoters' && !valid(value)
                      ? 'Professionally managed / no promoter group reported'
                      : undefined
                  }
                >
                  {share(value) ?? '—'}
                  {qoqText(qoq)}
                  {label === 'Promoters' && !valid(value) && (
                    <small className="caption"> (Professionally managed / no promoter group reported)</small>
                  )}
                </dd>
              </div>
            ))}
          </dl>
          <h3>Recent trading activity</h3>
          <p>
            Volume vs 20-day average · <Value r={r} k="volume_ratio" />
          </p>
          {valid(r.volume_ratio) && (
            <meter
              min={0}
              max={Math.max(2, r.volume_ratio)}
              value={r.volume_ratio}
              aria-label="Volume multiple"
            />
          )}
        </section>
      </div>
      {d.pilot && (d.pilot.headlines.length > 0 || d.pilot.sentiment.length > 0) && (
        <details>
          <summary>
            Archived 16-stock pilot news &amp; sentiment · ended {dateText(d.pilot_news_end)} · outside model
            inputs
          </summary>
          {d.pilot.sentiment.at(-1) && (
            <p>
              Latest sentiment {d.pilot.sentiment.at(-1)?.sentiment_mean ?? '—'} ·{' '}
              {dateText(d.pilot.sentiment_end)}
            </p>
          )}
          {d.pilot.headlines.map((item) => (
            <p key={item.date + item.title}>
              <b>{item.title}</b>
              <br />
              {item.source} · {dateText(item.date)}
            </p>
          ))}
        </details>
      )}
      <DevPanel
        title={copy.stockSourcesRankingRiskPilotNewsSentiment}
        data={{ ranking: d.ranked, risk: riskRow, pilot: d.pilot }}
      >
        {detail.value?.source.map((v) => (
          <p key={v}>
            <a href={'/api/v2/source?path=' + encodeURIComponent(v)}>{v}</a>
          </p>
        ))}
      </DevPanel>
    </>
  )
}
