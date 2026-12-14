import { estimatorLabels, type Estimator } from './predictionTypes'
import { Suspense, lazy, useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { Sparkline, useSparklines } from './Sparkline'
import { CalibratedRulerGauge } from './BentoVisuals'
import { display } from './display'
import { useDashboard } from './context'
import { useData } from './client'
import type { Stock as Detail } from './types'
import { useScreener } from './risk_first_data'
import { Link } from './ui'
import { join, summary, swing, cost, type Row } from './selectors'
import {
  cleanName,
  total,
  priceInr,
  dailyMove,
  change,
  probability,
  scale,
  share,
  signed,
  dateText,
  count,
  ordinal,
  traded,
  tickerStyle,
  valid,
  fixed,
  money,
} from './format'
import { swings, costs, groups, copy, universe, compare, labels, missing, mismatch } from './copy'
import { StockActions } from './PersonalActions'
import { ComparisonValue, PositionSizer, PredictionDossier } from './PredictionDossier'
import type { Prediction } from './predictionTypes'
import { useRows } from './useRows'
import { stockPath } from './context'
import { DevPanel } from './mode'
import { Warning, PositionRuler, InfoPopover, State, Value } from './shared'
const History = lazy(() => import('./History'))
type LowerTab = 'peers' | 'ownership' | 'experimental' | 'baselines'

function SimilarPeersStrip({ similar }: { similar: Row[] }) {
  const peerSparklines = useSparklines(similar.map((x) => x.symbol), 21)
  return (
    <section aria-label="Similar-risk Top 400 listings">
      <div className="line" style={{ marginBottom: 10 }}>
        <h2 style={{ fontSize: 16, fontWeight: 600 }}>Similar-risk Top 400 peers</h2>
      </div>
      <div className="bento-strip-grid">
        {similar.map((item) => (
          <article
            key={item.symbol}
            className="bento-stock-mini"
            style={{
              background: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              boxShadow: 'var(--shadow-card)',
            }}
          >
            {/* Row 1: Clean Header (Ticker left, 1-Month % pill right — zero collision) */}
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <Link
                href={stockPath(item.symbol) + '?universe=liquid'}
                style={{
                  fontWeight: 700,
                  fontSize: 13.5,
                  color: 'var(--text-primary)',
                  whiteSpace: 'nowrap',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                }}
              >
                {item.symbol}
              </Link>
              <span className={`bento-pill ${(item.ret_21d ?? 0) >= 0 ? 'pos' : 'neg'}`}>
                {change(item.ret_21d) ?? '—'}
              </span>
            </div>

            {/* Row 2: Hero Price + Swing/Floor Subline */}
            <div>
              <strong style={{ fontSize: 19, fontWeight: 700, letterSpacing: '-0.02em', display: 'block' }}>
                {priceInr(item.close)}
              </strong>
              <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                {dailyMove(item.daily_rms_return) ?? '—'} · Floor {signed(item.raw_return_floor)}
              </span>
            </div>

            {/* Row 3: Full-Width Smooth Bezier Sparkline */}
            <div style={{ width: '100%', paddingTop: 2 }}>
              <Sparkline
                series={peerSparklines[item.symbol]}
                width={220}
                height={34}
                positive={(item.ret_21d ?? 0) >= 0}
              />
            </div>
          </article>
        ))}
      </div>
    </section>
  )
}

export default function Stock({ symbol }: { symbol: string }) {
  const [lowerTab, setLowerTab] = useState<LowerTab>('peers'),
    [reference, setReference] = useState(true),
    [kind, setKind] = useState('Amount'),
    [input, setInput] = useState('50000')
  const { cohort, meta, search } = useDashboard()
  const path = '/stocks/' + encodeURIComponent(symbol) + '?cohort='
  const predictions = useData<Prediction>(
    symbol ? '/stocks/' + encodeURIComponent(symbol) + '/predictions' : '',
  )
  const peers = useRows('liquid')
  const initial = useData<Detail>(path + cohort)
  const outside = cohort === 'liquid' && initial.value?.data.ranked === null
  const all = useData<Detail>(outside ? path + 'full' : '')
  const risk = useScreener(outside)
  const detail = outside ? all : initial,
    d = detail.value?.data
  const back = (
    <div className="line" style={{ fontSize: 13 }}>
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
      <span style={{ color: 'var(--text-muted)' }}>
        <Link href="/stocks" style={{ color: 'var(--text-muted)' }}>
          Stocks
        </Link>{' '}
        › <strong style={{ color: 'var(--text-primary)' }}>{symbol}</strong>
      </span>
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
  const similarSymbols =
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
  const o = predictions.value?.data.ownership
  const b60 = predictions.value?.data.beta_60
  const ext = predictions.value?.data.extras ?? {}
  const sessionActivity = r.close_date ? d.price_activity?.[r.close_date] : undefined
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
      ? Math.abs(delta) < 0.05
        ? ' (No change vs last quarter)'
        : ` (${delta > 0 ? '+' : '−'}${Math.abs(delta).toFixed(1)} percentage points vs last quarter)`
      : ''
  const holders = [
    ['Promoters', promoterPct, o?.promoter_change_qoq ?? r.promoter_change_qoq, 'Promoters'],
    ['Foreign inst.', fiiPct, o?.fii_change_qoq ?? r.fii_change_qoq, 'Foreign Institutional Investors'],
    ['Domestic inst.', diiPct, o?.dii_change_qoq ?? r.dii_change_qoq, 'Domestic Institutional Investors'],
    ['Public & other', otherPct, null, 'Public and other holders'],
  ] as const
  const similar = similarSymbols
  const reviewed = (
    <span className="amber" title={warning?.reason}>
      Under review · Split boundary
    </span>
  )
  const baselinePanel = (id: Estimator) => (
    <div className="inline-baselines" style={{ marginTop: 8 }}>
      <b>{estimatorLabels[id]} · Model &amp; saved baselines</b>
      {predictions.value ? (
        <ComparisonValue id={id} entry={predictions.value.data.modules[id]} />
      ) : (
        <State request={predictions} />
      )}
    </div>
  )
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {back}
      <Warning row={r} />

      <div className="bento-terminal-grid">
        {/* Left 70% Column */}
        <div className="bento-terminal-left">
          {/* 1. Hero Price & Rank Terminal Card */}
          <section className="bento-card">
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 14, alignItems: 'flex-start' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                <span className="bento-monogram" style={{ width: 44, height: 44, fontSize: 14, ...tickerStyle(symbol) }}>
                  {symbol.slice(0, 2)}
                </span>
                <div>
                  <h1 title={r.name ?? undefined} style={{ fontSize: 22, lineHeight: 1.2 }}>
                    {r.name ? cleanName(r.name) : symbol}
                  </h1>
                  <div style={{ fontSize: 12.5, color: 'var(--text-muted)', marginTop: 2 }}>
                    {symbol} · {r.liquid ? universe.liquid : universe.full}
                    {outside && (
                      <span className="tag" title={copy.notInTheTop400RankedAgainst} style={{ marginLeft: 8 }}>
                        Not in the Top 400
                      </span>
                    )}
                    {r.is_fund && copy.fund}
                    {ext.is_prolonged_suspension === 1 && (
                      <span className="bento-pill warn" style={{ marginLeft: 8 }}>
                        Prolonged suspension
                      </span>
                    )}
                    {ext.is_trading_resumption === 1 && (
                      <span className="bento-pill warn" style={{ marginLeft: 8 }}>
                        Trading resumption
                      </span>
                    )}
                  </div>
                </div>
              </div>

              <div style={{ textAlign: 'right' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, justifyContent: 'flex-end' }}>
                  <strong style={{ fontSize: 32, fontWeight: 700, letterSpacing: '-0.03em' }}>
                    {display(r, 'close')}
                  </strong>
                  {warning ? (
                    <span className="bento-pill warn">Split review</span>
                  ) : (
                    valid(r.ret_21d) && (
                      <span className={`bento-pill ${r.ret_21d >= 0 ? 'pos' : 'neg'}`}>
                        {change(r.ret_21d)} (1-Month)
                      </span>
                    )
                  )}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, justifyContent: 'flex-end', marginTop: 4, fontSize: 12, color: 'var(--text-muted)' }}>
                  <span>
                    {copy.close} {dateText(r.close_date) ?? missing}
                  </span>
                </div>
              </div>
            </div>

            {/* 3-Signal In Short Synthesis Strip */}
            <div
              className={warning ? 'answer caution' : 'bento-acc-well'}
              style={{ margin: '16px 0' }}
            >
              {warning ? (
                <p style={{ margin: 0 }}>{summary(r, n)}</p>
              ) : (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 16px', fontSize: 13 }}>
                  <span>{swingSummary}</span>
                  <span>· Beta {valid(b60) ? `${b60.toFixed(2)}× (${betaRegime})` : '—'}</span>
                  <span>· {c !== null ? `${costs[c]} cost risk` : 'Trading cost —'}</span>
                  <span>· {groups[r.quintile - 1]} ({display(r, 'rank_change', d.prior_date)})</span>
                </div>
              )}
            </div>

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
          </section>

          {/* 2. Unified 4-Tab Lower Workspace Card (cuts vertical clutter in half) */}
          <section className="bento-card" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            <div className="bento-seg-pill" role="tablist" aria-label="Stock research sections">
              {(
                [
                  ['peers', 'Risk & Peer Context'],
                  ['ownership', 'Ownership & Activity'],
                  ['experimental', 'Experimental Models'],
                  ['baselines', 'Model Baselines'],
                ] as [LowerTab, string][]
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={lowerTab === id}
                  className={lowerTab === id ? 'active' : ''}
                  onClick={() => setLowerTab(id)}
                >
                  {label}
                </button>
              ))}
            </div>

            {lowerTab === 'peers' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
                {!!similar.length && <SimilarPeersStrip similar={similar} />}
                <div>
                  <h2 style={{ fontSize: 16, fontWeight: 600 }}>
                    Compared with {outside || cohort === 'full' ? 'All stocks' : 'Top 400'} peers
                  </h2>
                  <p style={{ fontSize: 12.5, color: 'var(--text-muted)', marginTop: 2 }}>
                    {copy.percentilesUseTheSavedComparisonGroupFor}
                  </p>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '12px 24px', marginTop: 12 }}>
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
                              ? 'Foreign Institutional Ownership'
                              : k === 'promoter_pct'
                                ? 'Promoter Ownership'
                                : labels[k]}
                          </b>{' '}
                          {k === 'fii_pct' || k === 'promoter_pct' ? (share(r[k]) ?? '—') : <Value r={r} k={k} />}
                          {valid(v) && !affected && (
                            <>
                              <small>{ordinal(v)} percentile</small>
                              <progress
                                value={v}
                                max={100}
                                style={k.startsWith('vol_') ? { accentColor: 'var(--warning)' } : undefined}
                                aria-label={
                                  k === 'fii_pct'
                                    ? 'Foreign Institutional Ownership'
                                    : k === 'promoter_pct'
                                      ? 'Promoter Ownership'
                                      : labels[k]
                                }
                              />
                            </>
                          )}
                        </div>
                      )
                    })}
                  </div>
                </div>
                {Object.values(ext).some((v) => valid(v)) && (
                  <div style={{ paddingTop: 14, borderTop: '1px solid var(--border-subtle)' }}>
                    <h3 style={{ fontSize: 15, fontWeight: 600 }}>Price, Momentum &amp; Technical Signals</h3>
                    <p style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 2 }}>
                      Computed point-in-time session features from the accepted feature snapshot.
                    </p>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '10px 18px', marginTop: 12 }}>
                      {(
                        [
                          ['1-Day Return', change(ext.ret_1d)],
                          ['5-Day Return', change(ext.ret_5d)],
                          ['10-Day Return', change(ext.ret_10d)],
                          ['6-Month Return (126d)', change(ext.ret_126d)],
                          ['1-Day Excess vs NIFTY', change(ext.excess_ret_market_1d)],
                          ['21-Day Excess vs NIFTY', change(ext.excess_ret_market_21d)],
                          ['14-Day RSI', valid(ext.rsi_14) ? fixed(ext.rsi_14, 1) : null],
                          ['MACD (%)', valid(ext.macd_pct) ? `${fixed(ext.macd_pct * 100, 2)}%` : null],
                          ['ATR (%)', valid(ext.atr_pct) ? `${fixed(ext.atr_pct * 100, 2)}%` : null],
                          ['High-Low Spread', valid(ext.hl_spread) ? `${fixed(ext.hl_spread * 100, 2)}%` : null],
                          ['Distance to 20d MA', change(ext.dist_ma20)],
                          ['Distance to 50d MA', change(ext.dist_ma50)],
                          ['Distance to 200d MA', change(ext.dist_ma200)],
                          ['52W High Proximity', valid(ext.proximity_high_252) ? `${fixed(ext.proximity_high_252 * 100, 1)}%` : null],
                          ['Risk Momentum (21d)', valid(ext.risk_momentum_21) ? fixed(ext.risk_momentum_21, 2) : null],
                          ['Risk Momentum (63d)', valid(ext.risk_momentum_63) ? fixed(ext.risk_momentum_63, 2) : null],
                          ['Turnover Ratio (20d)', valid(ext.turnover_ratio_20d) ? `${fixed(ext.turnover_ratio_20d, 2)}×` : null],
                          ['Amihud Illiquidity', valid(ext.amihud_illiquidity) ? ext.amihud_illiquidity.toExponential(2) : null],
                        ] as [string, string | null][]
                      ).map(([label, val]) => (
                        <div className="peer" key={label}>
                          <b>{label}</b> <span>{val ?? '—'}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {lowerTab === 'ownership' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                <div>
                  <h2 style={{ fontSize: 16, fontWeight: 600 }}>Ownership &amp; Trading Activity</h2>
                  <p style={{ fontSize: 12.5, color: 'var(--text-muted)', marginTop: 2 }}>
                    Latest eligible quarterly filing for this session.
                  </p>
                </div>
                {holders.some(([, v]) => valid(v)) && (
                  <div className="bento-seg-bar" style={{ height: 14, borderRadius: 9999 }}>
                    {holders.map(([label, value], i) =>
                      valid(value) && value > 0 ? (
                        <span
                          key={label}
                          title={`${label}: ${share(value)}`}
                          style={{
                            flex: value,
                            background: ['#5b7cff', '#10b981', '#f59e0b', '#94a3b8'][i],
                          }}
                        />
                      ) : null,
                    )}
                  </div>
                )}
                <dl className="ownership-legend" style={{ marginTop: 4 }}>
                  {holders.map(([label, value, qoq, fullTitle], i) => (
                    <div key={label} style={{ alignItems: 'flex-start' }}>
                      <dt title={fullTitle}>
                        <i className={'owner-' + i} />
                        {label}
                      </dt>
                      <dd>
                        <strong>{share(value) ?? '—'}</strong>
                        <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{qoqText(qoq)}</span>
                      </dd>
                    </div>
                  ))}
                </dl>
                {(valid(d.institutional_pct) ||
                  valid(ext.institutional_change_qoq) ||
                  valid(ext.promoter_change_yoy) ||
                  valid(ext.public_change_qoq) ||
                  valid(ext.smart_money_delta)) && (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '10px 18px', paddingTop: 10, borderTop: '1px solid var(--border-subtle)' }}>
                    {[
                      ['Total Institutional', share(d.institutional_pct ?? null)],
                      ['Institutional QoQ', valid(ext.institutional_change_qoq) ? `${ext.institutional_change_qoq >= 0 ? '+' : '−'}${fixed(Math.abs(ext.institutional_change_qoq), 2)} pp` : null],
                      ['Promoter YoY', valid(ext.promoter_change_yoy) ? `${ext.promoter_change_yoy >= 0 ? '+' : '−'}${fixed(Math.abs(ext.promoter_change_yoy), 2)} pp` : null],
                      ['Public QoQ', valid(ext.public_change_qoq) ? `${ext.public_change_qoq >= 0 ? '+' : '−'}${fixed(Math.abs(ext.public_change_qoq), 2)} pp` : null],
                      ['Smart Money Delta', valid(ext.smart_money_delta) ? `${ext.smart_money_delta >= 0 ? '+' : '−'}${fixed(Math.abs(ext.smart_money_delta), 2)} pp` : null],
                    ].map(([label, val]) => (
                      <div className="peer" key={String(label)}>
                        <b>{label}</b> <span>{val ?? '—'}</span>
                      </div>
                    ))}
                  </div>
                )}
                <div style={{ paddingTop: 12, borderTop: '1px solid var(--border-subtle)' }}>
                  <h3 style={{ fontSize: 14, fontWeight: 600 }}>Recent Trading &amp; Delivery Activity</h3>
                  <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                    Volume vs 20-Day average · <Value r={r} k="volume_ratio" />
                    {valid(ext.abnormal_delivery_ratio) && ` · Abnormal delivery ${fixed(ext.abnormal_delivery_ratio, 2)}×`}
                    {valid(ext.delivery_pct_spread) && ` · Delivery spread ${ext.delivery_pct_spread >= 0 ? '+' : '−'}${fixed(Math.abs(ext.delivery_pct_spread), 1)} pp`}
                  </p>
                  {valid(r.volume_ratio) && (
                    <meter
                      min={0}
                      max={Math.max(2, r.volume_ratio)}
                      value={r.volume_ratio}
                      aria-label="Volume multiple"
                    />
                  )}
                  {sessionActivity && (
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 10, marginTop: 10 }}>
                      {[
                        ['Session Open', money(sessionActivity.open)],
                        ['Session High', money(sessionActivity.high)],
                        ['Session Low', money(sessionActivity.low)],
                        ['Session Volume', valid(sessionActivity.volume) ? count(sessionActivity.volume) : null],
                      ].map(([label, val]) => (
                        <div className="peer" key={String(label)}>
                          <b>{label}</b> <span>{val ?? '—'}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}

            {lowerTab === 'experimental' && (
              <div>
                <PredictionDossier symbol={symbol} />
                {d.pilot && (d.pilot.headlines.length > 0 || d.pilot.sentiment.length > 0 || d.pilot.interval) && (
                  <details style={{ marginTop: 14 }}>
                    <summary>
                      Archived 16-stock pilot news &amp; sentiment · ended {dateText(d.pilot_news_end)} · outside model inputs
                    </summary>
                    {d.pilot.interval && (
                      <p style={{ fontSize: 12.5, marginTop: 8 }}>
                        <strong>Archived conformal interval ({dateText(d.pilot.interval.as_of)}, {d.pilot.interval.horizon}d):</strong>{' '}
                        {change(d.pilot.interval.lower)} to {change(d.pilot.interval.upper)} ·{' '}
                        Nominal {(d.pilot.interval.nominal_coverage * 100).toFixed(0)}% / Observed{' '}
                        {(d.pilot.interval.observed_coverage * 100).toFixed(1)}%
                      </p>
                    )}
                    {d.pilot.sentiment.length > 0 && (
                      <div style={{ marginTop: 8, overflowX: 'auto' }}>
                        <table style={{ width: '100%', fontSize: 12 }}>
                          <thead>
                            <tr>
                              <th align="left">Date</th>
                              <th align="right">News count</th>
                              <th align="right">Mean sentiment</th>
                            </tr>
                          </thead>
                          <tbody>
                            {d.pilot.sentiment.slice(-10).map((s) => (
                              <tr key={s.date}>
                                <td>{dateText(s.date)}</td>
                                <td align="right">{valid(s.news_count) ? count(s.news_count) : '—'}</td>
                                <td align="right">{valid(s.sentiment_mean) ? fixed(s.sentiment_mean, 3) : '—'}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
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
              </div>
            )}

            {lowerTab === 'baselines' && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 14 }}>
                {baselinePanel('pairwise_risk_ranking')}
                {baselinePanel('raw_downside_floor')}
                {baselinePanel('liquidity_regime')}
                {baselinePanel('delivery_churn')}
              </div>
            )}
          </section>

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
        </div>

        {/* Right Sticky 360px Risk & Position Control Panel */}
        <aside className="bento-terminal-right" aria-label="Risk and position sizing">
          {warning ? (
            <div className="bento-panel-card">
              <span style={{ fontSize: 12, color: 'var(--warning)', fontWeight: 600 }}>
                Position sizing paused while split boundary is under review.
              </span>
            </div>
          ) : (
            <div className="bento-panel-card">
              <PositionSizer {...{ kind, setKind, input, setInput }} />
              {kind === 'Amount' && valid(r.close) && r.close > 0 && Number(input) > 0 && (
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
                  ≈ {count(Math.floor(Number(input) / r.close))} whole shares ·{' '}
                  {priceInr(Math.floor(Number(input) / r.close) * r.close)}
                </div>
              )}
            </div>
          )}

          {/* Expected Swings Gauge */}
          <div className="bento-panel-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 12, color: 'var(--text-muted)', fontWeight: 600 }}>
                Expected swings <InfoPopover term="volatility_percentile" />
              </span>
              {s !== null ? (
                <span className={`bento-pill ${s === 0 ? 'pos' : s === 2 ? 'warn' : 'neu'}`}>
                  {swings[s]} · {scale(r.volatility_percentile!)}/100
                </span>
              ) : (
                warning && reviewed
              )}
            </div>
            <strong style={{ fontSize: 26, fontWeight: 700, letterSpacing: '-0.02em' }}>
              {s !== null ? dailyMove(r.daily_rms_return) : '—'}
            </strong>
            <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
              {s !== null
                ? amount > 0 && valid(r.daily_rms_return)
                  ? `±${total(amount * r.daily_rms_return)}/day on ${total(amount)}`
                  : 'Enter a position size'
                : 'Quarantined · Split boundary review'}
            </div>
            {s !== null && <CalibratedRulerGauge value={scale(r.volatility_percentile!)} />}
            {baselinePanel('pairwise_risk_ranking')}
          </div>

          {/* Bad-Case 1M Floor */}
          <div className="bento-panel-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 12, color: 'var(--text-muted)', fontWeight: 600 }}>
                1-Month Bad-Case Estimate <InfoPopover term="raw_return_floor" />
              </span>
              <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Live test in progress</span>
            </div>
            <strong
              style={{
                fontSize: 26,
                fontWeight: 700,
                letterSpacing: '-0.02em',
                color: valid(f) ? 'var(--danger)' : 'var(--text-muted)',
              }}
            >
              {valid(f) ? signed(f) : '—'}
            </strong>
            <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
              {valid(f)
                ? `${amount > 0 ? total(amount * f) + ' · ' : ''}${valid(r.close) ? 'Floor ≈ ' + priceInr(r.close * (1 + f)) : ''}`
                : warning
                  ? 'Under split-boundary review'
                  : 'Unavailable'}
            </div>
            {valid(f) && (
              <div style={{ '--brand': 'linear-gradient(90deg, var(--warning), var(--danger))' } as React.CSSProperties}>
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
          </div>

          {/* Primary Actions + 5-Row Receipt Ledger */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <Link
              href={`/compare?universe=${cohort}&symbols=${encodeURIComponent(symbol)}`}
              className="bento-obsidian-cta"
              style={{ textDecoration: 'none' }}
            >
              Compare Stock →
            </Link>
            <div style={{ display: 'flex', justifyContent: 'center' }}>
              <StockActions symbol={symbol} />
            </div>
            <div className="bento-receipt">
              <div className="bento-receipt-row">
                <span>Trading cost risk</span>
                <strong>
                  {!warning && valid(r.liquidity_probability) ? probability(r.liquidity_probability) : '—'}
                  {!warning && c !== null ? ` · ${costs[c]}` : ''}
                </strong>
              </div>
              <div className="bento-receipt-row">
                <span>
                  High delivery probability <InfoPopover term="settlement_delivery_probability" />
                </span>
                <strong>
                  {valid(r.settlement_delivery_probability) ? probability(r.settlement_delivery_probability) : '—'}
                </strong>
              </div>
              <div className="bento-receipt-row">
                <span>Model rank</span>
                <strong>
                  {warning ? 'Under review' : `#${r.rank} (${groups[r.quintile - 1]})`}
                </strong>
              </div>
              <div className="bento-receipt-row">
                <span>Market sensitivity (60-Day Beta)</span>
                <strong>{valid(b60) ? `${b60.toFixed(2)}× · ${betaRegime}` : '—'}</strong>
              </div>
              <div className="bento-receipt-row">
                <span>Latest turnover</span>
                <strong>{valid(r.turnover_value) ? (traded(r.turnover_value) ?? '—').replace(' Cr', ' Crore') : '—'}</strong>
              </div>
            </div>
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)', padding: '0 6px' }}>
              {compare} <Link href="/track-record">Forward validation →</Link>
            </div>
          </div>
        </aside>
      </div>
    </div>
  )
}
