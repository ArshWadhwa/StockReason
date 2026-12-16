import { useMemo, useState } from 'react'
import { WatchlistHeading } from './WatchlistHeading'
import type { WatchlistEntry } from './useWatchlistData'
import { computeCorrelationMatrix, watchedRisk, type WatchlistAnalyticsItem } from './watchlistMetrics'
import type { PortfolioExposure } from '../portfolioExposure'
import { fixed, pct, traded, valid } from '../format'

type Props = {
  entries: WatchlistEntry[]
  exposure: PortfolioExposure
  onSelectSymbol: (symbol: string) => void
}

function corrBg(c: number | null): { bg: string; fg: string } {
  if (c === null) return { bg: 'var(--wl-surface-subtle)', fg: 'var(--wl-ink-muted)' }
  if (c >= 0.7) return { bg: '#116944', fg: '#ffffff' }
  if (c >= 0.35) return { bg: '#6ec49b', fg: '#0d3b26' }
  if (c > -0.35) return { bg: 'var(--wl-surface-subtle)', fg: 'var(--wl-ink)' }
  if (c > -0.7) return { bg: '#f4b5ae', fg: '#5a1610' }
  return { bg: '#b42318', fg: '#ffffff' }
}

export function RiskAnalysisWorkspace({ entries, exposure, onSelectSymbol }: Props) {
  const [corrLookback, setCorrLookback] = useState<60 | 126 | 252>(126)
  const [selectedPair, setSelectedPair] = useState<[number, number] | null>(null)
  const [ownershipMode, setOwnershipMode] = useState<'composition' | 'changes'>('composition')
  const [activitySort, setActivitySort] = useState<'delivery' | 'volume' | 'turnover'>('volume')

  const analyticsItems = useMemo(
    () => entries.map((e) => e.analytics).filter((a): a is WatchlistAnalyticsItem => Boolean(a)),
    [entries],
  )

  // Widget 10 Correlation
  const corrResult = useMemo(
    () => computeCorrelationMatrix(analyticsItems.slice(0, 30), corrLookback),
    [analyticsItems, corrLookback],
  )

  // Widget 12 Beta scale
  const betas = useMemo(
    () =>
      entries
        .map((e) => ({ symbol: e.holding.symbol, beta: e.analytics?.beta_60 ?? null, warning: Boolean(e.row?.volatility_warning) }))
        .sort((a, b) => (b.beta ?? -99) - (a.beta ?? -99)),
    [entries],
  )
  const betaMin = useMemo(() => Math.min(0, ...betas.map((b) => b.beta ?? 0)), [betas])
  const betaMax = useMemo(() => Math.max(2, ...betas.map((b) => b.beta ?? 1)), [betas])

  // Weighted historical beta for sized positions
  const weightedBeta = useMemo(() => {
    if (exposure.sizedCount === 0) return null
    let wSum = 0
    let bSum = 0
    for (const pos of exposure.positions) {
      const a = entries.find((e) => e.holding.symbol === pos.symbol)?.analytics
      if (a && !a.volatility_warning && valid(a.beta_60)) {
        wSum += pos.value
        bSum += pos.value * a.beta_60
      }
    }
    return wSum > 0 ? { value: bSum / wSum, coveragePct: (wSum / exposure.totalValue) * 100 } : null
  }, [exposure, entries])

  const activityRows = useMemo(() => entries.map((entry) => ({
    symbol: entry.holding.symbol,
    delivery: entry.row?.delivery_pct ?? entry.analytics?.ranked_summary.delivery_pct,
    turnover: entry.row?.turnover_value ?? entry.analytics?.ranked_summary.turnover_value,
    volume: entry.row?.volume_ratio ?? entry.analytics?.extras.vol_ratio_20d,
    risk: watchedRisk(entry.row, entry.analytics),
  })).sort((a, b) => {
    const av = a[activitySort]
    const bv = b[activitySort]
    return (valid(bv) ? bv : -1) - (valid(av) ? av : -1)
  }), [entries, activitySort])

  return (
    <div className="wl-bento wl-bento--even">
      {/* Widget 10 — Stock Correlation Heatmap (6 cols) */}
      <article className="wl-card wl-col-6" aria-label="Stock Correlation">
        <WatchlistHeading
          line1="STOCK"
          line2="CORRELATION"
          right={
            <div className="wl-seg" role="tablist" aria-label="Correlation lookback">
              {([60, 126, 252] as const).map((lb) => (
                <button key={lb} type="button" role="tab" aria-selected={corrLookback === lb} onClick={() => setCorrLookback(lb)}>
                  {lb}D
                </button>
              ))}
            </div>
          }
        />
        {corrResult.symbols.length < 2 ? (
          <div className="wl-meta-note">Need at least 2 non-quarantined stocks with price history to compute Pearson correlations.</div>
        ) : (
          <>
            <div className="wl-table-wrap">
              <table className="wl-matrix-table" style={{ fontSize: 11 }}>
                <thead>
                  <tr>
                    <th />
                    {corrResult.symbols.map((s) => (
                      <th key={s} style={{ padding: '4px', fontSize: 10.5 }}>{s}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {corrResult.symbols.map((rowSym, i) => (
                    <tr key={rowSym}>
                      <th style={{ textAlign: 'left', padding: '4px 6px', fontSize: 10.5 }}>{rowSym}</th>
                      {corrResult.symbols.map((colSym, j) => {
                        const cell = corrResult.matrix[i][j]
                        const { bg, fg } = corrBg(cell.corr)
                        const isSel = selectedPair?.[0] === i && selectedPair?.[1] === j
                        return (
                          <td key={colSym}>
                            <button
                              type="button"
                              className={`wl-matrix-cell wl-num ${isSel ? 'is-selected' : ''}`}
                              style={{ width: '100%', padding: '6px 4px', background: bg, color: fg, fontSize: 11 }}
                              onClick={() => setSelectedPair([i, j])}
                            >
                              {cell.corr !== null ? cell.corr.toFixed(2) : '—'}
                            </button>
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {selectedPair && corrResult.matrix[selectedPair[0]]?.[selectedPair[1]] && (
              <div style={{ padding: '10px 12px', borderRadius: 10, background: 'var(--wl-surface-subtle)', fontSize: 12.5 }}>
                {(() => {
                  const [i, j] = selectedPair
                  const cell = corrResult.matrix[i][j]
                  return (
                    <span className="wl-num">
                      <strong>{corrResult.symbols[i]} × {corrResult.symbols[j]}:</strong>{' '}
                      {cell.corr !== null ? `r = ${cell.corr.toFixed(3)}` : 'Unavailable (insufficient overlapping sessions or zero variance)'} ·{' '}
                      {cell.n} overlapping sessions ({cell.startDate ?? '—'} → {cell.endDate ?? '—'})
                    </span>
                  )
                })()}
              </div>
            )}
            <span className="wl-meta-note">
              Pearson correlation of daily adjusted-price returns (min. 30 overlapping sessions). Historical correlation is not guaranteed future dependence.
            </span>
          </>
        )}
      </article>

      {/* Widget 12 — Market Sensitivity (6 cols) */}
      <article className="wl-card wl-col-6" aria-label="Market Sensitivity">
        <WatchlistHeading
          line1="MARKET"
          line2="SENSITIVITY"
          right={
            weightedBeta ? (
              <span className="wl-pill wl-num">
                Sized Beta 60D: {fixed(weightedBeta.value, 2)}× ({weightedBeta.coveragePct.toFixed(0)}% cov.)
              </span>
            ) : (
              <span className="wl-meta-note">60-session historical beta vs NIFTY 50</span>
            )
          }
        />
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {betas.map((b) => {
            const span = betaMax - betaMin || 1
            const refLeft = ((1 - betaMin) / span) * 100
            const posLeft = b.beta !== null ? ((b.beta - betaMin) / span) * 100 : null
            return (
              <button
                key={b.symbol}
                type="button"
                onClick={() => onSelectSymbol(b.symbol)}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '84px 1fr 64px',
                  gap: 10,
                  alignItems: 'center',
                  background: 'none',
                  border: 'none',
                  padding: '3px 0',
                  cursor: 'pointer',
                  color: 'var(--wl-ink)',
                  textAlign: 'left',
                }}
              >
                <strong style={{ fontSize: 12.5 }}>{b.symbol}</strong>
                <div style={{ position: 'relative', height: 14, background: 'var(--wl-surface-subtle)', borderRadius: 999 }}>
                  <div style={{ position: 'absolute', left: `${refLeft}%`, top: 0, bottom: 0, width: 2, background: 'var(--wl-border-strong)' }} title="Beta 1.0" />
                  {posLeft !== null && !b.warning && (
                    <div
                      style={{
                        position: 'absolute',
                        left: `${Math.max(2, Math.min(98, posLeft))}%`,
                        top: '50%',
                        transform: 'translate(-50%, -50%)',
                        width: 10,
                        height: 10,
                        borderRadius: '50%',
                        background: b.beta! > 1.2 ? 'var(--wl-warn)' : 'var(--wl-ink)',
                      }}
                    />
                  )}
                </div>
                <span className="wl-num" style={{ fontSize: 12.5, textAlign: 'right' }}>
                  {b.beta !== null && !b.warning ? `${fixed(b.beta, 2)}×` : '—'}
                </span>
              </button>
            )
          })}
        </div>
        <span className="wl-meta-note">Vertical reference line at 1.0×. Historical 60-session beta is shown as a descriptive statistic.</span>
      </article>

      {/* Widget 13 — Delivery & Trading Activity (12 cols) */}
      <article className="wl-card wl-col-12" aria-label="Delivery and Trading Activity">
        <WatchlistHeading
          line1="DELIVERY & TRADING"
          line2="ACTIVITY"
          right={
            <div className="wl-seg" role="tablist" aria-label="Sort activity">
              <button type="button" role="tab" aria-selected={activitySort === 'volume'} onClick={() => setActivitySort('volume')}>
                Vol. Ratio
              </button>
              <button type="button" role="tab" aria-selected={activitySort === 'delivery'} onClick={() => setActivitySort('delivery')}>
                Delivery %
              </button>
              <button type="button" role="tab" aria-selected={activitySort === 'turnover'} onClick={() => setActivitySort('turnover')}>
                Traded ₹
              </button>
            </div>
          }
        />
        <div className="wl-table-wrap">
          <table className="wl-table" style={{ fontSize: 12.5 }}>
            <thead>
              <tr>
                <th>Stock</th>
                <th className="wl-num-col">Obs. Delivery</th>
                <th className="wl-num-col">High-Deliv. Prob.</th>
                <th className="wl-num-col">Vol. Ratio</th>
                <th className="wl-num-col">Traded Value</th>
              </tr>
            </thead>
            <tbody>
              {activityRows.map(({ symbol, delivery, volume, turnover, risk }) => (
                <tr key={symbol} onClick={() => onSelectSymbol(symbol)}>
                  <td><strong>{symbol}</strong></td>
                  <td className="wl-num-col wl-num">{valid(delivery) ? `${fixed(delivery, 1)}%` : '—'}</td>
                  <td className="wl-num-col wl-num">{!risk.volatility_warning ? pct(risk.settlement_delivery_probability) : 'Withheld'}</td>
                  <td className="wl-num-col wl-num">{valid(volume) ? `${fixed(volume, 2)}×` : '—'}</td>
                  <td className="wl-num-col wl-num">{traded(turnover) ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <span className="wl-meta-note">Observed settlement delivery share and 21-session high-delivery model probability are reported separately.</span>
      </article>

      {/* Widget 15 — Ownership Composition & Changes (6 cols) */}
      {(() => {
        const hasOwnership = entries.some(({ analytics }) => {
          const o = analytics?.ownership
          return valid(o?.promoter_pct) || valid(o?.fii_pct) || valid(o?.dii_pct) || valid(o?.other_pct)
        })
        return (
          <article className="wl-card wl-card--mint wl-col-12" aria-label="Ownership Composition">
            <WatchlistHeading
              line1="OWNERSHIP"
              line2="COMPOSITION"
              right={
                <div className="wl-seg" role="tablist" aria-label="Ownership mode">
                  <button type="button" role="tab" disabled={!hasOwnership} aria-selected={ownershipMode === 'composition'} onClick={() => setOwnershipMode('composition')}>
                    Composition
                  </button>
                  <button type="button" role="tab" disabled={!hasOwnership} aria-selected={ownershipMode === 'changes'} onClick={() => setOwnershipMode('changes')}>
                    QoQ Changes
                  </button>
                </div>
              }
            />
            {!hasOwnership ? (
              <div style={{ padding: '14px 16px', borderRadius: 12, background: 'var(--wl-surface)' }}>
                <span className="wl-meta-note">Ownership filing data is currently unavailable for these stocks.</span>
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {entries.map((e) => {
                  const sym = e.holding.symbol
                  const o = e.analytics?.ownership
                  if (!o) return null
                  if (ownershipMode === 'composition') {
                    const segs = [
                      { label: 'Promoter', val: o.promoter_pct, color: '#1e3a8a' },
                      { label: 'FII', val: o.fii_pct, color: '#0f766e' },
                      { label: 'DII', val: o.dii_pct, color: '#d97706' },
                      { label: 'Public/Other', val: o.other_pct, color: '#6b7280' },
                    ]
                    const hasAny = segs.some((s) => valid(s.val))
                    return (
                      <div key={sym} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                          <strong>{sym}</strong>
                          <span className="wl-meta-note wl-num">
                            {hasAny
                              ? `Prom ${valid(o.promoter_pct) ? `${o.promoter_pct!.toFixed(1)}%` : '—'} · FII ${valid(o.fii_pct) ? `${o.fii_pct!.toFixed(1)}%` : '—'} · DII ${valid(o.dii_pct) ? `${o.dii_pct!.toFixed(1)}%` : '—'}`
                              : 'Filing unavailable'}
                          </span>
                        </div>
                        <div style={{ display: 'flex', height: 10, borderRadius: 999, overflow: 'hidden', background: 'rgba(17,19,24,0.08)' }}>
                          {segs.map((s) =>
                            valid(s.val) && s.val! > 0 ? (
                              <div key={s.label} style={{ width: `${Math.min(100, s.val!)}%`, background: s.color }} title={`${s.label}: ${s.val!.toFixed(1)}%`} />
                            ) : null,
                          )}
                        </div>
                      </div>
                    )
                  }
                  return (
                    <div key={sym} style={{ display: 'grid', gridTemplateColumns: '84px 1fr 1fr 1fr', gap: 8, fontSize: 12 }} className="wl-num">
                      <strong>{sym}</strong>
                      <span>Prom: {valid(o.promoter_change_qoq) ? `${o.promoter_change_qoq! >= 0 ? '+' : ''}${o.promoter_change_qoq!.toFixed(2)} pp` : '—'}</span>
                      <span>FII: {valid(o.fii_change_qoq) ? `${o.fii_change_qoq! >= 0 ? '+' : ''}${o.fii_change_qoq!.toFixed(2)} pp` : '—'}</span>
                      <span>DII: {valid(o.dii_change_qoq) ? `${o.dii_change_qoq! >= 0 ? '+' : ''}${o.dii_change_qoq!.toFixed(2)} pp` : '—'}</span>
                    </div>
                  )
                })}
              </div>
            )}
            <span className="wl-meta-note">Incomplete filings are never forced to sum to 100%. Holding changes reflect quarterly filings, not recent market trades.</span>
          </article>
        )
      })()}

    </div>
  )
}
