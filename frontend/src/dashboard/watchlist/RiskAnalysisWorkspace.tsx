import { useMemo, useState } from 'react'
import { WatchlistHeading } from './WatchlistHeading'
import type { WatchlistEntry } from './useWatchlistData'
import { computeCorrelationMatrix, type WatchlistAnalyticsItem } from './watchlistMetrics'
import type { PortfolioExposure } from '../portfolioExposure'
import { dailyMove, fixed, pct, signed, traded, valid } from '../format'

type Props = {
  entries: WatchlistEntry[]
  exposure: PortfolioExposure
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
}

type MatrixCellInfo = {
  symbol: string
  label: string
  valueText: string
  definition: string
  horizon: string
  status: string
  baseline: string
}

function corrBg(c: number | null): { bg: string; fg: string } {
  if (c === null) return { bg: 'var(--wl-surface-subtle)', fg: 'var(--wl-ink-muted)' }
  if (c >= 0.7) return { bg: '#116944', fg: '#ffffff' }
  if (c >= 0.35) return { bg: '#6ec49b', fg: '#0d3b26' }
  if (c > -0.35) return { bg: 'var(--wl-surface-subtle)', fg: 'var(--wl-ink)' }
  if (c > -0.7) return { bg: '#f4b5ae', fg: '#5a1610' }
  return { bg: '#b42318', fg: '#ffffff' }
}

export function RiskAnalysisWorkspace({ entries, exposure, selectedSymbol, onSelectSymbol }: Props) {
  const [matrixMode, setMatrixMode] = useState<'primary' | 'research'>('primary')
  const [inspectedCell, setInspectedCell] = useState<MatrixCellInfo | null>(null)
  const [butterflySort, setButterflySort] = useState<'rms' | 'downside'>('rms')
  const [corrLookback, setCorrLookback] = useState<60 | 126 | 252>(126)
  const [selectedPair, setSelectedPair] = useState<[number, number] | null>(null)
  const [agreementMode, setAgreementMode] = useState<'volatility' | 'liquidity'>('volatility')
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

  // Widget 09 Butterfly sorted rows
  const butterflyRows = useMemo(() => {
    return [...entries].sort((a, b) => {
      const av = butterflySort === 'rms' ? a.row?.daily_rms_return ?? -1 : Math.abs(a.row?.raw_return_floor ?? 0)
      const bv = butterflySort === 'rms' ? b.row?.daily_rms_return ?? -1 : Math.abs(b.row?.raw_return_floor ?? 0)
      return bv - av
    })
  }, [entries, butterflySort])

  const maxRms = useMemo(
    () => Math.max(0.01, ...entries.map((e) => (e.row && !e.row.volatility_warning && valid(e.row.daily_rms_return) ? e.row.daily_rms_return : 0))),
    [entries],
  )
  const maxDownsideMag = useMemo(
    () => Math.max(0.05, ...entries.map((e) => (e.row && !e.row.volatility_warning && valid(e.row.raw_return_floor) ? Math.abs(e.row.raw_return_floor) : 0))),
    [entries],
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

  // Widget 14 Activity sorted
  const activityRows = useMemo(() => {
    return [...entries].sort((a, b) => {
      if (activitySort === 'delivery') return (b.row?.delivery_pct ?? -1) - (a.row?.delivery_pct ?? -1)
      if (activitySort === 'turnover') return (b.row?.turnover_value ?? -1) - (a.row?.turnover_value ?? -1)
      return (b.row?.volume_ratio ?? -1) - (a.row?.volume_ratio ?? -1)
    })
  }, [entries, activitySort])

  return (
    <div className="wl-bento wl-bento--even">
      {/* Widget 08 — Personal Risk Matrix (12 cols) */}
      <article className="wl-card wl-col-12" aria-label="Personal Risk Matrix">
        <WatchlistHeading
          line1="PERSONAL RISK"
          line2="MATRIX"
          right={
            <div className="wl-seg" role="tablist" aria-label="Risk matrix mode">
              <button type="button" role="tab" aria-selected={matrixMode === 'primary'} onClick={() => setMatrixMode('primary')}>
                Primary Engines
              </button>
              <button type="button" role="tab" aria-selected={matrixMode === 'research'} onClick={() => setMatrixMode('research')}>
                Challengers &amp; Experimental
              </button>
            </div>
          }
        />
        <div className="wl-table-wrap">
          <table className="wl-matrix-table">
            <thead>
              <tr>
                <th style={{ textAlign: 'left', padding: '6px 8px' }}>Stock</th>
                {matrixMode === 'primary' ? (
                  <>
                    <th>Daily Variability (RMS)</th>
                    <th>21D Downside (10th pct)</th>
                    <th>Trading-Impact Prob.</th>
                    <th>High-Delivery Prob. (Neutral)</th>
                  </>
                ) : (
                  <>
                    <th>Huber Range Vol.</th>
                    <th>Yang–Zhang Vol.</th>
                    <th>Liquidity Challenger</th>
                    <th>1D Gap (Exp.)</th>
                    <th>21D Gap Regime (Exp.)</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {entries.map((e) => {
                const sym = e.holding.symbol
                const r = e.row
                const m = e.analytics?.modules
                const w = Boolean(r?.volatility_warning)
                const cells: MatrixCellInfo[] =
                  matrixMode === 'primary'
                    ? [
                        {
                          symbol: sym,
                          label: 'Expected Daily Variability',
                          valueText: !w ? dailyMove(r?.daily_rms_return) ?? '—' : 'Withheld',
                          definition: 'Predicted 21-session root-mean-square daily return magnitude.',
                          horizon: '21 sessions',
                          status: w ? 'Quarantined' : 'Primary production',
                          baseline: m?.pairwise_risk_ranking?.baselines?.vol60 != null ? `60d vol: ±${(m.pairwise_risk_ranking.baselines.vol60 * 100).toFixed(2)}%` : '—',
                        },
                        {
                          symbol: sym,
                          label: '21-Session Downside Quantile',
                          valueText: !w && valid(r?.raw_return_floor) ? signed(r!.raw_return_floor!) : 'Withheld',
                          definition: 'Estimated 10th-percentile 21-session return outcome.',
                          horizon: '21 sessions',
                          status: w ? 'Quarantined' : 'Primary production',
                          baseline: m?.raw_downside_floor?.baselines?.vol60_normal != null ? `Normal baseline: ${(m.raw_downside_floor.baselines.vol60_normal * 100).toFixed(2)}%` : '—',
                        },
                        {
                          symbol: sym,
                          label: 'Trading-Impact Probability',
                          valueText: !w && valid(r?.liquidity_probability) ? pct(r!.liquidity_probability!) : 'Withheld',
                          definition: 'Probability of elevated Amihud illiquidity regime (<30% Low, 30–60% Watch, >60% High).',
                          horizon: '21 sessions',
                          status: w ? 'Quarantined' : 'Primary production',
                          baseline: m?.liquidity_regime?.baselines?.calibrated_persistence != null ? `Calib. persist.: ${(m.liquidity_regime.baselines.calibrated_persistence * 100).toFixed(1)}%` : '—',
                        },
                        {
                          symbol: sym,
                          label: 'Predicted High-Delivery Prob.',
                          valueText: !w && valid(r?.settlement_delivery_probability) ? pct(r!.settlement_delivery_probability!) : 'Withheld',
                          definition: 'Probability of above-threshold settlement delivery share (informational, not directional).',
                          horizon: '21 sessions',
                          status: w ? 'Quarantined' : 'Primary production',
                          baseline: m?.delivery_churn?.baselines?.persistence != null ? `Persistence: ${(m.delivery_churn.baselines.persistence * 100).toFixed(1)}%` : '—',
                        },
                      ]
                    : [
                        {
                          symbol: sym,
                          label: 'Huber Range Challenger',
                          valueText: !w ? dailyMove(m?.volatility_huber_range?.prediction) ?? '—' : 'Withheld',
                          definition: 'Range-based robust volatility challenger.',
                          horizon: '21 sessions',
                          status: m?.volatility_huber_range?.status ?? 'unavailable',
                          baseline: m?.volatility_huber_range?.baselines?.vol60 != null ? `60d vol: ±${(m.volatility_huber_range.baselines.vol60 * 100).toFixed(2)}%` : '—',
                        },
                        {
                          symbol: sym,
                          label: 'Yang–Zhang Challenger',
                          valueText: !w ? dailyMove(m?.volatility_yz?.prediction) ?? '—' : 'Withheld',
                          definition: 'OHLC Yang–Zhang volatility challenger.',
                          horizon: '21 sessions',
                          status: m?.volatility_yz?.status ?? 'unavailable',
                          baseline: m?.volatility_yz?.baselines?.yang_zhang_persistence != null ? `YZ persist.: ±${(m.volatility_yz.baselines.yang_zhang_persistence * 100).toFixed(2)}%` : '—',
                        },
                        {
                          symbol: sym,
                          label: 'Liquidity Challenger',
                          valueText: !w && valid(m?.liquidity_challenger?.prediction) ? pct(m!.liquidity_challenger!.prediction!) : 'Withheld',
                          definition: 'Alternative liquidity regime probability model.',
                          horizon: '21 sessions',
                          status: m?.liquidity_challenger?.status ?? 'unavailable',
                          baseline: m?.liquidity_challenger?.baselines?.control != null ? `Primary: ${(m.liquidity_challenger.baselines.control * 100).toFixed(1)}%` : '—',
                        },
                        {
                          symbol: sym,
                          label: 'Next-Session Gap Prob.',
                          valueText: !w && valid(m?.gap_1d?.prediction) ? pct(m!.gap_1d!.prediction!) : 'Withheld',
                          definition: 'Experimental probability of a ≥2% overnight gap-down next session.',
                          horizon: '1 session',
                          status: 'Experimental',
                          baseline: m?.gap_1d?.baselines?.calibrated_persistence != null ? `Calib. persist.: ${(m.gap_1d.baselines.calibrated_persistence * 100).toFixed(1)}%` : '—',
                        },
                        {
                          symbol: sym,
                          label: '21-Session Gap Regime Prob.',
                          valueText: !w && valid(m?.gap_21d?.prediction) ? pct(m!.gap_21d!.prediction!) : 'Withheld',
                          definition: 'Experimental probability of entering an elevated 21-session gap regime.',
                          horizon: '21 sessions',
                          status: 'Experimental',
                          baseline: m?.gap_21d?.baselines?.calibrated_persistence != null ? `Calib. persist.: ${(m.gap_21d.baselines.calibrated_persistence * 100).toFixed(1)}%` : '—',
                        },
                      ]

                return (
                  <tr key={sym}>
                    <td style={{ padding: '4px 8px' }}>
                      <button
                        type="button"
                        onClick={() => onSelectSymbol(sym)}
                        style={{
                          background: 'none',
                          border: 'none',
                          padding: 0,
                          fontWeight: 700,
                          color: 'var(--wl-ink)',
                          cursor: 'pointer',
                          textDecoration: selectedSymbol === sym ? 'underline' : 'none',
                        }}
                      >
                        {sym}
                      </button>
                    </td>
                    {cells.map((cell, idx) => {
                      const isNeutralCol = matrixMode === 'primary' && idx === 3
                      let bg = 'var(--wl-surface-subtle)'
                      let fg = 'var(--wl-ink)'
                      if (!w && matrixMode === 'primary') {
                        if (idx === 0 && valid(r?.volatility_percentile)) {
                          bg = r!.volatility_percentile! >= 75 ? 'var(--wl-neg-bg)' : r!.volatility_percentile! <= 33 ? 'var(--wl-pos-bg)' : 'var(--wl-surface-subtle)'
                          fg = r!.volatility_percentile! >= 75 ? 'var(--wl-neg)' : r!.volatility_percentile! <= 33 ? 'var(--wl-pos)' : 'var(--wl-ink)'
                        } else if (idx === 1 && valid(r?.raw_return_floor)) {
                          bg = r!.raw_return_floor! <= -0.15 ? 'var(--wl-neg-bg)' : r!.raw_return_floor! > -0.08 ? 'var(--wl-pos-bg)' : 'var(--wl-surface-subtle)'
                          fg = r!.raw_return_floor! <= -0.15 ? 'var(--wl-neg)' : r!.raw_return_floor! > -0.08 ? 'var(--wl-pos)' : 'var(--wl-ink)'
                        } else if (idx === 2 && valid(r?.liquidity_probability)) {
                          bg = r!.liquidity_probability! > 0.6 ? 'var(--wl-neg-bg)' : r!.liquidity_probability! < 0.3 ? 'var(--wl-pos-bg)' : 'var(--wl-warn-bg)'
                          fg = r!.liquidity_probability! > 0.6 ? 'var(--wl-neg)' : r!.liquidity_probability! < 0.3 ? 'var(--wl-pos)' : 'var(--wl-warn)'
                        } else if (isNeutralCol) {
                          bg = 'var(--wl-blue)'
                          fg = 'var(--wl-ink)'
                        }
                      }
                      return (
                        <td key={idx}>
                          <button
                            type="button"
                            className={`wl-matrix-cell wl-num ${inspectedCell?.symbol === sym && inspectedCell?.label === cell.label ? 'is-selected' : ''}`}
                            style={{ width: '100%', background: bg, color: fg }}
                            onClick={() => {
                              onSelectSymbol(sym)
                              setInspectedCell(cell)
                            }}
                          >
                            {cell.valueText}
                          </button>
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {inspectedCell && (
          <div style={{ padding: '10px 14px', borderRadius: 12, background: 'var(--wl-surface-subtle)', fontSize: 12.5, display: 'flex', flexWrap: 'wrap', gap: 14, justifyContent: 'space-between' }}>
            <div>
              <strong>{inspectedCell.symbol} · {inspectedCell.label}:</strong> {inspectedCell.definition}
            </div>
            <div className="wl-num" style={{ display: 'flex', gap: 12 }}>
              <span>Horizon: <strong>{inspectedCell.horizon}</strong></span>
              <span>Status: <strong>{inspectedCell.status}</strong></span>
              <span>Baseline: <strong>{inspectedCell.baseline}</strong></span>
            </div>
          </div>
        )}
      </article>

      {/* Widget 09 — Butterfly Risk Comparison (6 cols) */}
      <article className="wl-card wl-card--lavender wl-col-6" aria-label="Personal Risk Comparison">
        <WatchlistHeading
          line1="PERSONAL RISK"
          line2="COMPARISON"
          right={
            <div className="wl-seg" role="tablist" aria-label="Sort butterfly chart">
              <button type="button" role="tab" aria-selected={butterflySort === 'rms'} onClick={() => setButterflySort('rms')}>
                Sort: Daily RMS
              </button>
              <button type="button" role="tab" aria-selected={butterflySort === 'downside'} onClick={() => setButterflySort('downside')}>
                Sort: 21D Downside
              </button>
            </div>
          }
        />
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 86px 1fr', fontSize: 11.5, fontWeight: 700, color: 'var(--wl-ink-muted)', textTransform: 'uppercase' }}>
          <span style={{ textAlign: 'right', paddingRight: 8 }}>← 21D Downside (10th pct)</span>
          <span style={{ textAlign: 'center' }}>Stock</span>
          <span style={{ paddingLeft: 8 }}>Daily Variability (RMS) →</span>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {butterflyRows.map((e) => {
            const sym = e.holding.symbol
            const r = e.row
            const w = Boolean(r?.volatility_warning)
            const floor = !w && valid(r?.raw_return_floor) ? r!.raw_return_floor! : null
            const rms = !w && valid(r?.daily_rms_return) ? r!.daily_rms_return! : null
            const leftPct = floor !== null ? Math.min(100, (Math.abs(floor) / maxDownsideMag) * 100) : 0
            const rightPct = rms !== null ? Math.min(100, (rms / maxRms) * 100) : 0
            return (
              <button
                key={sym}
                type="button"
                onClick={() => onSelectSymbol(sym)}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '1fr 86px 1fr',
                  alignItems: 'center',
                  gap: 6,
                  background: selectedSymbol === sym ? 'var(--wl-surface)' : 'transparent',
                  border: selectedSymbol === sym ? '1px solid var(--wl-ink)' : '1px solid transparent',
                  borderRadius: 8,
                  padding: '4px 6px',
                  cursor: 'pointer',
                  color: 'var(--wl-ink)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 6 }}>
                  <span className="wl-num" style={{ fontSize: 11.5 }}>{floor !== null ? signed(floor) : '—'}</span>
                  <div style={{ width: '58%', height: 10, background: 'rgba(17,19,24,0.08)', borderRadius: 4, display: 'flex', justifyContent: 'flex-end', overflow: 'hidden' }}>
                    <div style={{ width: `${leftPct}%`, height: '100%', background: floor !== null && floor >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)' }} />
                  </div>
                </div>
                <strong style={{ textAlign: 'center', fontSize: 12 }}>{sym}</strong>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <div style={{ width: '58%', height: 10, background: 'rgba(17,19,24,0.08)', borderRadius: 4, overflow: 'hidden' }}>
                    <div style={{ width: `${rightPct}%`, height: '100%', background: 'var(--wl-ink)' }} />
                  </div>
                  <span className="wl-num" style={{ fontSize: 11.5 }}>{rms !== null ? dailyMove(rms) : '—'}</span>
                </div>
              </button>
            )
          })}
        </div>
        <span className="wl-meta-note">Independent horizontal scales: left shows 21-session 10th-percentile return, right shows daily RMS variability.</span>
      </article>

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

      {/* Widget 11 — Model Agreement (6 cols) */}
      <article className="wl-card wl-card--blue wl-col-6" aria-label="Model Agreement">
        <WatchlistHeading
          line1="MODEL"
          line2="AGREEMENT"
          right={
            <div className="wl-seg" role="tablist" aria-label="Model agreement domain">
              <button type="button" role="tab" aria-selected={agreementMode === 'volatility'} onClick={() => setAgreementMode('volatility')}>
                Volatility
              </button>
              <button type="button" role="tab" aria-selected={agreementMode === 'liquidity'} onClick={() => setAgreementMode('liquidity')}>
                Liquidity
              </button>
            </div>
          }
        />
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {entries.map((e) => {
            const sym = e.holding.symbol
            const a = e.analytics
            const w = Boolean(e.row?.volatility_warning)
            if (agreementMode === 'volatility') {
              const p1 = !w ? a?.modules?.pairwise_risk_ranking?.prediction : null
              const p2 = !w ? a?.modules?.volatility_huber_range?.prediction : null
              const p3 = !w ? a?.modules?.volatility_yz?.prediction : null
              const base = !w ? a?.modules?.pairwise_risk_ranking?.baselines?.vol60 : null
              const ag = a?.agreement?.volatility
              return (
                <div key={sym} style={{ display: 'grid', gridTemplateColumns: '84px 1fr auto', gap: 10, alignItems: 'center', fontSize: 12.5 }}>
                  <strong>{sym}</strong>
                  <div className="wl-num" style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                    <span>Primary: <strong>{dailyMove(p1) ?? '—'}</strong></span>
                    <span>Huber: <strong>{dailyMove(p2) ?? '—'}</strong></span>
                    <span>YZ: <strong>{dailyMove(p3) ?? '—'}</strong></span>
                    <span className="wl-meta-note">Baseline 60d: {dailyMove(base) ?? '—'}</span>
                  </div>
                  <span className={`wl-pill wl-num ${ag?.level === 'divergent' ? 'wl-pill--warn' : ''}`}>
                    {ag ? `${ag.level} (${(ag.spread * 100).toFixed(2)} pp)` : '—'}
                  </span>
                </div>
              )
            }
            const l1 = !w ? a?.modules?.liquidity_regime?.prediction : null
            const l2 = !w ? a?.modules?.liquidity_challenger?.prediction : null
            const lBase = !w ? a?.modules?.liquidity_regime?.baselines?.calibrated_persistence : null
            const agL = a?.agreement?.liquidity
            return (
              <div key={sym} style={{ display: 'grid', gridTemplateColumns: '84px 1fr auto', gap: 10, alignItems: 'center', fontSize: 12.5 }}>
                <strong>{sym}</strong>
                <div className="wl-num" style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  <span>Primary: <strong>{valid(l1) ? pct(l1!) : '—'}</strong></span>
                  <span>Challenger: <strong>{valid(l2) ? pct(l2!) : '—'}</strong></span>
                  <span className="wl-meta-note">Calib. persist.: {valid(lBase) ? pct(lBase!) : '—'}</span>
                </div>
                <span className={`wl-pill wl-num ${agL?.level === 'divergent' ? 'wl-pill--warn' : ''}`}>
                  {agL ? `${agL.level} (${(agL.spread * 100).toFixed(1)} pp)` : '—'}
                </span>
              </div>
            )
          })}
        </div>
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
        <span className="wl-meta-note">Vertical reference line at 1.0×. Beta forecast modules are deferred; only historical 60-session beta is shown.</span>
      </article>

      {/* Widget 13 — Overnight Gap Risk (6 cols) */}
      <article className="wl-card wl-card--peach wl-col-6" aria-label="Overnight Gap Risk">
        <WatchlistHeading
          line1="OVERNIGHT"
          line2="GAP RISK"
          right={<span className="wl-pill wl-pill--warn">Experimental</span>}
        />
        <div className="wl-table-wrap">
          <table className="wl-table" style={{ fontSize: 12.5 }}>
            <thead>
              <tr>
                <th>Stock</th>
                <th className="wl-num-col">1D Gap Prob.</th>
                <th className="wl-num-col">21D Gap Regime</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e) => {
                const sym = e.holding.symbol
                const w = Boolean(e.row?.volatility_warning)
                const g1 = !w ? e.analytics?.modules?.gap_1d?.prediction : null
                const g21 = !w ? e.analytics?.modules?.gap_21d?.prediction : null
                return (
                  <tr key={sym} onClick={() => onSelectSymbol(sym)}>
                    <td><strong>{sym}</strong></td>
                    <td className="wl-num-col wl-num">{valid(g1) ? pct(g1!) : '—'}</td>
                    <td className="wl-num-col wl-num">{valid(g21) ? pct(g21!) : '—'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <span className="wl-meta-note">1D Gap = next-session ≥2% gap-down probability. 21D Gap Regime = 21-session elevated gap regime probability.</span>
      </article>

      {/* Widget 14 — Delivery & Trading Activity (6 cols) */}
      <article className="wl-card wl-col-6" aria-label="Delivery and Trading Activity">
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
              {activityRows.map((e) => {
                const sym = e.holding.symbol
                const r = e.row
                const w = Boolean(r?.volatility_warning)
                return (
                  <tr key={sym} onClick={() => onSelectSymbol(sym)}>
                    <td><strong>{sym}</strong></td>
                    <td className="wl-num-col wl-num">{valid(r?.delivery_pct) ? `${fixed(r!.delivery_pct!, 1)}%` : '—'}</td>
                    <td className="wl-num-col wl-num">{!w && valid(r?.settlement_delivery_probability) ? pct(r!.settlement_delivery_probability!) : '—'}</td>
                    <td className="wl-num-col wl-num">{valid(r?.volume_ratio) ? `${fixed(r!.volume_ratio!, 2)}×` : '—'}</td>
                    <td className="wl-num-col wl-num">{traded(r?.turnover_value) ?? '—'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <span className="wl-meta-note">Observed settlement delivery share and 21-session high-delivery model probability are reported separately.</span>
      </article>

      {/* Widget 15 — Ownership Composition & Changes (6 cols) */}
      <article className="wl-card wl-card--mint wl-col-6" aria-label="Ownership Composition">
        <WatchlistHeading
          line1="OWNERSHIP"
          line2="COMPOSITION"
          right={
            <div className="wl-seg" role="tablist" aria-label="Ownership mode">
              <button type="button" role="tab" aria-selected={ownershipMode === 'composition'} onClick={() => setOwnershipMode('composition')}>
                Composition
              </button>
              <button type="button" role="tab" aria-selected={ownershipMode === 'changes'} onClick={() => setOwnershipMode('changes')}>
                QoQ Changes
              </button>
            </div>
          }
        />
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
        <span className="wl-meta-note">Incomplete filings are never forced to sum to 100%. Holding changes reflect quarterly filings, not recent market trades.</span>
      </article>

      {/* Widget 16 — Technical Signals (6 cols) */}
      <article className="wl-card wl-card--warm wl-col-6" aria-label="Technical Signals">
        <WatchlistHeading line1="TECHNICAL" line2="SIGNALS" right={<span className="wl-meta-note">Secondary context · No buy/sell signals</span>} />
        <div className="wl-table-wrap">
          <table className="wl-table" style={{ fontSize: 12 }}>
            <thead>
              <tr>
                <th>Stock</th>
                <th className="wl-num-col">RSI 14</th>
                <th className="wl-num-col">MACD %</th>
                <th className="wl-num-col">ATR %</th>
                <th className="wl-num-col">vs MA50</th>
                <th className="wl-num-col">From 252D High</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e) => {
                const sym = e.holding.symbol
                const ex = e.analytics?.extras
                const w = Boolean(e.row?.volatility_warning)
                return (
                  <tr key={sym} onClick={() => onSelectSymbol(sym)}>
                    <td><strong>{sym}</strong></td>
                    <td className="wl-num-col wl-num">{!w && valid(ex?.rsi_14 as number) ? fixed(ex!.rsi_14 as number, 1) : '—'}</td>
                    <td className="wl-num-col wl-num">{!w && valid(ex?.macd_pct as number) ? signed(ex!.macd_pct as number) : '—'}</td>
                    <td className="wl-num-col wl-num">{!w && valid(ex?.atr_pct as number) ? pct(ex!.atr_pct as number) : '—'}</td>
                    <td className="wl-num-col wl-num">{!w && valid(ex?.dist_ma50 as number) ? signed(ex!.dist_ma50 as number) : '—'}</td>
                    <td className="wl-num-col wl-num">{!w && valid(ex?.proximity_high_252 as number) ? signed(ex!.proximity_high_252 as number) : '—'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </article>
    </div>
  )
}
