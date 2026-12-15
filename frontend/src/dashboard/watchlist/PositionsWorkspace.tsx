import { useMemo, useRef, useState } from 'react'
import { RotateCcw, ArrowRight } from 'lucide-react'
import { WatchlistHeading } from './WatchlistHeading'
import type { WatchlistEntry } from './useWatchlistData'
import { computeHistoricalPortfolioRisk, validatePositionInput } from './watchlistMetrics'
import type { PortfolioExposure } from '../portfolioExposure'
import { setHolding } from '../personalStore'
import { dailyMove, fixed, pct, priceInr, signed, wholeInr } from '../format'

type Props = {
  entries: WatchlistEntry[]
  exposure: PortfolioExposure
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
  onGoToRiskAnalysis: () => void
}

const PALETTE = ['#1e3a8a', '#0f766e', '#b45309', '#6d28d9', '#be123c', '#0369a1', '#374151']

export function PositionsWorkspace({
  entries,
  exposure,
  selectedSymbol,
  onSelectSymbol,
  onGoToRiskAnalysis,
}: Props) {
  const managerRef = useRef<HTMLDivElement | null>(null)
  const [drafts, setDrafts] = useState<Record<string, { mode: 'amount' | 'shares'; raw: string; error?: string }>>({})
  const [concMode, setConcMode] = useState<'capital' | 'risk'>('capital')
  const [histLookback, setHistLookback] = useState<60 | 126>(126)
  const [stressMode, setStressMode] = useState<'manual' | 'downside' | 'single'>('manual')
  const [manualShockPct, setManualShockPct] = useState(-10)
  const [singleSymbol, setSingleSymbol] = useState<string>(() => exposure.positions[0]?.symbol ?? '')
  const [singleShockPct, setSingleShockPct] = useState(-15)

  const analyticsBySymbol = useMemo(
    () => new Map(entries.filter((e) => e.analytics).map((e) => [e.holding.symbol, e.analytics!])),
    [entries],
  )

  // Widget 20 Historical Portfolio Risk
  const histRisk = useMemo(
    () =>
      computeHistoricalPortfolioRisk(
        exposure.positions.map((p) => ({ symbol: p.symbol, value: p.value })),
        analyticsBySymbol,
        histLookback,
      ),
    [exposure.positions, analyticsBySymbol, histLookback],
  )

  // Widget 19 Concentration
  const concentrationRows = useMemo(() => {
    const totalSummedRisk = exposure.positions.reduce((s, p) => s + (p.dailyRiskAmount ?? 0), 0)
    return exposure.positions.map((p, idx) => ({
      symbol: p.symbol,
      value: p.value,
      capitalWeight: p.weight,
      dailyRiskAmount: p.dailyRiskAmount,
      riskShare: totalSummedRisk > 0 && p.dailyRiskAmount !== null ? p.dailyRiskAmount / totalSummedRisk : null,
      color: PALETTE[idx % PALETTE.length],
    }))
  }, [exposure.positions])

  const commitDraft = (symbol: string, mode: 'amount' | 'shares', raw: string, close: number | null | undefined) => {
    const res = validatePositionInput(raw, mode, close)
    if (!res.ok) {
      setDrafts((prev) => ({ ...prev, [symbol]: { mode, raw, error: res.error } }))
      return
    }
    setHolding(symbol, mode, res.quantity)
    setDrafts((prev) => {
      const next = { ...prev }
      delete next[symbol]
      return next
    })
  }

  // Widget 21 Stress Simulator
  const activeSingleSymbol =
    exposure.positions.some((p) => p.symbol === singleSymbol) ? singleSymbol : exposure.positions[0]?.symbol ?? ''

  const stressResult = useMemo(() => {
    if (exposure.totalValue <= 0) return null
    if (stressMode === 'manual') {
      const shock = manualShockPct / 100
      const impact = exposure.totalValue * shock
      return {
        impactInr: impact,
        remainingInr: Math.max(0, exposure.totalValue + impact),
        coveredCount: exposure.sizedCount,
        uncoveredCount: 0,
        breakdown: exposure.positions.map((p) => ({
          symbol: p.symbol,
          impactInr: p.value * shock,
          remainingInr: Math.max(0, p.value * (1 + shock)),
        })),
      }
    }
    if (stressMode === 'downside') {
      const breakdown = exposure.positions.map((p) => {
        const floor = p.downsideFloor
        const imp = floor !== null ? p.value * floor : 0
        return {
          symbol: p.symbol,
          impactInr: floor !== null ? imp : null,
          remainingInr: floor !== null ? Math.max(0, p.value + imp) : p.value,
        }
      })
      const impact = breakdown.reduce((s, b) => s + (b.impactInr ?? 0), 0)
      return {
        impactInr: impact,
        remainingInr: Math.max(0, exposure.totalValue + impact),
        coveredCount: exposure.coveredRiskCount,
        uncoveredCount: exposure.missingCoverageCount,
        breakdown,
      }
    }
    const target = exposure.positions.find((p) => p.symbol === activeSingleSymbol)
    const shock = singleShockPct / 100
    const impact = target ? target.value * shock : 0
    return {
      impactInr: impact,
      remainingInr: Math.max(0, exposure.totalValue + impact),
      coveredCount: target ? 1 : 0,
      uncoveredCount: Math.max(0, exposure.sizedCount - 1),
      breakdown: exposure.positions.map((p) => ({
        symbol: p.symbol,
        impactInr: p.symbol === activeSingleSymbol ? p.value * shock : 0,
        remainingInr: p.symbol === activeSingleSymbol ? Math.max(0, p.value * (1 + shock)) : p.value,
      })),
    }
  }, [exposure, stressMode, manualShockPct, activeSingleSymbol, singleShockPct])

  return (
    <div className="wl-bento wl-bento--even">
      {/* Widget 17 — Tracked Exposure Summary (12 cols) */}
      <article className="wl-card wl-card--warm wl-col-12" aria-label="Tracked Exposure">
        <WatchlistHeading
          line1="TRACKED"
          line2="EXPOSURE"
          right={
            exposure.sizedCount > 0 ? (
              <span className="wl-pill wl-num">
                {exposure.sizedCount}/{exposure.watchCount} sized · {exposure.coveredRiskCount}/{exposure.sizedCount} risk-covered
              </span>
            ) : null
          }
        />
        {exposure.sizedCount === 0 ? (
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 14 }}>
            <p className="wl-meta-note" style={{ margin: 0, maxWidth: 620, fontSize: 14 }}>
              Add position amounts or shares below to explore capital allocation, risk concentration, historical portfolio volatility, and hypothetical adverse scenarios.
            </p>
            <button
              type="button"
              className="wl-btn-primary"
              onClick={() => managerRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
            >
              Configure positions ↓
            </button>
          </div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 16 }}>
            <div>
              <span className="wl-meta-note">Total tracked value</span>
              <div className="wl-hero-num wl-num">{wholeInr(exposure.totalValue)}</div>
            </div>
            <div>
              <span className="wl-meta-note">Weighted daily variability (RMS)</span>
              <div className="wl-sub-num wl-num">
                {exposure.weightedDailyRms !== null ? dailyMove(exposure.weightedDailyRms) : '—'}
              </div>
              <span className="wl-meta-note wl-num">
                {exposure.weightedDailyAmount !== null ? `±${wholeInr(exposure.weightedDailyAmount)} / day` : 'Unavailable'}
              </span>
            </div>
            <div>
              <span className="wl-meta-note">Simultaneous 21D individual downside</span>
              <div className="wl-sub-num wl-num" style={{ color: 'var(--wl-neg)' }}>
                {exposure.simultaneousDownsideAmount !== null ? wholeInr(exposure.simultaneousDownsideAmount) : '—'}
              </div>
              <span className="wl-meta-note wl-num">
                {exposure.simultaneousDownsidePct !== null ? signed(exposure.simultaneousDownsidePct) : '—'} ({exposure.coveredRiskCount}/{exposure.sizedCount} covered)
              </span>
            </div>
          </div>
        )}
      </article>

      {/* Widget 18 — Central Position Manager (12 cols) */}
      <article ref={managerRef} className="wl-card wl-col-12" aria-label="Position Management">
        <WatchlistHeading
          line1="POSITION"
          line2="MANAGEMENT"
          right={<span className="wl-meta-note">Saved locally in browser · Hypothetical tracked sizing</span>}
        />
        <div className="wl-table-wrap">
          <table className="wl-table">
            <thead>
              <tr>
                <th>Stock</th>
                <th className="wl-num-col">Verified Close</th>
                <th>Mode</th>
                <th>Amount (₹) or Shares</th>
                <th>Presets</th>
                <th className="wl-num-col">Tracked Value</th>
                <th className="wl-num-col">Clear</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e) => {
                const sym = e.holding.symbol
                const close = e.row?.close ?? e.analytics?.close ?? null
                const draft = drafts[sym]
                const mode = draft?.mode ?? e.holding.mode
                const raw = draft?.raw ?? (e.holding.quantity !== null ? String(e.holding.quantity) : '')
                const pos = exposure.positions.find((p) => p.symbol === sym)
                return (
                  <tr key={sym} onClick={() => onSelectSymbol(sym)}>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <strong>{sym}</strong>
                        {e.row?.volatility_warning && <span className="wl-pill wl-pill--warn">Quarantined</span>}
                      </div>
                    </td>
                    <td className="wl-num-col wl-num">{priceInr(close)}</td>
                    <td onClick={(ev) => ev.stopPropagation()}>
                      <div className="wl-seg">
                        <button
                          type="button"
                          aria-selected={mode === 'amount'}
                          onClick={() => setDrafts((prev) => ({ ...prev, [sym]: { mode: 'amount', raw: '' } }))}
                        >
                          ₹ INR
                        </button>
                        <button
                          type="button"
                          aria-selected={mode === 'shares'}
                          onClick={() => setDrafts((prev) => ({ ...prev, [sym]: { mode: 'shares', raw: '' } }))}
                        >
                          Shares
                        </button>
                      </div>
                    </td>
                    <td onClick={(ev) => ev.stopPropagation()}>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                        <div style={{ display: 'flex', gap: 6 }}>
                          <input
                            type="text"
                            inputMode="numeric"
                            aria-label={`${sym} ${mode}`}
                            placeholder={mode === 'amount' ? 'e.g. 100000' : 'e.g. 50'}
                            value={raw}
                            onChange={(ev) => {
                              const nextRaw = ev.target.value
                              setDrafts((prev) => ({ ...prev, [sym]: { mode, raw: nextRaw } }))
                            }}
                            onBlur={() => commitDraft(sym, mode, raw, close)}
                            onKeyDown={(ev) => {
                              if (ev.key === 'Enter') commitDraft(sym, mode, raw, close)
                            }}
                            style={{
                              width: 130,
                              padding: '6px 9px',
                              borderRadius: 8,
                              border: '1px solid var(--wl-border-strong)',
                              background: 'var(--wl-surface-subtle)',
                              color: 'var(--wl-ink)',
                              fontSize: 13,
                            }}
                          />
                        </div>
                        {draft?.error && (
                          <span style={{ fontSize: 11, color: 'var(--wl-neg)' }}>{draft.error}</span>
                        )}
                      </div>
                    </td>
                    <td onClick={(ev) => ev.stopPropagation()}>
                      <div style={{ display: 'inline-flex', gap: 4 }}>
                        {[
                          ['10k', 10_000],
                          ['50k', 50_000],
                          ['1L', 100_000],
                          ['5L', 500_000],
                        ].map(([lbl, amt]) => (
                          <button
                            key={lbl}
                            type="button"
                            className="wl-btn-secondary"
                            style={{ padding: '4px 8px', fontSize: 11.5 }}
                            onClick={() => {
                              setHolding(sym, 'amount', amt as number)
                              setDrafts((prev) => {
                                const next = { ...prev }
                                delete next[sym]
                                return next
                              })
                            }}
                          >
                            ₹{lbl}
                          </button>
                        ))}
                      </div>
                    </td>
                    <td className="wl-num-col wl-num">{pos ? wholeInr(pos.value) : '—'}</td>
                    <td className="wl-num-col" onClick={(ev) => ev.stopPropagation()}>
                      {e.holding.quantity !== null && (
                        <button
                          type="button"
                          className="wl-btn-secondary"
                          style={{ padding: '4px 8px', fontSize: 11.5 }}
                          onClick={() => {
                            setHolding(sym, e.holding.mode, null)
                            setDrafts((prev) => {
                              const next = { ...prev }
                              delete next[sym]
                              return next
                            })
                          }}
                        >
                          Clear
                        </button>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </article>

      {exposure.sizedCount > 0 && (
        <>
          {/* Widget 19 — Capital Allocation & Risk Concentration (6 cols) */}
          <article className="wl-card wl-card--blue wl-col-6" aria-label="Position Concentration">
            <WatchlistHeading
              line1="POSITION"
              line2="CONCENTRATION"
              right={
                <div className="wl-seg" role="tablist" aria-label="Concentration mode">
                  <button type="button" role="tab" aria-selected={concMode === 'capital'} onClick={() => setConcMode('capital')}>
                    Capital Allocation
                  </button>
                  <button type="button" role="tab" aria-selected={concMode === 'risk'} onClick={() => setConcMode('risk')}>
                    Individual Risk Share
                  </button>
                </div>
              }
            />
            <div style={{ display: 'flex', height: 22, borderRadius: 10, overflow: 'hidden', gap: 2 }}>
              {concentrationRows.map((c) => {
                const w = concMode === 'capital' ? c.capitalWeight * 100 : (c.riskShare ?? 0) * 100
                if (w <= 0) return null
                return (
                  <button
                    key={c.symbol}
                    type="button"
                    onClick={() => onSelectSymbol(c.symbol)}
                    style={{
                      width: `${w}%`,
                      background: c.color,
                      border: 'none',
                      cursor: 'pointer',
                    }}
                    title={`${c.symbol}: ${w.toFixed(1)}%`}
                  />
                )
              })}
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {concentrationRows.map((c) => (
                <button
                  key={c.symbol}
                  type="button"
                  onClick={() => onSelectSymbol(c.symbol)}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '14px 84px 1fr 1fr',
                    alignItems: 'center',
                    gap: 8,
                    background: selectedSymbol === c.symbol ? 'var(--wl-surface)' : 'transparent',
                    border: 'none',
                    borderRadius: 8,
                    padding: '4px 6px',
                    cursor: 'pointer',
                    color: 'var(--wl-ink)',
                    textAlign: 'left',
                    fontSize: 12.5,
                  }}
                >
                  <span style={{ width: 10, height: 10, borderRadius: 3, background: c.color }} />
                  <strong>{c.symbol}</strong>
                  <span className="wl-num">Capital: {(c.capitalWeight * 100).toFixed(1)}%</span>
                  <span className="wl-num">
                    Risk share: {c.riskShare !== null ? `${(c.riskShare * 100).toFixed(1)}%` : '—'}
                  </span>
                </button>
              ))}
            </div>
            <span className="wl-meta-note">
              {concMode === 'risk'
                ? 'Share of summed individual daily variability exposure (not covariance-adjusted portfolio risk).'
                : 'Share of total tracked capital. Sector allocation is deferred (verified sector classifications are unavailable for the full NSE universe).'}
            </span>
          </article>

          {/* Widget 20 — Historical Portfolio Risk (6 cols) */}
          <article className="wl-card wl-card--mint wl-col-6" aria-label="Historical Portfolio Risk">
            <WatchlistHeading
              line1="HISTORICAL"
              line2="PORTFOLIO RISK"
              right={
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <div className="wl-seg" role="tablist" aria-label="Historical lookback">
                    {([60, 126] as const).map((lb) => (
                      <button key={lb} type="button" role="tab" aria-selected={histLookback === lb} onClick={() => setHistLookback(lb)}>
                        {lb}D
                      </button>
                    ))}
                  </div>
                  <button type="button" className="wl-btn-secondary" onClick={onGoToRiskAnalysis} style={{ padding: '5px 10px', fontSize: 12 }}>
                    Correlations <ArrowRight size={12} />
                  </button>
                </div>
              }
            />
            {!histRisk.available ? (
              <div className="wl-meta-note">{histRisk.reason}</div>
            ) : (
              <>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 14 }}>
                  <div>
                    <span className="wl-meta-note">Covariance-adjusted daily vol.</span>
                    <div className="wl-sub-num wl-num">{pct(histRisk.dailyVol)}</div>
                    <span className="wl-meta-note wl-num">Annualized: {pct(histRisk.annualizedVol)}</span>
                  </div>
                  <div>
                    <span className="wl-meta-note">Diversification reduction</span>
                    <div className="wl-sub-num wl-num" style={{ color: 'var(--wl-pos)' }}>
                      -{pct(histRisk.diversificationReductionDaily)}
                    </div>
                    <span className="wl-meta-note wl-num">
                      vs {pct(histRisk.weightedIndividualDailyVol)} weighted avg.
                    </span>
                  </div>
                  <div>
                    <span className="wl-meta-note">Historical max drawdown</span>
                    <div className="wl-sub-num wl-num" style={{ color: 'var(--wl-neg)' }}>
                      {fixed(histRisk.maxDrawdownPct, 2)}%
                    </div>
                  </div>
                  <div>
                    <span className="wl-meta-note">Weighted 60D beta</span>
                    <div className="wl-sub-num wl-num">
                      {histRisk.weightedBeta60 !== null ? `${fixed(histRisk.weightedBeta60, 2)}×` : '—'}
                    </div>
                    <span className="wl-meta-note wl-num">{histRisk.betaCoveragePct.toFixed(0)}% beta coverage</span>
                  </div>
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  {histRisk.riskContributions.map((rc) => (
                    <span key={rc.symbol} className="wl-pill wl-num">
                      {rc.symbol}: {(rc.riskShare * 100).toFixed(1)}% cov. risk
                    </span>
                  ))}
                </div>
                <span className="wl-meta-note">
                  Computed from {histRisk.sampleCount} aligned trading sessions ({histRisk.startDate} → {histRisk.endDate}) across {histRisk.coveredSymbols.length} covered positions.
                  {histRisk.excludedSymbols.length > 0 ? ` Excluded: ${histRisk.excludedSymbols.join(', ')}.` : ''}
                </span>
              </>
            )}
          </article>

          {/* Widget 21 — Adverse Scenario & Stress Simulator (12 cols) */}
          <article className="wl-card wl-card--peach wl-col-12" aria-label="Position Stress Simulator">
            <WatchlistHeading
              line1="POSITION"
              line2="STRESS SIMULATOR"
              right={
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  <div className="wl-seg" role="tablist" aria-label="Stress scenario mode">
                    <button type="button" role="tab" aria-selected={stressMode === 'manual'} onClick={() => setStressMode('manual')}>
                      Manual Shock
                    </button>
                    <button type="button" role="tab" aria-selected={stressMode === 'downside'} onClick={() => setStressMode('downside')}>
                      Model Downside
                    </button>
                    <button type="button" role="tab" aria-selected={stressMode === 'single'} onClick={() => setStressMode('single')}>
                      Single Stock
                    </button>
                  </div>
                  <button
                    type="button"
                    className="wl-btn-secondary"
                    onClick={() => {
                      setManualShockPct(-10)
                      setSingleShockPct(-15)
                    }}
                  >
                    <RotateCcw size={13} /> Reset
                  </button>
                </div>
              }
            />
            {stressMode === 'manual' && (
              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 14 }}>
                <label htmlFor="wl-manual-shock" style={{ fontSize: 13, fontWeight: 600 }}>
                  Uniform price change: <span className="wl-num">{manualShockPct > 0 ? `+${manualShockPct}` : manualShockPct}%</span>
                </label>
                <input
                  id="wl-manual-shock"
                  type="range"
                  min={-30}
                  max={20}
                  step={1}
                  value={manualShockPct}
                  onChange={(e) => setManualShockPct(Number(e.target.value))}
                  style={{ width: 260 }}
                />
              </div>
            )}
            {stressMode === 'single' && (
              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 14 }}>
                <select
                  aria-label="Select stock to shock"
                  value={activeSingleSymbol}
                  onChange={(e) => setSingleSymbol(e.target.value)}
                  style={{
                    padding: '6px 10px',
                    borderRadius: 8,
                    border: '1px solid var(--wl-border-strong)',
                    background: 'var(--wl-surface)',
                    color: 'var(--wl-ink)',
                    fontSize: 13,
                  }}
                >
                  {exposure.positions.map((p) => (
                    <option key={p.symbol} value={p.symbol}>{p.symbol}</option>
                  ))}
                </select>
                <label htmlFor="wl-single-shock" style={{ fontSize: 13, fontWeight: 600 }}>
                  Shock: <span className="wl-num">{singleShockPct > 0 ? `+${singleShockPct}` : singleShockPct}%</span>
                </label>
                <input
                  id="wl-single-shock"
                  type="range"
                  min={-40}
                  max={30}
                  step={1}
                  value={singleShockPct}
                  onChange={(e) => setSingleShockPct(Number(e.target.value))}
                  style={{ width: 240 }}
                />
              </div>
            )}
            {stressResult && (
              <>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 28, alignItems: 'baseline' }}>
                  <div>
                    <span className="wl-meta-note">Simulated impact</span>
                    <div className="wl-hero-num wl-num" style={{ color: stressResult.impactInr < 0 ? 'var(--wl-neg)' : 'var(--wl-pos)' }}>
                      {stressResult.impactInr >= 0 ? '+' : ''}
                      {wholeInr(stressResult.impactInr)}
                    </div>
                  </div>
                  <div>
                    <span className="wl-meta-note">Remaining tracked value</span>
                    <div className="wl-sub-num wl-num">{wholeInr(stressResult.remainingInr)}</div>
                  </div>
                </div>
                <div style={{ height: 14, borderRadius: 999, background: 'rgba(17,19,24,0.1)', overflow: 'hidden' }}>
                  <div
                    style={{
                      width: `${Math.min(100, (stressResult.remainingInr / exposure.totalValue) * 100)}%`,
                      height: '100%',
                      background: 'var(--wl-ink)',
                      transition: 'width 240ms ease',
                    }}
                  />
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  {stressResult.breakdown.map((b) => (
                    <span key={b.symbol} className="wl-pill wl-num">
                      {b.symbol}: {b.impactInr !== null ? `${b.impactInr >= 0 ? '+' : ''}${wholeInr(b.impactInr)}` : 'Uncovered'}
                    </span>
                  ))}
                </div>
                <span className="wl-meta-note">
                  {stressMode === 'downside'
                    ? `Applies each covered stock's published 21-session 10th-percentile return simultaneously (${stressResult.coveredCount} covered, ${stressResult.uncoveredCount} uncovered). This is not a statistically calibrated portfolio-wide downside quantile; losses can be larger.`
                    : 'Hypothetical stress simulation only. Saved position amounts are never modified.'}
                </span>
              </>
            )}
          </article>
        </>
      )}
    </div>
  )
}
