import { ChevronDown, ChevronUp, RotateCcw } from 'lucide-react'
import { useMemo, useState } from 'react'
import { count, valid } from '../format'
import { cost, hideFund, type Row } from '../selectors'
import {
  buildDownsideHistogram,
  buildRmsHistogram,
  computeDiscoveryCounts,
  type ScreenerFilterState,
} from './screenerFilters'

interface VisualFilterStudioProps {
  pool: Row[]
  state: ScreenerFilterState
  onUpdateState: (updater: (prev: ScreenerFilterState) => ScreenerFilterState) => void
}

function StudioHeading({ l1, l2, onReset, hasReset }: { l1: string; l2: string; onReset?: () => void; hasReset?: boolean }) {
  return (
    <div className="sc-whead">
      <h3 className="sc-whead-title">
        <span className="sc-whead-l1">{l1}</span>
        <span className="sc-whead-l2">{l2}</span>
      </h3>
      {hasReset && onReset && (
        <button
          type="button"
          className="sc-btn sc-btn-sm"
          style={{ height: 24, padding: '0 7px', fontSize: 11 }}
          onClick={onReset}
        >
          <RotateCcw size={11} />
          Reset
        </button>
      )}
    </div>
  )
}

export function VisualFilterStudio({
  pool,
  state,
  onUpdateState,
}: VisualFilterStudioProps) {
  const [expanded, setExpanded] = useState(false)

  const baseRows = useMemo(
    () => (state.includeFunds ? pool : pool.filter((r) => !hideFund(r))),
    [pool, state.includeFunds],
  )

  const counts = useMemo(
    () => computeDiscoveryCounts(pool, state.includeFunds),
    [pool, state.includeFunds],
  )
  const rmsHist = useMemo(() => buildRmsHistogram(baseRows), [baseRows])
  const floorHist = useMemo(() => buildDownsideHistogram(baseRows), [baseRows])

  const costCounts = useMemo(() => {
    const c0 = baseRows.filter((r) => cost(r) === 0).length
    const c1 = baseRows.filter((r) => cost(r) === 1).length
    const c2 = baseRows.filter((r) => cost(r) === 2).length
    return [c0, c1, c2]
  }, [baseRows])

  // Activity scatter sample (up to 160 points deterministically sampled for smooth rendering)
  const activityDots = useMemo(() => {
    const eligible = baseRows.filter(
      (r) => valid(r.volume_ratio) && valid(r.settlement_delivery_probability),
    )
    const step = eligible.length > 160 ? Math.ceil(eligible.length / 160) : 1
    return eligible.filter((_, i) => i % step === 0).slice(0, 160)
  }, [baseRows])

  const maxQ = Math.max(1, ...counts.quintileCounts.map((q) => q.count))
  const maxRmsBin = Math.max(1, ...rmsHist.bins.map((b) => b.count))
  const maxFloorBin = Math.max(1, ...floorHist.bins.map((b) => b.count))
  const totalCost = Math.max(1, costCounts[0] + costCounts[1] + costCounts[2])

  const rankActive = state.quintiles.length > 0 || state.minRankPct != null
  const volActive = state.swingBands.length > 0 || state.maxRms != null || state.minRms != null
  const floorActive = state.minFloor != null || state.floorBand !== 'all'
  const impactActive = state.costBands.length > 0 || state.maxCostProb != null
  const deliveryActive =
    state.minVolRatio != null ||
    state.minDeliveryProb != null ||
    state.minDeliveryPct != null ||
    state.breakoutOnly

  return (
    <section className="sc-studio-shell" aria-label="Visual Filter Studio">
      <div className="sc-studio-bar">
        <div className="sc-studio-bar-left">
          <span className="sc-studio-title">Visual Filter Studio</span>
          <div className="sc-studio-mini-pills">
            <span className={`sc-studio-mini${rankActive ? ' on' : ''}`}>
              Rank {state.quintiles.length ? `Q${state.quintiles.join(',')}` : state.minRankPct != null ? `≥${state.minRankPct}%` : 'All'}
            </span>
            <span className={`sc-studio-mini${volActive ? ' on' : ''}`}>
              Volatility {state.maxRms != null ? `≤±${(state.maxRms * 100).toFixed(1)}%` : state.swingBands.length ? `${state.swingBands.length} band` : 'All'}
            </span>
            <span className={`sc-studio-mini${floorActive ? ' on' : ''}`}>
              Downside {state.minFloor != null ? `≥${(state.minFloor * 100).toFixed(0)}%` : 'All'}
            </span>
            <span className={`sc-studio-mini${impactActive ? ' on' : ''}`}>
              Impact {state.maxCostProb != null ? `≤${(state.maxCostProb * 100).toFixed(0)}%` : state.costBands.length ? `${state.costBands.length} band` : 'All'}
            </span>
            <span className={`sc-studio-mini${deliveryActive ? ' on' : ''}`}>
              Activity {state.breakoutOnly ? 'Unusual' : state.minVolRatio != null ? `≥${state.minVolRatio}×` : 'All'}
            </span>
          </div>
        </div>

        <button
          type="button"
          className="sc-btn sc-btn-sm"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? (
            <>
              <span>Collapse Studio</span>
              <ChevronUp size={14} />
            </>
          ) : (
            <>
              <span>Expand Visual Filters (5 charts)</span>
              <ChevronDown size={14} />
            </>
          )}
        </button>
      </div>

      {expanded && (
        <div className="sc-studio-grid">
          {/* Widget 05 — Return Rank Distribution */}
          <div className="sc-vwidget white span-4">
            <StudioHeading
              l1="RETURN RANK"
              l2="DISTRIBUTION"
              hasReset={rankActive}
              onReset={() =>
                onUpdateState((prev) => ({
                  ...prev,
                  quintiles: [],
                  minRankPct: null,
                  maxRankPct: null,
                }))
              }
            />
            <div style={{ display: 'flex', alignItems: 'flex-end', gap: 8, height: 108, paddingTop: 12 }}>
              {[...counts.quintileCounts].reverse().map((q) => {
                const h = Math.max(14, Math.round((q.count / maxQ) * 76))
                const selected = state.quintiles.includes(q.quintile)
                const anySel = state.quintiles.length > 0
                return (
                  <button
                    key={q.quintile}
                    type="button"
                    onClick={() =>
                      onUpdateState((prev) => {
                        const exists = prev.quintiles.includes(q.quintile)
                        return {
                          ...prev,
                          preset: 'all',
                          quintiles: exists
                            ? prev.quintiles.filter((x) => x !== q.quintile)
                            : [...prev.quintiles, q.quintile],
                        }
                      })
                    }
                    title={`Q${q.quintile}: ${count(q.count)} stocks (Ranks #${q.minRank ?? '–'} to #${q.maxRank ?? '–'})`}
                    style={{
                      flex: 1,
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      gap: 4,
                      background: 'transparent',
                      border: 'none',
                      cursor: 'pointer',
                      padding: 0,
                      color: 'inherit',
                    }}
                  >
                    <span style={{ fontSize: 11, fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>
                      {q.count}
                    </span>
                    <div
                      style={{
                        width: '100%',
                        height: h,
                        borderRadius: 6,
                        background: 'currentColor',
                        opacity: selected ? 0.92 : anySel ? 0.2 : q.quintile === 5 ? 0.78 : 0.34,
                        transition: 'opacity 140ms ease, height 240ms ease',
                      }}
                    />
                    <span style={{ fontSize: 11, fontWeight: 600 }}>
                      {q.quintile === 5 ? 'Q5 Top' : `Q${q.quintile}`}
                    </span>
                  </button>
                )
              })}
            </div>
            <div className="sc-range-row">
              <span>Min rank pct:</span>
              <input
                type="range"
                min={0}
                max={95}
                step={5}
                aria-label="Minimum rank percentile"
                value={state.minRankPct ?? 0}
                onChange={(e) => {
                  const val = Number(e.target.value)
                  onUpdateState((prev) => ({
                    ...prev,
                    preset: 'all',
                    minRankPct: val > 0 ? val : null,
                  }))
                }}
              />
              <span style={{ minWidth: 38, textAlign: 'right', fontWeight: 700 }}>
                {state.minRankPct ?? 0}%
              </span>
            </div>
            <span className="sc-vwidget-note">
              Smaller numerical rank (#1) = higher relative ranking. Relative cohort order, not a predicted % return.
            </span>
          </div>

          {/* Widget 06 — Expected Volatility (Soft Lemon) */}
          <div className="sc-vwidget lemon span-4">
            <StudioHeading
              l1="EXPECTED"
              l2="VOLATILITY"
              hasReset={volActive}
              onReset={() =>
                onUpdateState((prev) => ({
                  ...prev,
                  swingBands: [],
                  minRms: null,
                  maxRms: null,
                }))
              }
            />
            <div style={{ display: 'flex', alignItems: 'flex-end', gap: 5, height: 108, paddingTop: 10 }}>
              {rmsHist.bins.map((bin) => {
                const h = Math.max(8, Math.round((bin.count / maxRmsBin) * 76))
                const active =
                  (state.maxRms == null || bin.min < state.maxRms) &&
                  (state.minRms == null || bin.max > state.minRms)
                return (
                  <button
                    key={bin.label}
                    type="button"
                    title={`${bin.label}/day: ${count(bin.count)} stocks`}
                    onClick={() =>
                      onUpdateState((prev) => ({
                        ...prev,
                        preset: 'all',
                        minRms: bin.min > 0 ? bin.min : null,
                        maxRms: Number.isFinite(bin.max) ? bin.max : null,
                      }))
                    }
                    style={{
                      flex: 1,
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      gap: 3,
                      background: 'transparent',
                      border: 'none',
                      cursor: 'pointer',
                      padding: 0,
                      color: 'inherit',
                    }}
                  >
                    <span style={{ fontSize: 10, fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
                      {bin.count}
                    </span>
                    <div
                      style={{
                        width: '100%',
                        height: h,
                        borderRadius: 4,
                        background: 'currentColor',
                        opacity: active ? 0.88 : 0.22,
                      }}
                    />
                    <span style={{ fontSize: 9.5, whiteSpace: 'nowrap' }}>{bin.label}</span>
                  </button>
                )
              })}
            </div>
            <div className="sc-range-row">
              <span>Max RMS:</span>
              <input
                type="range"
                min={1.0}
                max={6.0}
                step={0.2}
                aria-label="Maximum expected daily RMS volatility percent"
                value={state.maxRms != null ? Number((state.maxRms * 100).toFixed(1)) : 6.0}
                onChange={(e) => {
                  const pct = Number(e.target.value)
                  onUpdateState((prev) => ({
                    ...prev,
                    preset: 'all',
                    maxRms: pct < 6.0 ? pct / 100 : null,
                  }))
                }}
              />
              <span style={{ minWidth: 58, textAlign: 'right', fontWeight: 700 }}>
                {state.maxRms != null ? `≤±${(state.maxRms * 100).toFixed(1)}%` : 'All'}
              </span>
            </div>
            <span className="sc-vwidget-note">
              Median: {rmsHist.median != null ? `±${(rmsHist.median * 100).toFixed(2)}%/day` : '—'}. RMS variability is not a guaranteed daily price range.
            </span>
          </div>

          {/* Widget 07 — Downside Distribution (Lavender Striped) */}
          <div className="sc-vwidget lavender span-4">
            <StudioHeading
              l1="DOWNSIDE"
              l2="DISTRIBUTION"
              hasReset={floorActive}
              onReset={() =>
                onUpdateState((prev) => ({
                  ...prev,
                  minFloor: null,
                  floorBand: 'all',
                }))
              }
            />
            <div style={{ display: 'flex', alignItems: 'flex-end', gap: 5, height: 108, paddingTop: 10 }}>
              {floorHist.bins.map((bin) => {
                const h = Math.max(8, Math.round((bin.count / maxFloorBin) * 76))
                const passes = state.minFloor == null || bin.max > state.minFloor
                return (
                  <button
                    key={bin.label}
                    type="button"
                    title={`${bin.label}: ${count(bin.count)} stocks`}
                    onClick={() =>
                      onUpdateState((prev) => ({
                        ...prev,
                        preset: 'all',
                        minFloor: Number.isFinite(bin.min) ? bin.min : null,
                      }))
                    }
                    style={{
                      flex: 1,
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      gap: 3,
                      background: 'transparent',
                      border: 'none',
                      cursor: 'pointer',
                      padding: 0,
                      color: 'inherit',
                    }}
                  >
                    <span style={{ fontSize: 10, fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
                      {bin.count}
                    </span>
                    <div
                      style={{
                        width: '100%',
                        height: h,
                        borderRadius: 4,
                        background:
                          'repeating-linear-gradient(135deg, var(--sc-accent-lavender), var(--sc-accent-lavender) 4px, currentColor 4px, currentColor 6px)',
                        opacity: passes ? 0.88 : 0.2,
                      }}
                    />
                    <span style={{ fontSize: 9, whiteSpace: 'nowrap' }}>{bin.label.replace(' to ', '–')}</span>
                  </button>
                )
              })}
            </div>
            <div className="sc-range-row">
              <span>No worse than:</span>
              <input
                type="range"
                min={-30}
                max={-4}
                step={1}
                aria-label="Downside estimate no worse than percent"
                value={state.minFloor != null ? Math.round(state.minFloor * 100) : -30}
                onChange={(e) => {
                  const pct = Number(e.target.value)
                  onUpdateState((prev) => ({
                    ...prev,
                    preset: 'all',
                    minFloor: pct > -30 ? pct / 100 : null,
                  }))
                }}
              />
              <span style={{ minWidth: 46, textAlign: 'right', fontWeight: 700 }}>
                {state.minFloor != null ? `${(state.minFloor * 100).toFixed(0)}%` : 'All'}
              </span>
            </div>
            <span className="sc-vwidget-note">
              21-session 10th-percentile quantile (median {floorHist.median != null ? `${(floorHist.median * 100).toFixed(1)}%` : '—'}). Not a guaranteed max loss.
            </span>
          </div>

          {/* Widget 08 — Trading Impact Probability (Pale Mint) */}
          <div className="sc-vwidget mint span-6">
            <StudioHeading
              l1="TRADING IMPACT"
              l2="PROBABILITY"
              hasReset={impactActive}
              onReset={() =>
                onUpdateState((prev) => ({
                  ...prev,
                  costBands: [],
                  maxCostProb: null,
                }))
              }
            />
            <div style={{ display: 'flex', gap: 6, height: 48, alignItems: 'stretch' }}>
              {[
                { band: 0 as const, label: 'Lower (<30%)', n: costCounts[0], opacity: 0.9 },
                { band: 1 as const, label: 'Intermediate (30–60%)', n: costCounts[1], opacity: 0.55 },
                { band: 2 as const, label: 'Higher (>60%)', n: costCounts[2], opacity: 0.3 },
              ].map((seg) => {
                const widthPct = Math.max(12, Math.round((seg.n / totalCost) * 100))
                const selected = state.costBands.includes(seg.band)
                return (
                  <button
                    key={seg.band}
                    type="button"
                    onClick={() =>
                      onUpdateState((prev) => {
                        const exists = prev.costBands.includes(seg.band)
                        return {
                          ...prev,
                          preset: 'all',
                          costBands: exists
                            ? prev.costBands.filter((x) => x !== seg.band)
                            : [...prev.costBands, seg.band],
                        }
                      })
                    }
                    style={{
                      flex: `${widthPct} 1 0`,
                      borderRadius: 10,
                      border: selected ? '2px solid currentColor' : '1px solid rgba(0,0,0,0.08)',
                      background:
                        seg.band === 1
                          ? 'repeating-linear-gradient(135deg, rgba(16,32,27,0.12), rgba(16,32,27,0.12) 5px, rgba(16,32,27,0.22) 5px, rgba(16,32,27,0.22) 9px)'
                          : 'rgba(16, 32, 27, 0.14)',
                      color: 'inherit',
                      padding: '6px 10px',
                      cursor: 'pointer',
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'center',
                      alignItems: 'flex-start',
                      textAlign: 'left',
                    }}
                  >
                    <span style={{ fontSize: 11, fontWeight: 700 }}>{seg.label}</span>
                    <span style={{ fontSize: 13, fontWeight: 800, fontVariantNumeric: 'tabular-nums' }}>
                      {count(seg.n)}
                    </span>
                  </button>
                )
              })}
            </div>
            <div className="sc-range-row">
              <span>Max probability:</span>
              <input
                type="range"
                min={5}
                max={100}
                step={5}
                aria-label="Maximum trading impact probability percent"
                value={state.maxCostProb != null ? Math.round(state.maxCostProb * 100) : 100}
                onChange={(e) => {
                  const pct = Number(e.target.value)
                  onUpdateState((prev) => ({
                    ...prev,
                    preset: 'all',
                    maxCostProb: pct < 100 ? pct / 100 : null,
                  }))
                }}
              />
              <span style={{ minWidth: 46, textAlign: 'right', fontWeight: 700 }}>
                {state.maxCostProb != null ? `≤${(state.maxCostProb * 100).toFixed(0)}%` : 'All'}
              </span>
            </div>
            <span className="sc-vwidget-note">
              Probability of elevated spread/Amihud impact — not a % transaction fee. Low impact risk ≠ low liquidity.
            </span>
          </div>

          {/* Widget 09 — Trading & Delivery Filter (Warm Sand) */}
          <div className="sc-vwidget sand span-6">
            <StudioHeading
              l1="TRADING &"
              l2="DELIVERY"
              hasReset={deliveryActive}
              onReset={() =>
                onUpdateState((prev) => ({
                  ...prev,
                  minVolRatio: null,
                  minDeliveryPct: null,
                  minDeliveryProb: null,
                  breakoutOnly: false,
                }))
              }
            />
            <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
              <svg
                width="200"
                height="68"
                viewBox="0 0 200 68"
                style={{ borderRadius: 10, background: 'rgba(0,0,0,0.04)', flexShrink: 0 }}
                aria-label="Volume ratio vs predicted high-delivery probability scatter"
              >
                {/* 2.0x volume line (x = 80) and 50% delivery prob line (y = 34) */}
                <line x1="80" y1="0" x2="80" y2="68" stroke="currentColor" strokeOpacity="0.22" strokeDasharray="3 3" />
                <line x1="0" y1="34" x2="200" y2="34" stroke="currentColor" strokeOpacity="0.22" strokeDasharray="3 3" />
                {activityDots.map((r) => {
                  const x = Math.min(196, Math.max(4, ((r.volume_ratio ?? 0) / 5) * 192))
                  const y = 64 - (r.settlement_delivery_probability ?? 0.5) * 60
                  const watch = r.breakout_watch === true
                  return (
                    <circle
                      key={r.symbol}
                      cx={x}
                      cy={y}
                      r={watch ? 2.8 : 1.8}
                      fill={watch ? 'var(--sc-warn)' : 'currentColor'}
                      opacity={watch ? 0.95 : 0.35}
                    >
                      <title>
                        {r.symbol}: Vol {r.volume_ratio?.toFixed(2)}× · Pred delivery{' '}
                        {((r.settlement_delivery_probability ?? 0) * 100).toFixed(0)}% · Obs delivery{' '}
                        {r.delivery_pct != null ? `${r.delivery_pct.toFixed(1)}%` : '—'}
                      </title>
                    </circle>
                  )
                })}
              </svg>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, flex: 1 }}>
                <button
                  type="button"
                  className={`sc-pill-btn${state.minVolRatio === 2 ? ' active' : ''}`}
                  onClick={() =>
                    onUpdateState((prev) => ({
                      ...prev,
                      preset: 'all',
                      minVolRatio: prev.minVolRatio === 2 ? null : 2,
                    }))
                  }
                >
                  Volume ≥ 2×
                </button>
                <button
                  type="button"
                  className={`sc-pill-btn${state.minDeliveryProb === 0.6 ? ' active' : ''}`}
                  onClick={() =>
                    onUpdateState((prev) => ({
                      ...prev,
                      preset: 'all',
                      minDeliveryProb: prev.minDeliveryProb === 0.6 ? null : 0.6,
                    }))
                  }
                >
                  Delivery prob ≥ 60%
                </button>
                <button
                  type="button"
                  className={`sc-pill-btn${state.minDeliveryPct === 50 ? ' active' : ''}`}
                  onClick={() =>
                    onUpdateState((prev) => ({
                      ...prev,
                      preset: 'all',
                      minDeliveryPct: prev.minDeliveryPct === 50 ? null : 50,
                    }))
                  }
                >
                  Observed delivery ≥ 50%
                </button>
                <button
                  type="button"
                  className={`sc-pill-btn${state.breakoutOnly ? ' active' : ''}`}
                  onClick={() =>
                    onUpdateState((prev) => ({
                      ...prev,
                      preset: 'all',
                      breakoutOnly: !prev.breakoutOnly,
                    }))
                  }
                >
                  Unusual activity
                </button>
              </div>
            </div>
            <span className="sc-vwidget-note">
              Separates observed session delivery % from 21d predicted delivery-event probability. Delivery is not equated with institutional buying.
            </span>
          </div>
        </div>
      )}
    </section>
  )
}
