import { X } from 'lucide-react'
import { useEffect } from 'react'
import { count } from '../format'
import type { ScreenerFilterState } from './screenerFilters'

interface AdvancedFilterDrawerProps {
  open: boolean
  state: ScreenerFilterState
  matchingCount: number
  hiddenFundsCount: number
  onClose: () => void
  onUpdateState: (updater: (prev: ScreenerFilterState) => ScreenerFilterState) => void
  onResetAll: () => void
}

function parseOptionalNumber(raw: string, scale = 1): number | null {
  if (raw.trim() === '') return null
  const n = Number(raw)
  return Number.isFinite(n) ? n / scale : null
}

function fmtInput(val: number | null, scale = 1): string {
  if (val == null) return ''
  return String(Number((val * scale).toFixed(2)))
}

export function AdvancedFilterDrawer({
  open,
  state,
  matchingCount,
  hiddenFundsCount,
  onClose,
  onUpdateState,
  onResetAll,
}: AdvancedFilterDrawerProps) {
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null

  return (
    <div
      className="sc-drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Advanced Stock Filters"
      onClick={onClose}
    >
      <aside className="sc-drawer" onClick={(e) => e.stopPropagation()}>
        <div className="sc-drawer-head">
          <div>
            <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700 }}>Advanced Filters</h2>
            <span style={{ fontSize: 12, color: 'var(--sc-muted-white)' }}>
              {count(matchingCount)} matching stocks
            </span>
          </div>
          <button
            type="button"
            className="sc-icon-btn"
            aria-label="Close Advanced Filters"
            onClick={onClose}
          >
            <X size={16} />
          </button>
        </div>

        <div className="sc-drawer-body">
          {/* 1. Ranking */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Ranking</span>
              <span>Relative return cohort</span>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {[5, 4, 3, 2, 1].map((q) => {
                const active = state.quintiles.includes(q)
                return (
                  <button
                    key={q}
                    type="button"
                    className={`sc-pill-btn${active ? ' active' : ''}`}
                    onClick={() =>
                      onUpdateState((prev) => ({
                        ...prev,
                        preset: 'all',
                        quintiles: active
                          ? prev.quintiles.filter((x) => x !== q)
                          : [...prev.quintiles, q],
                      }))
                    }
                  >
                    {q === 5 ? 'Q5 (Top 20%)' : `Q${q}`}
                  </button>
                )
              })}
            </div>
            <div className="sc-field-grid">
              <label className="sc-input-label">
                Min Rank #
                <input
                  type="number"
                  min={1}
                  placeholder="1"
                  value={fmtInput(state.minRank)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, preset: 'all', minRank: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Max Rank #
                <input
                  type="number"
                  min={1}
                  placeholder="400"
                  value={fmtInput(state.maxRank)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, preset: 'all', maxRank: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Min Rank Percentile (%)
                <input
                  type="number"
                  min={0}
                  max={100}
                  placeholder="0"
                  value={fmtInput(state.minRankPct)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, preset: 'all', minRankPct: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Rank Movement
                <select
                  value={state.rankMove}
                  onChange={(e) =>
                    onUpdateState((p) => ({
                      ...p,
                      preset: 'all',
                      rankMove: e.target.value as ScreenerFilterState['rankMove'],
                    }))
                  }
                >
                  <option value="all">Any movement</option>
                  <option value="up">Moved up (improved)</option>
                  <option value="down">Moved down</option>
                </select>
              </label>
            </div>
          </div>

          {/* 2. Price & Performance */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Price &amp; Performance</span>
              <span>Verified close &amp; trailing returns</span>
            </div>
            <div className="sc-field-grid">
              <label className="sc-input-label">
                Min Close (₹)
                <input
                  type="number"
                  min={0}
                  placeholder="20"
                  value={fmtInput(state.minClose)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minClose: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Max Close (₹)
                <input
                  type="number"
                  min={0}
                  placeholder="Any"
                  value={fmtInput(state.maxClose)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, maxClose: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Min 1M Return (%)
                <input
                  type="number"
                  placeholder="-10"
                  value={fmtInput(state.minRet21d, 100)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minRet21d: parseOptionalNumber(e.target.value, 100) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Min 3M Return (%)
                <input
                  type="number"
                  placeholder="-20"
                  value={fmtInput(state.minRet63d, 100)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minRet63d: parseOptionalNumber(e.target.value, 100) }))
                  }
                />
              </label>
            </div>
          </div>

          {/* 3. Volatility & Downside */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Volatility &amp; Downside</span>
              <span>21-session primary &amp; quantile</span>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {[
                { band: 0 as const, label: 'Calm (≤25)' },
                { band: 1 as const, label: 'Normal (25–75)' },
                { band: 2 as const, label: 'Turbulent (≥75)' },
              ].map((b) => {
                const active = state.swingBands.includes(b.band)
                return (
                  <button
                    key={b.band}
                    type="button"
                    className={`sc-pill-btn${active ? ' active' : ''}`}
                    onClick={() =>
                      onUpdateState((prev) => ({
                        ...prev,
                        preset: 'all',
                        swingBands: active
                          ? prev.swingBands.filter((x) => x !== b.band)
                          : [...prev.swingBands, b.band],
                      }))
                    }
                  >
                    {b.label}
                  </button>
                )
              })}
            </div>
            <div className="sc-field-grid">
              <label className="sc-input-label">
                Max Expected RMS (%/day)
                <input
                  type="number"
                  min={0.5}
                  step={0.1}
                  placeholder="2.5"
                  value={fmtInput(state.maxRms, 100)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, maxRms: parseOptionalNumber(e.target.value, 100) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Downside no worse than (%)
                <input
                  type="number"
                  max={0}
                  step={1}
                  placeholder="-10"
                  value={fmtInput(state.minFloor, 100)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minFloor: parseOptionalNumber(e.target.value, 100) }))
                  }
                />
              </label>
            </div>
          </div>

          {/* 4. Trading Impact */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Trading Impact</span>
              <span>Liquidity regime probability</span>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {[
                { band: 0 as const, label: 'Lower (<30%)' },
                { band: 1 as const, label: 'Intermediate (30–60%)' },
                { band: 2 as const, label: 'Higher (>60%)' },
              ].map((b) => {
                const active = state.costBands.includes(b.band)
                return (
                  <button
                    key={b.band}
                    type="button"
                    className={`sc-pill-btn${active ? ' active' : ''}`}
                    onClick={() =>
                      onUpdateState((prev) => ({
                        ...prev,
                        preset: 'all',
                        costBands: active
                          ? prev.costBands.filter((x) => x !== b.band)
                          : [...prev.costBands, b.band],
                      }))
                    }
                  >
                    {b.label}
                  </button>
                )
              })}
            </div>
            <label className="sc-input-label">
              Max Impact Probability (%)
              <input
                type="number"
                min={1}
                max={100}
                placeholder="30"
                value={fmtInput(state.maxCostProb, 100)}
                onChange={(e) =>
                  onUpdateState((p) => ({ ...p, maxCostProb: parseOptionalNumber(e.target.value, 100) }))
                }
              />
            </label>
          </div>

          {/* 5. Trading & Settlement Delivery */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Trading &amp; Delivery</span>
              <span>Volume &amp; settlement</span>
            </div>
            <div className="sc-field-grid">
              <label className="sc-input-label">
                Min Volume Ratio (× 60d avg)
                <input
                  type="number"
                  min={0}
                  step={0.5}
                  placeholder="2.0"
                  value={fmtInput(state.minVolRatio)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minVolRatio: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Min Observed Delivery (%)
                <input
                  type="number"
                  min={0}
                  max={100}
                  placeholder="50"
                  value={fmtInput(state.minDeliveryPct)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minDeliveryPct: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Min Predicted Delivery Prob (%)
                <input
                  type="number"
                  min={0}
                  max={100}
                  placeholder="60"
                  value={fmtInput(state.minDeliveryProb, 100)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minDeliveryProb: parseOptionalNumber(e.target.value, 100) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Min Traded Value (₹ Cr)
                <input
                  type="number"
                  min={0}
                  placeholder="10"
                  value={fmtInput(state.minTurnoverCr)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minTurnoverCr: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
            </div>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={state.breakoutOnly}
                onChange={(e) =>
                  onUpdateState((p) => ({ ...p, breakoutOnly: e.target.checked }))
                }
              />
              <span>Unusual activity only (Vol ≥ 2× &amp; Delivery prob &lt; 50%)</span>
            </label>
          </div>

          {/* 6. Ownership */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Ownership</span>
              <span>Supported screener fields</span>
            </div>
            <div className="sc-field-grid">
              <label className="sc-input-label">
                Min Promoter (%)
                <input
                  type="number"
                  min={0}
                  max={100}
                  placeholder="Any"
                  value={fmtInput(state.minPromoterPct)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minPromoterPct: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Min FII (%)
                <input
                  type="number"
                  min={0}
                  max={100}
                  placeholder="Any"
                  value={fmtInput(state.minFiiPct)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, minFiiPct: parseOptionalNumber(e.target.value) }))
                  }
                />
              </label>
            </div>
          </div>

          {/* 7. Experimental Research */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Experimental Research</span>
              <span className="sc-warn">Not used for ranking</span>
            </div>
            <div className="sc-field-grid">
              <label className="sc-input-label">
                Max 1d Gap Risk Prob (%)
                <input
                  type="number"
                  min={0}
                  max={100}
                  placeholder="Any"
                  value={fmtInput(state.maxGap1d, 100)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, maxGap1d: parseOptionalNumber(e.target.value, 100) }))
                  }
                />
              </label>
              <label className="sc-input-label">
                Max 21d Gap Regime Prob (%)
                <input
                  type="number"
                  min={0}
                  max={100}
                  placeholder="Any"
                  value={fmtInput(state.maxGap21d, 100)}
                  onChange={(e) =>
                    onUpdateState((p) => ({ ...p, maxGap21d: parseOptionalNumber(e.target.value, 100) }))
                  }
                />
              </label>
            </div>
          </div>

          {/* 8. Data Availability */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Data Availability</span>
              <span>Eligibility &amp; quarantine</span>
            </div>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={state.includeFunds}
                onChange={(e) =>
                  onUpdateState((p) => ({ ...p, includeFunds: e.target.checked }))
                }
              />
              <span>Include funds &amp; ETFs ({hiddenFundsCount} in universe)</span>
            </label>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={state.quarantineOnly}
                onChange={(e) =>
                  onUpdateState((p) => ({ ...p, quarantineOnly: e.target.checked }))
                }
              />
              <span>Quarantined listings only (split / corporate action review)</span>
            </label>
            <label className="sc-input-label">
              Missing / Flagged Estimates
              <select
                value={state.missingMode}
                onChange={(e) =>
                  onUpdateState((p) => ({
                    ...p,
                    missingMode: e.target.value as ScreenerFilterState['missingMode'],
                  }))
                }
              >
                <option value="include">Include all listings</option>
                <option value="exclude">Complete estimates only</option>
                <option value="only">Missing or flagged only</option>
              </select>
            </label>
          </div>
        </div>

        <div className="sc-drawer-foot">
          <button
            type="button"
            className="sc-btn"
            onClick={() => {
              onResetAll()
              onClose()
            }}
          >
            Reset All
          </button>
          <button type="button" className="sc-btn sc-btn-primary" onClick={onClose}>
            Show {count(matchingCount)} stocks
          </button>
        </div>
      </aside>
    </div>
  )
}
