import { Bookmark, Check, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { count, valid } from '../format'
import { type Row } from '../selectors'
import type { SavedPreset } from './presetStorage'
import type { DiscoveryCounts, ScreenerFilterState, ScreenerPreset } from './screenerFilters'

interface DiscoveryPresetsProps {
  pool: Row[]
  counts: DiscoveryCounts
  state: ScreenerFilterState
  savedPresets: SavedPreset[]
  onSelectPreset: (preset: ScreenerPreset) => void
  onSelectSwingBand: (band: 0 | 1 | 2) => void
  onApplySavedPreset: (preset: SavedPreset) => void
  onDeleteSavedPreset: (id: string) => void
}

function Heading({ l1, l2 }: { l1: string; l2: string }) {
  return (
    <div className="sc-whead">
      <h2 className="sc-whead-title">
        <span className="sc-whead-l1">{l1}</span>
        <span className="sc-whead-l2">{l2}</span>
      </h2>
    </div>
  )
}

export function DiscoveryPresets({
  pool,
  counts,
  state,
  savedPresets,
  onSelectPreset,
  onSelectSwingBand,
  onApplySavedPreset,
  onDeleteSavedPreset,
}: DiscoveryPresetsProps) {
  const [savedOpen, setSavedOpen] = useState(false)

  // Miniature scatter points for Widget 03 (deterministic sample up to 60 points for fast render)
  const scatterSample = pool
    .filter((r) => !r.volatility_warning && valid(r.volatility_percentile) && valid(r.percentile))
    .filter((_, idx, arr) => arr.length <= 70 || idx % Math.ceil(arr.length / 70) === 0)
    .slice(0, 70)

  // Activity sample for Widget 04 (sorted by volume_ratio desc, top 16)
  const activitySample = pool
    .filter((r) => valid(r.volume_ratio) && valid(r.settlement_delivery_probability))
    .slice()
    .sort((a, b) => (b.volume_ratio ?? 0) - (a.volume_ratio ?? 0))
    .slice(0, 14)

  const maxQuintileCount = Math.max(1, ...counts.quintileCounts.map((q) => q.count))
  const maxSwingCount = Math.max(1, counts.calmCount, counts.normalCount, counts.turbulentCount)

  return (
    <section aria-label="Discovery Presets" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div className="sc-discovery-grid">
        {/* Widget 01 — Return Rank Leaders (Soft Lemon) */}
        <button
          type="button"
          className={`sc-dcard lemon${state.preset === 'top' ? ' active' : ''}`}
          aria-pressed={state.preset === 'top'}
          onClick={() => onSelectPreset(state.preset === 'top' ? 'all' : 'top')}
        >
          <Heading l1="RETURN RANK" l2="LEADERS" />
          <div className="sc-dcard-body">
            <span className="sc-dcard-num">{count(counts.topLeadersCount)}</span>
            <svg width="88" height="44" viewBox="0 0 88 44" aria-hidden="true">
              {counts.quintileCounts.map((q, idx) => {
                const h = Math.max(6, Math.round((q.count / maxQuintileCount) * 38))
                const isTop = q.quintile === 5
                return (
                  <rect
                    key={q.quintile}
                    x={idx * 17 + 2}
                    y={42 - h}
                    width="13"
                    height={h}
                    rx="3"
                    fill="currentColor"
                    opacity={isTop ? 0.95 : 0.24}
                  />
                )
              })}
            </svg>
          </div>
          <span className="sc-dcard-foot">
            Top 20% relative-return group (Q5). Relative rank, not a buy call.
          </span>
        </button>

        {/* Widget 02 — Lower Volatility (Pale Mint) */}
        <div
          role="button"
          tabIndex={0}
          className={`sc-dcard mint${
            state.preset === 'calm' || (state.swingBands.length === 1 && state.swingBands[0] === 0)
              ? ' active'
              : ''
          }`}
          aria-pressed={state.preset === 'calm'}
          onClick={() => onSelectPreset(state.preset === 'calm' ? 'all' : 'calm')}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              onSelectPreset(state.preset === 'calm' ? 'all' : 'calm')
            }
          }}
        >
          <Heading l1="LOWER" l2="VOLATILITY" />
          <div className="sc-dcard-body">
            <span className="sc-dcard-num">{count(counts.calmCount)}</span>
            <div
              style={{ display: 'flex', alignItems: 'flex-end', gap: 5, height: 44 }}
              onClick={(e) => e.stopPropagation()}
            >
              {[
                { band: 0 as const, label: 'Calm', n: counts.calmCount },
                { band: 1 as const, label: 'Norm', n: counts.normalCount },
                { band: 2 as const, label: 'Turb', n: counts.turbulentCount },
              ].map((b) => {
                const h = Math.max(10, Math.round((b.n / maxSwingCount) * 38))
                const selected =
                  state.swingBands.includes(b.band) ||
                  (b.band === 0 && state.preset === 'calm') ||
                  (b.band === 2 && state.preset === 'turbulent')
                return (
                  <button
                    key={b.band}
                    type="button"
                    title={`${b.label}: ${count(b.n)} stocks`}
                    aria-label={`Filter ${b.label} volatility (${b.n})`}
                    onClick={() => onSelectSwingBand(b.band)}
                    style={{
                      width: 22,
                      height: h,
                      borderRadius: 4,
                      border: 'none',
                      cursor: 'pointer',
                      background: 'currentColor',
                      opacity: selected ? 0.95 : b.band === 0 ? 0.72 : 0.25,
                      padding: 0,
                    }}
                  />
                )
              })}
            </div>
          </div>
          <span className="sc-dcard-foot">
            Calm regime (≤25th pct). Click bars for Calm, Normal, or Turbulent.
          </span>
        </div>

        {/* Widget 03 — Rank & Risk Discovery (Neutral White) */}
        <button
          type="button"
          className={`sc-dcard white${state.preset === 'calmer' ? ' active' : ''}`}
          aria-pressed={state.preset === 'calmer'}
          onClick={() => onSelectPreset(state.preset === 'calmer' ? 'all' : 'calmer')}
        >
          <Heading l1="RANK & RISK" l2="DISCOVERY" />
          <div className="sc-dcard-body">
            <span className="sc-dcard-num">{count(counts.calmerDiscoveryCount)}</span>
            <svg width="92" height="46" viewBox="0 0 92 46" aria-hidden="true">
              {/* Highlighted matching region: volPct <= 50 (left half), rankPct >= 80 (top 20%) */}
              <rect
                x="1"
                y="1"
                width="45"
                height="12"
                rx="3"
                fill="var(--sc-pos)"
                opacity="0.22"
              />
              <line x1="46" y1="1" x2="46" y2="45" stroke="currentColor" strokeOpacity="0.15" strokeDasharray="2 2" />
              <line x1="1" y1="13" x2="91" y2="13" stroke="currentColor" strokeOpacity="0.15" strokeDasharray="2 2" />
              {scatterSample.map((r) => {
                const x = 2 + ((r.volatility_percentile ?? 50) / 100) * 88
                const y = 44 - ((r.percentile ?? 50) / 100) * 42
                const inBox = (r.volatility_percentile ?? 100) <= 50 && r.quintile === 5
                return (
                  <circle
                    key={r.symbol}
                    cx={x}
                    cy={y}
                    r={inBox ? 2.1 : 1.5}
                    fill={inBox ? 'var(--sc-pos)' : 'currentColor'}
                    opacity={inBox ? 0.9 : 0.22}
                  />
                )
              })}
            </svg>
          </div>
          <span className="sc-dcard-foot">
            Q5 rank + vol ≤50th pct + &lt;30% impact prob + complete history.
          </span>
        </button>

        {/* Widget 04 — Unusual Trading Activity (Warm Sand) */}
        <button
          type="button"
          className={`sc-dcard sand${state.preset === 'volume' ? ' active' : ''}`}
          aria-pressed={state.preset === 'volume'}
          onClick={() => onSelectPreset(state.preset === 'volume' ? 'all' : 'volume')}
        >
          <Heading l1="UNUSUAL" l2="TRADING ACTIVITY" />
          <div className="sc-dcard-body">
            <span className="sc-dcard-num">{count(counts.unusualActivityCount)}</span>
            <svg width="88" height="44" viewBox="0 0 88 44" aria-hidden="true">
              {activitySample.map((r, i) => {
                const x = i * 6 + 3
                const vr = Math.min(6, r.volume_ratio ?? 0)
                const h = Math.max(5, Math.round((vr / 6) * 38))
                const flagged = r.breakout_watch === true
                return (
                  <rect
                    key={r.symbol}
                    x={x}
                    y={42 - h}
                    width="4"
                    height={h}
                    rx="2"
                    fill="currentColor"
                    opacity={flagged ? 0.95 : 0.25}
                  />
                )
              })}
            </svg>
          </div>
          <span className="sc-dcard-foot">
            Volume ≥2× 60d avg &amp; delivery prob &lt;50% (not a breakout guarantee).
          </span>
        </button>
      </div>

      {/* Secondary Presets + Local Saved Presets */}
      <div className="sc-secondary-presets">
        <div className="sc-preset-strip" role="group" aria-label="Secondary presets">
          <button
            type="button"
            className={`sc-pill-btn${state.preset === 'all' ? ' active' : ''}`}
            onClick={() => onSelectPreset('all')}
          >
            <span>All listings</span>
            <span className="sc-pill-num">{count(counts.basePoolCount)}</span>
          </button>
          <button
            type="button"
            className={`sc-pill-btn${state.preset === 'turbulent' ? ' active' : ''}`}
            onClick={() => onSelectPreset(state.preset === 'turbulent' ? 'all' : 'turbulent')}
          >
            <span>Turbulent stocks</span>
            <span className="sc-pill-num">{count(counts.turbulentCount)}</span>
          </button>
          <button
            type="button"
            className={`sc-pill-btn${state.preset === 'high' ? ' active' : ''}`}
            onClick={() => onSelectPreset(state.preset === 'high' ? 'all' : 'high')}
          >
            <span>Elevated trading-impact risk</span>
            <span className="sc-pill-num">{count(counts.highCostCount)}</span>
          </button>
          <button
            type="button"
            className={`sc-pill-btn${state.preset === 'missing' ? ' active' : ''}`}
            onClick={() => onSelectPreset(state.preset === 'missing' ? 'all' : 'missing')}
          >
            <span>Missing or flagged</span>
            <span className="sc-pill-num">{count(counts.missingFlaggedCount)}</span>
          </button>
        </div>

        <div className="sc-menu-wrap">
          <button
            type="button"
            className="sc-pill-btn"
            aria-expanded={savedOpen}
            onClick={() => setSavedOpen((v) => !v)}
          >
            <Bookmark size={13} />
            <span>Saved presets ({savedPresets.length})</span>
          </button>
          {savedOpen && (
            <div className="sc-dropdown" style={{ minWidth: 260 }}>
              <div style={{ padding: '6px 10px', fontSize: 11.5, color: 'var(--sc-muted-white)' }}>
                Stored locally in this browser.
              </div>
              {savedPresets.length === 0 ? (
                <div style={{ padding: '8px 10px', fontSize: 12.5, color: 'var(--sc-muted-white)' }}>
                  No saved presets yet. Apply filters and click &ldquo;Save Preset&rdquo;.
                </div>
              ) : (
                savedPresets.map((sp) => (
                  <div
                    key={sp.id}
                    style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4 }}
                  >
                    <button
                      type="button"
                      className="sc-dropdown-item"
                      onClick={() => {
                        onApplySavedPreset(sp)
                        setSavedOpen(false)
                      }}
                    >
                      <span>{sp.name}</span>
                      <Check size={13} style={{ opacity: 0.5 }} />
                    </button>
                    <button
                      type="button"
                      className="sc-icon-btn"
                      aria-label={`Delete preset ${sp.name}`}
                      onClick={() => onDeleteSavedPreset(sp.id)}
                      style={{ flexShrink: 0, border: 'none' }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
