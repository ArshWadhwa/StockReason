import { useId, useMemo } from 'react'
import { swings } from '../copy'
import { fixed, ordinal, pct, priceInr, probability, share, signed, traded, valid } from '../format'
import { median } from '../quantMetrics'
import type { Prediction } from '../predictionTypes'
import { hideFund, swing, type Row } from '../selectors'
import { StockHeading } from './StockHeading'
import { classifyLiquidityRisk, percentileOf } from './stockMetrics'

export function PredictiveIntelligenceRow({
  row,
  cohortRows,
  medianDailyRms,
  medianDownsideFloor,
  predictions,
}: {
  row: Partial<Pick<Row, 'volatility_warning' | 'daily_rms_return' | 'vol_20d' | 'vol_60d' |
    'raw_return_floor' | 'close' | 'liquidity_probability' | 'delivery_pct' | 'overnight_volatility' |
    'settlement_delivery_probability' | 'volatility_percentile' | 'breakout_watch' | 'turnover_value' | 'volume_ratio'>>
  cohortRows: Row[]
  medianDailyRms: number | null | undefined
  medianDownsideFloor: number | null | undefined
  predictions: Prediction | undefined
}) {
  const uid = useId()
  const quarantined = Boolean(row.volatility_warning)

  // 1. Volatility calculations
  const volRegime = swing(row)
  const expectedRms = !quarantined && valid(row.daily_rms_return) ? row.daily_rms_return : null
  const obs20d = !quarantined && valid(row.vol_20d) ? row.vol_20d / Math.sqrt(252) : null
  const obs60d = !quarantined && valid(row.vol_60d) ? row.vol_60d / Math.sqrt(252) : null
  const medRms = valid(medianDailyRms) ? medianDailyRms : null
  const maxVolBar = Math.max(0.01, expectedRms ?? 0, obs20d ?? 0, obs60d ?? 0, medRms ?? 0) * 1.12

  // 2. Downside calculations (actual cohort distribution for background)
  const floorVal = !quarantined && valid(row.raw_return_floor) ? row.raw_return_floor : null
  const impliedPrice =
    floorVal !== null && valid(row.close) && row.close > 0 ? row.close * (1 + floorVal) : null
  const downsideStats = useMemo(() => {
    const vals = cohortRows
      .filter((r) => !r.volatility_warning && valid(r.raw_return_floor))
      .map((r) => r.raw_return_floor!)
      .sort((a, b) => a - b)
    const minF = vals.length ? Math.min(-0.25, vals[0]) : -0.3
    const maxF = vals.length ? Math.max(0, vals[vals.length - 1]) : 0
    const buckets = Array.from({ length: 24 }, (_, i) => {
      const lo = minF + (i / 24) * (maxF - minF)
      const hi = minF + ((i + 1) / 24) * (maxF - minF)
      return vals.filter((v) => v >= lo && (i === 23 ? v <= hi : v < hi)).length
    })
    const maxB = Math.max(1, ...buckets)
    const pctl = floorVal !== null ? percentileOf(floorVal, vals) : null
    return { minF, maxF, buckets, maxB, pctl }
  }, [cohortRows, floorVal])

  // 3. Liquidity calculations
  const liqProb = !quarantined && valid(row.liquidity_probability) ? row.liquidity_probability : null
  const liqBand = classifyLiquidityRisk(liqProb, quarantined)
  const liqThreshold = predictions?.modules.liquidity_regime.threshold

  const overnight = quarantined ? null : row.overnight_volatility
  const medianOvernight = useMemo(() => median(cohortRows.flatMap((r) =>
    !r.volatility_warning && !hideFund(r) && valid(r.overnight_volatility) ? [r.overnight_volatility] : [],
  )), [cohortRows])
  const overnightScale = Math.max(overnight ?? 0, medianOvernight ?? 0, 0.0001) * 1.12

  // Settlement delivery calculations
  const obsDeliv = valid(row.delivery_pct) ? row.delivery_pct : null
  const predDeliv = !quarantined && valid(row.settlement_delivery_probability) ? row.settlement_delivery_probability : null
  const delivCutoff = predictions?.modules.delivery_churn.threshold ?? 55.22

  return (
    <>
      {/* 1. EXPECTED / VOLATILITY */}
      <article className="st-card st-surf-yellow" aria-label="Expected Volatility">
        <StockHeading
          line1="EXPECTED"
          line2="VOLATILITY"
          right={
            volRegime !== null ? (
              <span style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--card-ink)' }}>
                {swings[volRegime]} · {Math.round(row.volatility_percentile ?? 0)}th
              </span>
            ) : null
          }
        />

        {quarantined ? (
          <div>
            <div className="st-sec-num">Under review</div>
            <p className="st-subline" style={{ marginTop: 6 }}>
              Withheld at split boundary. Observed and forecast volatility are paused.
            </p>
          </div>
        ) : (
          <>
            <div>
              <div className="st-hero-num">
                <span className="st-sign">±</span>
                {expectedRms !== null ? (expectedRms * 100).toFixed(2) : '—'}
                <span className="st-unit">% / day</span>
              </div>
              <div className="st-subline" style={{ marginTop: 4 }}>
                21-session expected daily RMS
              </div>
            </div>

            <div className="st-bar-list">
              {[
                ['Forecast RMS', expectedRms, false],
                ['Observed 20d', obs20d, true],
                ['Observed 60d', obs60d, true],
                ['Cohort median', medRms, true],
              ].map(([label, val, muted]) => (
                <div className="st-bar-row" key={String(label)}>
                  <span style={{ color: 'var(--card-muted)' }}>{label}</span>
                  <div className="st-bar-track">
                    {valid(val as number) && (
                      <div
                        className={`st-bar-fill${muted ? ' muted' : ''}`}
                        style={{ width: `${Math.min(100, ((val as number) / maxVolBar) * 100)}%` }}
                      />
                    )}
                  </div>
                  <strong style={{ textAlign: 'right' }}>{pct(val as number | null)}</strong>
                </div>
              ))}
            </div>

            <p className="st-subline">
              Non-directional expected RMS magnitude; not a guaranteed daily range.
            </p>
          </>
        )}
      </article>

      {/* 2. DOWNSIDE / OUTLOOK */}
      <article className="st-card st-surf-lavender" aria-label="Downside Outlook">
        <StockHeading
          line1="DOWNSIDE"
          line2="OUTLOOK"
          right={
            <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--card-muted)' }}>
              Forward val.
            </span>
          }
        />

        {quarantined ? (
          <div>
            <div className="st-sec-num">Under review</div>
            <p className="st-subline" style={{ marginTop: 6 }}>
              21-session downside quantile is withheld pending split reconciliation.
            </p>
          </div>
        ) : (
          <>
            <div>
              <div className="st-hero-num">
                {floorVal !== null ? signed(floorVal) : '—'}
              </div>
              <div className="st-subline" style={{ marginTop: 4 }}>
                {impliedPrice !== null
                  ? `Implied quantile ≈ ${priceInr(impliedPrice)} · 21 sessions`
                  : '21-session 10th-percentile return'}
              </div>
            </div>

            {/* Cohort distribution strip + selected stock vs cohort median markers */}
            {floorVal !== null && (
              <div>
                <svg viewBox="0 0 240 54" style={{ width: '100%', height: 'auto', display: 'block' }} aria-label="Downside quantile vs cohort">
                  {downsideStats.buckets.map((cnt, i) => {
                    const h = (cnt / downsideStats.maxB) * 30
                    return (
                      <rect
                        key={i}
                        x={i * 10 + 1}
                        y={34 - h}
                        width={7}
                        height={Math.max(2, h)}
                        rx={1.5}
                        fill="var(--card-ink)"
                        opacity={0.22}
                      />
                    )
                  })}
                  <line x1={0} x2={240} y1={36} y2={36} stroke="var(--card-line)" strokeWidth="1.5" />
                  {valid(medianDownsideFloor) && (
                    <g>
                      {(() => {
                        const mx = Math.max(
                          6,
                          Math.min(
                            234,
                            ((medianDownsideFloor - downsideStats.minF) / (downsideStats.maxF - downsideStats.minF)) * 240,
                          ),
                        )
                        return (
                          <>
                            <line x1={mx} x2={mx} y1={4} y2={40} stroke="var(--card-muted)" strokeDasharray="2 2" strokeWidth="1.4" />
                            <text x={mx} y={51} textAnchor="middle" fontSize="9.5" fill="var(--card-muted)">
                              Med {signed(medianDownsideFloor)}
                            </text>
                          </>
                        )
                      })()}
                    </g>
                  )}
                  {(() => {
                    const sx = Math.max(
                      6,
                      Math.min(
                        234,
                        ((floorVal - downsideStats.minF) / (downsideStats.maxF - downsideStats.minF)) * 240,
                      ),
                    )
                    return (
                      <circle cx={sx} cy={36} r={5} fill="var(--card-ink)" stroke="var(--st-surf-lavender)" strokeWidth="2" />
                    )
                  })()}
                </svg>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--card-muted)', marginTop: 2 }}>
                  <span>{signed(downsideStats.minF)}</span>
                  <span>
                    {downsideStats.pctl !== null ? `${ordinal(downsideStats.pctl)} pct` : ''}
                  </span>
                  <span>{signed(downsideStats.maxF)}</span>
                </div>
              </div>
            )}

            <p className="st-subline">
              10th-percentile estimate across cohort; not a maximum-loss guarantee.
            </p>
          </>
        )}
      </article>

      {/* 3. LIQUIDITY / RISK */}
      <article className="st-card st-surf-lime" aria-label="Liquidity Risk">
        <StockHeading
          line1="LIQUIDITY"
          line2="RISK"
          right={
            liqBand && (
              <span style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--card-ink)' }}>
                {liqBand.label} ({liqBand.range})
              </span>
            )
          }
        />

        {quarantined ? (
          <div>
            <div className="st-sec-num">Under review</div>
            <p className="st-subline" style={{ marginTop: 6 }}>
              Liquidity-impact probability is withheld at split boundary.
            </p>
          </div>
        ) : (
          <>
            <div className="st-hero-num">
              {liqProb !== null ? (liqProb * 100).toFixed(2) : '—'}
              <span className="st-unit">%</span>
            </div>

            {/* Semicircular Probability Gauge (30% & 60% documented band ticks) */}
            {liqProb !== null && (
              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                <svg viewBox="0 0 220 122" style={{ width: '100%', maxWidth: 220, height: 'auto' }} aria-label="Liquidity impact probability gauge">
                  <defs>
                    <pattern id={`${uid}-liq`} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                      <line x1="0" y1="0" x2="0" y2="5" stroke="var(--card-ink)" strokeWidth="1.5" strokeOpacity="0.22" />
                    </pattern>
                  </defs>
                  {/* Background full arc */}
                  <path
                    d="M 38 102 A 72 72 0 0 1 182 102"
                    fill="none"
                    stroke={`url(#${uid}-liq)`}
                    strokeWidth="14"
                    strokeLinecap="round"
                  />
                  {/* Active probability arc */}
                  {(() => {
                    const frac = Math.max(0, Math.min(1, liqProb))
                    const angle = Math.PI * (1 - frac)
                    const ex = 110 + 72 * Math.cos(angle)
                    const ey = 102 - 72 * Math.sin(angle)
                    return (
                      <path
                        d={`M 38 102 A 72 72 0 0 1 ${ex.toFixed(1)} ${ey.toFixed(1)}`}
                        fill="none"
                        stroke="var(--card-ink)"
                        strokeWidth="14"
                        strokeLinecap="round"
                      />
                    )
                  })()}
                  {/* 30% & 60% threshold ticks & outer labels */}
                  {[
                    { t: 0.3, label: '30%', anchor: 'end' as const },
                    { t: 0.6, label: '60%', anchor: 'start' as const },
                  ].map(({ t, label, anchor }) => {
                    const a = Math.PI * (1 - t)
                    const x1 = 110 + 63 * Math.cos(a)
                    const y1 = 102 - 63 * Math.sin(a)
                    const x2 = 110 + 82 * Math.cos(a)
                    const y2 = 102 - 82 * Math.sin(a)
                    const lx = 110 + 88 * Math.cos(a)
                    const ly = 102 - 88 * Math.sin(a)
                    return (
                      <g key={t}>
                        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--card-ink)" strokeWidth="1.6" strokeOpacity={0.55} />
                        <text x={lx} y={ly} textAnchor={anchor} dominantBaseline="middle" fontSize="9.5" fontWeight="600" fill="var(--card-muted)">
                          {label}
                        </text>
                      </g>
                    )
                  })}
                  <text x="38" y="120" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--card-muted)">0%</text>
                  <text x="182" y="120" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--card-muted)">100%</text>
                </svg>
              </div>
            )}

            <div className="st-kv-grid">
              <div className="st-kv">
                <span className="st-kv-label">Liquidity Risk</span>
                <span className="st-kv-val">{probability(liqProb) ?? '—'}</span>
              </div>
              <div className="st-kv">
                <span className="st-kv-label">Horizon</span>
                <span className="st-kv-val">21 sessions</span>
              </div>
            </div>

            <p className="st-subline">
              Probability of elevated cost impact ({valid(liqThreshold) ? `${fixed(liqThreshold, 2)}×` : 'documented'} threshold), not trading cost %.
            </p>
          </>
        )}
      </article>

      {valid(overnight) && (
        <article className="st-card st-surf-blue" aria-label="Overnight Swing Volatility">
          <StockHeading line1="OVERNIGHT SWING" line2="VOLATILITY" right={<span className="st-subline">21 sessions</span>} />
          <div>
            <div className="st-hero-num">
              <span className="st-sign">±</span>
              {fixed(overnight * 100)}
              <span className="st-unit">% / day</span>
            </div>
            <div className="st-subline">Expected close-to-next-open swing</div>
          </div>
          {medianOvernight !== null && (
            <div className="st-bar-list" aria-label="Overnight forecast against cohort median">
              {[{ label: 'Stock forecast', value: overnight }, { label: 'Cohort median', value: medianOvernight }].map(
                ({ label, value }, index) => (
                  <div className="st-bar-row" key={label}>
                    <span>{label}</span>
                    <div className="st-bar-track">
                      <div className={`st-bar-fill${index === 1 ? ' muted' : ''}`} style={{ width: `${value / overnightScale * 100}%` }} />
                    </div>
                    <strong>{pct(value)}</strong>
                  </div>
                ),
              )}
            </div>
          )}
          <p className="st-subline">Predicted RMS magnitude of overnight price moves across the next 21 sessions.</p>
        </article>
      )}

      <article className="st-card st-surf-cream" aria-label="Settlement Delivery">
        <StockHeading
          line1="SETTLEMENT"
          line2="DELIVERY"
          right={
            row.breakout_watch ? (
              <span style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--card-ink)' }}>
                Breakout watch
              </span>
            ) : null
          }
        />

        <div className="st-kv-grid">
          <div className="st-kv">
            <span className="st-kv-label">Observed delivery</span>
            <span className="st-hero-num" style={{ fontSize: 32 }}>
              {obsDeliv !== null ? obsDeliv.toFixed(1) : '—'}
              <span className="st-unit">%</span>
            </span>
          </div>
          <div className="st-kv">
            <span className="st-kv-label">21d high-deliv prob</span>
            <span className="st-hero-num" style={{ fontSize: 32 }}>
              {predDeliv !== null ? (predDeliv * 100).toFixed(1) : '—'}
              <span className="st-unit">%</span>
            </span>
          </div>
        </div>

        {/* Distinct bars for Observed Delivery Share vs Predicted High-Delivery Probability */}
        <div className="st-bar-list">
          <div className="st-bar-row" style={{ gridTemplateColumns: '94px minmax(0, 1fr) 48px' }}>
            <span style={{ color: 'var(--card-muted)' }}>Observed share</span>
            <div className="st-bar-track">
              {obsDeliv !== null && (
                <div className="st-bar-fill" style={{ width: `${Math.min(100, obsDeliv)}%` }} />
              )}
            </div>
            <strong style={{ textAlign: 'right' }}>{share(obsDeliv) ?? '—'}</strong>
          </div>
          <div className="st-bar-row" style={{ gridTemplateColumns: '94px minmax(0, 1fr) 48px' }}>
            <span style={{ color: 'var(--card-muted)' }}>Forecast prob</span>
            <div className="st-bar-track">
              {predDeliv !== null && (
                <div className="st-bar-fill muted" style={{ width: `${Math.min(100, predDeliv * 100)}%` }} />
              )}
            </div>
            <strong style={{ textAlign: 'right' }}>{probability(predDeliv) ?? '—'}</strong>
          </div>
        </div>

        <div className="st-kv-grid">
          <div className="st-kv">
            <span className="st-kv-label">Traded value</span>
            <span className="st-kv-val">{traded(row.turnover_value) ?? '—'}</span>
          </div>
          <div className="st-kv">
            <span className="st-kv-label">Relative volume</span>
            <span className="st-kv-val">{valid(row.volume_ratio) ? `${fixed(row.volume_ratio, 2)}×` : '—'}</span>
          </div>
        </div>

        <p className="st-subline">
          Observed session delivery vs 21d probability of exceeding {fixed(delivCutoff, 1)}%. Not institutional flow.
        </p>
      </article>
    </>
  )
}
