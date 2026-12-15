import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { usePortfolioExposure } from '../portfolioExposure'
import { change, count, wholeInr } from '../format'

const weightColors = ['#15181c', '#3b66f5', '#0e9f6e', '#d97706', '#64748b']

export function PositionExposureWidget() {
  const exposure = usePortfolioExposure()
  const hasSized = exposure.totalValue > 0 && exposure.positions.length > 0

  return (
    <article className="sr-widget sr-span-5 sr-exposure-widget" aria-label="Risk and Position Exposure">
      <div className="sr-widget-head">
        <div>
          <h2 className="sr-widget-title">Risk &amp; Position Exposure</h2>
          <p className="sr-widget-sub">
            {hasSized
              ? `${count(exposure.sizedCount)} sized of ${count(exposure.watchCount)} watched · Individual aggregation`
              : 'Personal position sizing & risk concentration'}
          </p>
        </div>
        <Link href="/watchlist" className="sr-icon-link" aria-label="Open My Stocks sizing">
          <ArrowUpRight size={15} />
        </Link>
      </div>

      {hasSized ? (
        <>
          <div className="sr-exposure-kpis">
            <div>
              <span className="sr-metric-label">Total tracked value</span>
              <strong className="sr-metric-lg sr-tabular">{wholeInr(exposure.totalValue)}</strong>
              <span className="sr-metric-note">
                21D return:{' '}
                <b style={{ color: (exposure.weightedRet21d ?? 0) >= 0 ? 'var(--positive)' : 'var(--danger)' }}>
                  {change(exposure.weightedRet21d) ?? '—'}
                </b>
              </span>
            </div>
            <div>
              <span className="sr-metric-label">Weighted daily RMS proxy</span>
              <strong className="sr-metric-md sr-tabular">
                {exposure.weightedDailyAmount !== null ? `±${wholeInr(exposure.weightedDailyAmount)}` : '—'}
              </strong>
              <span className="sr-metric-note">
                {exposure.weightedDailyRms !== null
                  ? `±${(exposure.weightedDailyRms * 100).toFixed(2)}% weighted avg`
                  : 'Coverage unavailable'}
              </span>
            </div>
            <div>
              <span className="sr-metric-label">Simultaneous 21D downside</span>
              <strong className="sr-metric-md sr-tabular" style={{ color: 'var(--danger)' }}>
                {exposure.simultaneousDownsideAmount !== null
                  ? '−' + wholeInr(Math.abs(exposure.simultaneousDownsideAmount))
                  : '—'}
              </strong>
              <span className="sr-metric-note">
                {exposure.simultaneousDownsidePct !== null
                  ? `${change(exposure.simultaneousDownsidePct)} · ${count(exposure.coveredRiskCount)} covered`
                  : 'No covered downside'}
              </span>
            </div>
          </div>

          <div className="sr-alloc-section">
            <div className="sr-subblock-head">
              <span>Verified position weights</span>
              <span>Top concentration: {(exposure.positions[0].weight * 100).toFixed(1)}%</span>
            </div>
            <div className="sr-seg-bar" role="img" aria-label="Position weight allocation">
              {exposure.positions.slice(0, 5).map((p, idx) => (
                <span
                  key={p.symbol}
                  style={{
                    flex: Math.max(0.02, p.weight),
                    background: weightColors[idx % weightColors.length],
                  }}
                  title={`${p.symbol}: ${(p.weight * 100).toFixed(1)}% (${wholeInr(p.value)})`}
                />
              ))}
            </div>
            <div className="sr-alloc-legend">
              {exposure.positions.slice(0, 4).map((p, idx) => (
                <span key={p.symbol}>
                  <i className="dot" style={{ background: weightColors[idx % weightColors.length] }} />
                  <b>{p.symbol}</b> {(p.weight * 100).toFixed(1)}%
                </span>
              ))}
              {exposure.positions.length > 4 && (
                <span>+{count(exposure.positions.length - 4)} more</span>
              )}
            </div>
          </div>

          <p className="sr-metric-note">
            Sum of individual stock-level estimates without cross-asset covariance; not a diversification-adjusted
            portfolio VaR or maximum-loss guarantee.
          </p>
        </>
      ) : (
        <div className="sr-exposure-empty">
          <p>
            {exposure.watchCount > 0
              ? `You have ${count(exposure.watchCount)} watched ${exposure.watchCount === 1 ? 'listing' : 'listings'} with no position amounts entered yet.`
              : 'No watched stocks or position sizes saved in this browser yet.'}
          </p>
          <Link href="/watchlist" className="sr-pill-cta">
            Size positions in My Stocks →
          </Link>
        </div>
      )}
    </article>
  )
}
