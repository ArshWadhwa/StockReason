import { useState } from 'react'
import { fixed, pct, probability, valid } from '../format'
import type { Prediction } from '../predictionTypes'
import { StockHeading } from './StockHeading'

export function ModelAgreementCard({
  predictions,
  quarantined,
}: {
  predictions: Prediction | undefined
  quarantined: boolean
}) {
  const [mode, setMode] = useState<'volatility' | 'liquidity'>('volatility')
  const m = predictions?.modules
  const ag = predictions?.agreement

  const volRows: [string, number | null | undefined, boolean][] = m
    ? [
        ['Pairwise primary', m.pairwise_risk_ranking.prediction, false],
        ['Huber + range', m.volatility_huber_range.prediction, false],
        ['Yang–Zhang', m.volatility_yz.prediction, false],
        ['Trailing 60d vol', m.pairwise_risk_ranking.baselines.vol60, true],
      ]
    : []

  const liqRows: [string, number | null | undefined, boolean][] = m
    ? [
        ['Primary liquidity', m.liquidity_regime.prediction, false],
        ['Challenger', m.liquidity_challenger.prediction, false],
        ['Logistic baseline', m.liquidity_regime.baselines.logistic, true],
        ['Calib. persistence', m.liquidity_regime.baselines.calibrated_persistence, true],
      ]
    : []

  const activeRows = mode === 'volatility' ? volRows : liqRows
  const maxVal =
    mode === 'liquidity'
      ? 1
      : Math.max(0.01, ...activeRows.map((r) => (valid(r[1]) ? r[1] : 0))) * 1.15
  const currentAgreement = mode === 'volatility' ? ag?.volatility : ag?.liquidity

  return (
    <article className="st-card st-surf-white st-span-4" aria-label="Model Agreement">
      <StockHeading
        line1="MODEL"
        line2="AGREEMENT"
        right={
          <div className="st-seg-bar" role="group" aria-label="Model agreement domain">
            <button
              type="button"
              aria-pressed={mode === 'volatility'}
              onClick={() => setMode('volatility')}
            >
              Volatility
            </button>
            <button
              type="button"
              aria-pressed={mode === 'liquidity'}
              onClick={() => setMode('liquidity')}
            >
              Liquidity
            </button>
          </div>
        }
      />

      {quarantined ? (
        <div>
          <div className="st-sec-num">Withheld</div>
          <p className="st-subline" style={{ marginTop: 6 }}>
            Model consensus is withheld while the split boundary is under review.
          </p>
        </div>
      ) : (
        <>
          <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 10 }}>
            <div>
              <div className="st-sec-num" style={{ fontSize: 28 }}>
                {currentAgreement ? `${(currentAgreement.spread * 100).toFixed(2)} pp` : '—'}
              </div>
              <div className="st-subline">
                {currentAgreement
                  ? currentAgreement.level === 'close'
                    ? `Closely agree (≤ ${fixed(currentAgreement.tolerance * 100, 1)} pp)`
                    : `Divergent (> ${fixed(currentAgreement.tolerance * 100, 1)} pp)`
                  : 'Spread unavailable'}
              </div>
            </div>
            <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--card-muted)' }}>
              {mode === 'volatility' ? 'Daily RMS %' : 'Impact prob %'}
            </span>
          </div>

          <div className="st-bar-list">
            {activeRows.map(([label, val, isBaseline]) => (
              <div className="st-bar-row" key={label}>
                <span style={{ color: 'var(--card-muted)' }}>{label}</span>
                <div className="st-bar-track">
                  {valid(val) && (
                    <div
                      className={`st-bar-fill${isBaseline ? ' muted' : ''}`}
                      style={{ width: `${Math.min(100, (val / maxVal) * 100)}%` }}
                    />
                  )}
                </div>
                <strong style={{ textAlign: 'right' }}>
                  {mode === 'volatility' ? pct(val) : probability(val) ?? '—'}
                </strong>
              </div>
            ))}
          </div>

          <p className="st-subline">
            Stock-level forecast spread across models measuring the same target; distinct from universe-wide AUC or pairwise accuracy.
          </p>
        </>
      )}
    </article>
  )
}
