import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { useData } from '../client'
import type { RiskProof, Summary } from '../risk_first_data'
import { count, dateText, fixed, pct } from '../format'
import type { Cohort } from '../types'
import { WidgetHeading } from './WidgetHeading'

type EvidenceSummary = {
  start: string
  end: string
  baseline: Record<Cohort, { overall: { ic: number; spread: number; nonoverlap: number } }>
  baskets: {
    observed: {
      cohorts: Record<
        Cohort,
        {
          start: string
          end: string
          strategy: {
            beat_universe_median: { wins: number; periods: number; win_rate: number }
            beat_nifty_50: { wins: number; periods: number; win_rate: number }
          }
          random_equal_weight: {
            beat_universe_median: { wins: number; periods: number; win_rate: number }
            beat_nifty_50: { wins: number; periods: number; win_rate: number }
          }
        }
      >
    }
  }
}

export function ModelTrackRecordWidget({ cohort }: { cohort: Cohort }) {
  const [view, setView] = useState<'downside' | 'models' | 'ranking' | 'forward'>('downside')
  const risk = useData<RiskProof>('/risk-evidence')
  const evidence = useData<EvidenceSummary>('/evidence')
  const forward = useData<{ summary: Summary }>('/risk-forward')

  const r = risk.value?.data
  const ev = evidence.value?.data
  const basket = ev?.baskets.observed.cohorts[cohort]
  const overall = ev?.baseline[cohort]?.overall
  const fw = forward.value?.data.summary

  const matured = fw?.non_overlapping_matured_windows ?? 0
  const minWindows = fw?.minimum_windows_for_review ?? 6
  const covPct = r ? r.floor.data.coverage * 100 : 0
  const targetPct = r ? r.floor.data.target_coverage * 100 : 90
  const diffPts = covPct - targetPct

  // Semicircular gauge math (cx=90, cy=86, radius=70, 180 deg)
  const gR = 70
  const gCx = 90
  const gCy = 86
  const arcLen = Math.PI * gR
  const covDash = (Math.min(100, Math.max(0, covPct)) / 100) * arcLen
  const targetAngle = Math.PI * (1 - targetPct / 100)
  const tx1 = gCx + Math.cos(targetAngle) * (gR - 8)
  const ty1 = gCy - Math.sin(targetAngle) * (gR - 8)
  const tx2 = gCx + Math.cos(targetAngle) * (gR + 8)
  const ty2 = gCy - Math.sin(targetAngle) * (gR + 8)

  return (
    <article className="sr-card sr-track-card" aria-label="Model Track Record">
      <WidgetHeading
        line1="MODEL"
        line2="TRACK RECORD"
        right={
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <div className="sr-seg-bar" role="tablist" aria-label="Track record view">
              {(
                [
                  ['downside', 'Downside'],
                  ['models', 'Models'],
                  ['ranking', 'Ranking'],
                  ['forward', 'Forward'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={view === id}
                  className={view === id ? 'active' : ''}
                  onClick={() => setView(id)}
                >
                  {label}
                </button>
              ))}
            </div>
            <Link href="/track-record" className="sr-icon-btn" aria-label="Open full Track Record">
              <ArrowUpRight size={15} />
            </Link>
          </div>
        }
      />

      {view === 'downside' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="sr-gauge-wrap">
            <svg width="180" height="102" viewBox="0 0 180 102" role="img" aria-label={`Downside coverage ${covPct.toFixed(2)}% vs ${targetPct.toFixed(0)}% target`}>
              <path
                d={`M ${gCx - gR} ${gCy} A ${gR} ${gR} 0 0 1 ${gCx + gR} ${gCy}`}
                fill="none"
                stroke="currentColor"
                strokeOpacity={0.14}
                strokeWidth="12"
                strokeLinecap="round"
              />
              <path
                d={`M ${gCx - gR} ${gCy} A ${gR} ${gR} 0 0 1 ${gCx + gR} ${gCy}`}
                fill="none"
                stroke="currentColor"
                strokeWidth="12"
                strokeLinecap="round"
                strokeDasharray={`${covDash.toFixed(1)} ${arcLen.toFixed(1)}`}
              />
              <line x1={tx1} y1={ty1} x2={tx2} y2={ty2} stroke="var(--text-muted, #475569)" strokeWidth="2.5" strokeLinecap="round" />
              <text x={gCx - gR} y={gCy + 14} textAnchor="middle" fontSize="10" fill="currentColor" opacity="0.6">0%</text>
              <text x={gCx + gR} y={gCy + 14} textAnchor="middle" fontSize="10" fill="currentColor" opacity="0.6">100%</text>
            </svg>

            <div>
              <div className="sr-hero-num">{r ? pct(r.floor.data.coverage) : '—'}</div>
              <div className="sr-ed-subline" style={{ marginTop: 3, fontWeight: 600 }}>
                Historical 10th-percentile coverage
              </div>
              <div className="sr-ed-subline" style={{ marginTop: 2 }}>
                Target <strong>{r ? pct(r.floor.data.target_coverage) : '90.00%'}</strong>{' '}
                {r && (
                  <span className="sr-tabular">
                    ({diffPts >= 0 ? '+' : ''}
                    {fixed(diffPts, 2)} pts)
                  </span>
                )}
              </div>
              <div className="sr-ed-subline" style={{ marginTop: 2 }}>
                Retrospective backtest (not prospective) · {r ? `${count(r.floor.data.rows)} samples` : 'Loading'}
              </div>
            </div>
          </div>

          <div className="sr-foot-action">
            <span className="sr-foot-meta">
              {r ? `${dateText(r.floor.first)} – ${dateText(r.floor.last)}` : 'Historical backtest window'}
            </span>
            <span className="sr-foot-meta">
              Prospective: <strong>{count(matured)}/{count(minWindows)}</strong> matured{matured === 0 ? ' (pending)' : ''}
            </span>
          </div>
        </div>
      )}

      {view === 'models' && (
        <div className="sr-paired-list">
          {[
            {
              name: 'Volatility pairwise ordering',
              model: r ? r.volatility.data.model_accuracy * 100 : 0,
              base: r ? r.volatility.data.trailing_accuracy * 100 : 0,
              mLbl: r ? pct(r.volatility.data.model_accuracy) : '—',
              bLbl: r ? `${pct(r.volatility.data.trailing_accuracy)} trailing` : '—',
            },
            {
              name: 'Delivery share classifier',
              model: r ? r.delivery.data.accuracy * 100 : 0,
              base: r ? r.delivery.data.persistence_accuracy * 100 : 0,
              mLbl: r ? `${pct(r.delivery.data.accuracy)} · AUC ${fixed(r.delivery.data.roc_auc, 3)}` : '—',
              bLbl: r ? `${pct(r.delivery.data.persistence_accuracy)} persist.` : '—',
            },
            {
              name: 'Liquidity impact classifier',
              model: r ? r.liquidity.data.accuracy * 100 : 0,
              base: r ? r.liquidity.data.persistence_accuracy * 100 : 0,
              mLbl: r ? `${pct(r.liquidity.data.accuracy)} · AUC ${fixed(r.liquidity.data.roc_auc, 3)}` : '—',
              bLbl: r ? `${pct(r.liquidity.data.persistence_accuracy)} persist.` : '—',
            },
          ].map((item) => (
            <div key={item.name} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
                <span>{item.name}</span>
                <strong className="sr-tabular">{item.mLbl}</strong>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <div className="sr-paired-track" title={`Model: ${item.mLbl}`}>
                  <span className="sr-paired-fill-model" style={{ width: `${Math.min(100, item.model)}%` }} />
                </div>
                <div className="sr-paired-track" title={`Baseline: ${item.bLbl}`}>
                  <span className="sr-paired-fill-base" style={{ width: `${Math.min(100, item.base)}%` }} />
                </div>
              </div>
              <div className="sr-ed-subline">Baseline: {item.bLbl}</div>
            </div>
          ))}
        </div>
      )}

      {view === 'ranking' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 12, flexWrap: 'wrap' }}>
            <span className="sr-hero-num">
              {basket ? pct(basket.strategy.beat_nifty_50.win_rate) : '—'}
            </span>
            <div className="sr-ed-subline">
              beat NIFTY 50 ({basket ? `${basket.strategy.beat_nifty_50.wins}/${basket.strategy.beat_nifty_50.periods} periods` : '—'}) vs{' '}
              <strong>{basket ? pct(basket.random_equal_weight.beat_nifty_50.win_rate) : '—'}</strong> random
            </div>
          </div>

          <div className="sr-paired-list">
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4 }}>
                <span>Beat universe median ({basket ? `${basket.strategy.beat_universe_median.wins}/${basket.strategy.beat_universe_median.periods}` : '—'})</span>
                <strong className="sr-tabular">
                  {basket ? `${pct(basket.strategy.beat_universe_median.win_rate)} vs ${pct(basket.random_equal_weight.beat_universe_median.win_rate)} random` : '—'}
                </strong>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <div className="sr-paired-track">
                  <span className="sr-paired-fill-model" style={{ width: `${basket ? basket.strategy.beat_universe_median.win_rate * 100 : 0}%` }} />
                </div>
                <div className="sr-paired-track">
                  <span className="sr-paired-fill-base" style={{ width: `${basket ? basket.random_equal_weight.beat_universe_median.win_rate * 100 : 0}%` }} />
                </div>
              </div>
            </div>
          </div>

          <div className="sr-foot-action">
            <span className="sr-foot-meta">Mean Rank IC: <strong>{overall ? fixed(overall.ic, 4) : '—'}</strong></span>
            <span className="sr-foot-meta">Spread: <strong>{overall ? `${(overall.spread * 100).toFixed(2)}%` : '—'}</strong></span>
          </div>
        </div>
      )}

      {view === 'forward' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 12 }}>
            <span className="sr-hero-num">{count(matured)} / {count(minWindows)}</span>
            <span className="sr-ed-subline">non-overlapping 21-session windows matured</span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: `repeat(${minWindows}, minmax(0, 1fr))`, gap: 8 }}>
            {Array.from({ length: minWindows }, (_, idx) => {
              const done = idx < matured
              return (
                <div
                  key={idx}
                  style={{
                    height: 10,
                    borderRadius: 999,
                    background: done ? 'var(--sr-ink-track)' : 'var(--sr-line-track)',
                  }}
                  title={`Window ${idx + 1}: ${done ? 'Matured' : 'Pending'}`}
                />
              )
            })}
          </div>

          <div className="sr-foot-action">
            <span className="sr-foot-meta">
              Sessions matured: <strong>{count(fw?.sessions_matured ?? 0)} / {count(fw?.horizon_sessions ?? 21)}</strong>
            </span>
            <span className="sr-foot-meta">
              First receipt: <strong>{dateText(fw?.first_receipt_at_ist?.slice(0, 10)) ?? 'Pending'}</strong>
            </span>
          </div>
        </div>
      )}
    </article>
  )
}
