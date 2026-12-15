import { ArrowUpRight } from 'lucide-react'
import { dateText, fixed, pct } from '../format'
import type { Prediction } from '../predictionTypes'
import type { RiskProof } from '../risk_first_data'
import type { Stock } from '../types'
import { Link } from '../ui'
import { StockHeading } from './StockHeading'

export function ResearchIntegrityCard({
  data,
  predictions,
  evidence,
}: {
  data: Stock
  predictions: Prediction | undefined
  evidence: RiskProof | undefined
}) {
  const actions = data.corporate_actions ?? []

  return (
    <article className="st-card st-surf-peach st-span-4" aria-label="Model Evidence and Integrity">
      <StockHeading
        line1="MODEL EVIDENCE &"
        line2="INTEGRITY"
        right={
          <Link
            href="/track-record"
            style={{
              fontSize: 11.5,
              fontWeight: 700,
              color: 'var(--card-ink)',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 3,
              textDecoration: 'none',
            }}
          >
            Track Record <ArrowUpRight size={13} />
          </Link>
        }
      />

      {evidence && (
        <div className="st-kv-grid">
          <div className="st-kv">
            <span className="st-kv-label">Volatility pairwise acc.</span>
            <span className="st-kv-val">{pct(evidence.volatility.data.model_accuracy)}</span>
          </div>
          <div className="st-kv">
            <span className="st-kv-label">Downside 90% coverage</span>
            <span className="st-kv-val">{pct(evidence.floor.data.coverage)}</span>
          </div>
          <div className="st-kv">
            <span className="st-kv-label">Liquidity ROC-AUC</span>
            <span className="st-kv-val">{fixed(evidence.liquidity.data.roc_auc, 3)}</span>
          </div>
          <div className="st-kv">
            <span className="st-kv-label">Delivery ROC-AUC</span>
            <span className="st-kv-val">{fixed(evidence.delivery.data.roc_auc, 3)}</span>
          </div>
        </div>
      )}

      <p className="st-subline">
        Universe-wide evaluation ({evidence ? `${dateText(evidence.volatility.first, true)} – ${dateText(evidence.volatility.last, true)}` : 'historical'}); not stock-specific accuracy.
      </p>

      <hr className="st-divider" />

      <div style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 12 }}>
        <strong style={{ color: 'var(--card-ink)' }}>
          Corporate actions in window ({actions.length})
        </strong>
        {actions.length ? (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {actions.map((a) => (
              <span
                key={`${a.date}-${a.type}`}
                style={{
                  padding: '3px 9px',
                  borderRadius: 9999,
                  border: '1px solid var(--card-line)',
                  fontSize: 11.5,
                  fontWeight: 600,
                }}
              >
                {dateText(a.date)} · {a.type}
              </span>
            ))}
          </div>
        ) : (
          <span className="st-subline">No dividends or splits recorded in the active history window.</span>
        )}
      </div>

      {predictions?.research_status && (
        <div style={{ fontSize: 11.5, color: 'var(--card-muted)', borderTop: '1px solid var(--card-line)', paddingTop: 8 }}>
          <strong>Deferred studies:</strong> Filing activity &amp; market R² remain withheld; beta is shadow research.
        </div>
      )}
    </article>
  )
}
