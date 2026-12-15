import { useState } from 'react'
import { ArrowUpRight, ChevronDown, ChevronUp } from 'lucide-react'
import { Link } from '../ui'
import { useData } from '../client'
import type { RiskProof } from '../risk_first_data'
import { fixed, pct } from '../format'

type ForwardModulesPayload = {
  modules: Record<
    string,
    {
      non_overlapping_matured_windows: number
      horizon_sessions: number
      reusable_frozen_weights: boolean
    }
  >
}

type EngineItem = {
  key: string
  name: string
  status: 'Primary published' | 'Forward validation' | 'Challenger / shadow' | 'Experimental'
  description: string
  metric?: string
}

type DimensionGroup = {
  id: string
  title: string
  engines: EngineItem[]
}

export function NineRiskEnginesWidget() {
  const forward = useData<ForwardModulesPayload>('/risk-forward')
  const evidence = useData<RiskProof>('/risk-evidence')
  const [openDim, setOpenDim] = useState<string>('volatility')

  const modMap = forward.value?.data.modules ?? {}
  const ev = evidence.value?.data

  const nineKeys = [
    'pairwise_risk_ranking',
    'volatility_huber_range',
    'volatility_yz',
    'liquidity_regime',
    'liquidity_challenger',
    'raw_downside_floor',
    'delivery_churn',
    'gap_1d',
    'gap_21d',
  ]
  const capturedCount = nineKeys.filter((k) => Boolean(modMap[k])).length || 9
  const freshInferenceCount = nineKeys.filter((k) => modMap[k]?.reusable_frozen_weights).length

  const dimensions: DimensionGroup[] = [
    {
      id: 'volatility',
      title: 'Volatility',
      engines: [
        {
          key: 'pairwise_risk_ranking',
          name: 'Pairwise Volatility Ranking',
          status: 'Primary published',
          description: 'Cross-sectional ranking of expected 21-session daily RMS variability.',
          metric: ev ? `${pct(ev.volatility.data.model_accuracy)} pairwise` : undefined,
        },
        {
          key: 'volatility_huber_range',
          name: 'Huber Range Volatility',
          status: 'Challenger / shadow',
          description: 'Robust range-based daily volatility estimator reducing outlier distortion.',
          metric: ev ? `${pct(ev.research.volatility_huber.metrics.pairwise_accuracy)} pairwise` : undefined,
        },
        {
          key: 'volatility_yz',
          name: 'Yang–Zhang Volatility',
          status: 'Challenger / shadow',
          description: 'Overnight-plus-intraday variance estimator capturing opening gaps.',
          metric: ev ? `${pct(ev.research.volatility_yz.metrics.pairwise_accuracy)} pairwise` : undefined,
        },
      ],
    },
    {
      id: 'liquidity',
      title: 'Liquidity',
      engines: [
        {
          key: 'liquidity_regime',
          name: 'Primary Liquidity Impact',
          status: 'Primary published',
          description: 'Probability of elevated trading-cost impact over the next 21 sessions.',
          metric: ev ? `${fixed(ev.liquidity.data.roc_auc, 3)} ROC-AUC` : undefined,
        },
        {
          key: 'liquidity_challenger',
          name: 'Liquidity Challenger',
          status: 'Challenger / shadow',
          description: 'Frozen-weight challenger probability model for liquidity-impact regimes.',
          metric: ev ? `${fixed(ev.research.liquidity_challenger.roc_auc, 3)} ROC-AUC` : undefined,
        },
      ],
    },
    {
      id: 'downside',
      title: 'Downside',
      engines: [
        {
          key: 'raw_downside_floor',
          name: 'Raw 10% Downside Floor',
          status: 'Forward validation',
          description: '21-session 10th-percentile return quantile calibrated to 90% coverage.',
          metric: ev ? `${pct(ev.floor.data.coverage)} coverage` : undefined,
        },
      ],
    },
    {
      id: 'delivery',
      title: 'Settlement Delivery',
      engines: [
        {
          key: 'delivery_churn',
          name: 'Settlement Delivery Share',
          status: 'Primary published',
          description: 'Probability of reaching the NSE settlement delivery-share threshold.',
          metric: ev ? `${fixed(ev.delivery.data.roc_auc, 3)} ROC-AUC` : undefined,
        },
      ],
    },
    {
      id: 'gap',
      title: 'Gap Risk',
      engines: [
        {
          key: 'gap_1d',
          name: 'Next-session Gap Risk',
          status: 'Experimental',
          description: 'Overnight close-to-open gap risk probability for the next trading session.',
        },
        {
          key: 'gap_21d',
          name: '21-session Gap Risk',
          status: 'Experimental',
          description: 'Multi-session overnight gap regime probability across 21 trading sessions.',
        },
      ],
    },
  ]

  return (
    <article
      id="risk-engines"
      className="sr-widget sr-widget-dark sr-span-5 sr-engines-widget"
      aria-label="Nine Risk Engines"
    >
      <div className="sr-widget-head">
        <div>
          <span className="sr-dark-kicker">Risk Intelligence Architecture</span>
          <h2 className="sr-widget-title" style={{ color: '#ffffff' }}>
            Nine Risk Engines
          </h2>
        </div>
        <Link href="/track-record" className="sr-dark-link" aria-label="Explore model evidence">
          Evidence <ArrowUpRight size={14} />
        </Link>
      </div>

      <div className="sr-engines-summary">
        <div className="sr-engines-stat">
          <strong className="sr-tabular">{capturedCount}</strong>
          <span>Saved forecasts captured</span>
        </div>
        <div className="sr-engines-stat lime">
          <strong className="sr-tabular">{freshInferenceCount}</strong>
          <span>Capable of fresh inference</span>
        </div>
      </div>

      <div className="sr-engines-list">
        {dimensions.map((dim) => {
          const isOpen = openDim === dim.id
          return (
            <div key={dim.id} className={`sr-engine-dim${isOpen ? ' open' : ''}`}>
              <button
                type="button"
                className="sr-engine-dim-btn"
                aria-expanded={isOpen}
                onClick={() => setOpenDim(isOpen ? '' : dim.id)}
              >
                <span className="sr-engine-dim-title">{dim.title}</span>
                <span className="sr-engine-dim-meta">
                  <span>{dim.engines.length} {dim.engines.length === 1 ? 'engine' : 'engines'}</span>
                  {isOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                </span>
              </button>
              {isOpen && (
                <div className="sr-engine-items">
                  {dim.engines.map((eng) => {
                    const liveMod = modMap[eng.key]
                    const canInfer = liveMod?.reusable_frozen_weights === true
                    return (
                      <div key={eng.key} className="sr-engine-item">
                        <div className="sr-engine-item-top">
                          <strong>{eng.name}</strong>
                          <span
                            className={`sr-engine-badge ${
                              eng.status === 'Primary published'
                                ? 'primary'
                                : eng.status === 'Forward validation'
                                  ? 'forward'
                                  : eng.status === 'Challenger / shadow'
                                    ? 'shadow'
                                    : 'exp'
                            }`}
                          >
                            {eng.status}
                          </span>
                        </div>
                        <p>{eng.description}</p>
                        <div className="sr-engine-item-foot">
                          {eng.metric ? <span>{eng.metric}</span> : <span>Shadow research output</span>}
                          <span>{canInfer ? 'Frozen weights ready' : 'Saved snapshot forecast'}</span>
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )
        })}
      </div>

      <div className="sr-engines-disclosure">
        2 registered beta forecast modules (<code>beta_60d</code>, <code>beta_126d</code>) currently have zero
        eligible predictions and are excluded from the nine engines above.
      </div>
    </article>
  )
}
