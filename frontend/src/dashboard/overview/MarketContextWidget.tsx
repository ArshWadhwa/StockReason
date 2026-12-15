import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { useData } from '../client'
import { change, count, fixed } from '../format'
import type { NiftySeries, Pulse } from '../predictionTypes'
import { Sparkline } from '../Sparkline'

export function MarketContextWidget({ pulse }: { pulse: Pulse | undefined }) {
  const nifty = useData<NiftySeries>('/benchmark/nifty50')
  const m = pulse?.macro
  const rawSeries = (nifty.value?.data.series ?? []).slice(-21)
  const series =
    rawSeries.length >= 2
      ? {
          dates: rawSeries.map((p) => p.date),
          closes: rawSeries.map((p) => p.close),
          start_close: rawSeries[0].close,
          end_close: rawSeries[rawSeries.length - 1].close,
        }
      : undefined

  const vix = m?.india_vix_level
  const vixChange = m?.india_vix_change_5d
  const breadthUp = m?.market_breadth_pct_up
  const advancingPct = breadthUp != null ? Math.max(0, Math.min(100, breadthUp * 100)) : null
  const nonAdvancingPct = advancingPct != null ? Math.max(0, 100 - advancingPct) : null

  return (
    <article className="sr-widget sr-span-5 sr-context-widget" aria-label="Market Context">
      <div className="sr-widget-head">
        <div>
          <h2 className="sr-widget-title">Market Context</h2>
          <p className="sr-widget-sub">NSE benchmark close, volatility index &amp; breadth</p>
        </div>
        <Link href="/trends" className="sr-icon-link" aria-label="Open Market Trends">
          <ArrowUpRight size={15} />
        </Link>
      </div>

      <div className="sr-context-nifty">
        <div>
          <span className="sr-metric-label">NIFTY 50 · Verified Close</span>
          <div className="sr-context-close-row">
            <strong className="sr-metric-lg sr-tabular">
              {m?.nifty_close != null ? count(Math.round(m.nifty_close)) : '—'}
            </strong>
            {m?.nifty50_ret_1d != null && (
              <span className={`sr-delta ${m.nifty50_ret_1d >= 0 ? 'pos' : 'neg'}`}>
                1D {change(m.nifty50_ret_1d)}
              </span>
            )}
          </div>
          <div className="sr-context-returns">
            <span>
              5D{' '}
              <strong className={(m?.nifty50_ret_5d ?? 0) >= 0 ? 'pos' : 'neg'}>
                {change(m?.nifty50_ret_5d) ?? '—'}
              </strong>
            </span>
            <span>
              21D{' '}
              <strong className={(m?.nifty50_ret_21d ?? 0) >= 0 ? 'pos' : 'neg'}>
                {change(m?.nifty50_ret_21d) ?? '—'}
              </strong>
            </span>
          </div>
        </div>
        {series && (
          <div className="sr-context-spark" title="NIFTY 50 last 21 sessions">
            <Sparkline series={series} width={108} height={42} />
            <span>21-session trend</span>
          </div>
        )}
      </div>

      <div className="sr-context-bottom">
        <div className="sr-context-vix">
          <span className="sr-metric-label">India VIX</span>
          <div className="sr-context-vix-row">
            <strong className="sr-tabular">{vix != null ? fixed(vix, 2) : '—'}</strong>
            {vixChange != null && (
              <span className={`sr-delta ${vixChange <= 0 ? 'pos' : 'warn'}`}>
                5D {change(vixChange)}
              </span>
            )}
          </div>
        </div>

        <div className="sr-context-breadth">
          <div className="sr-subblock-head">
            <span>Market breadth</span>
            <strong className="sr-tabular">
              {advancingPct != null ? `${advancingPct.toFixed(1)}% advancing` : '—'}
            </strong>
          </div>
          {advancingPct != null && nonAdvancingPct != null ? (
            <>
              <div className="sr-seg-bar" role="img" aria-label="Advancing versus non-advancing listings">
                <span className="sr-seg-low" style={{ flex: advancingPct || 1 }} />
                <span className="sr-seg-neutral" style={{ flex: nonAdvancingPct || 1 }} />
              </div>
              <div className="sr-seg-legend">
                <span>Advancing {advancingPct.toFixed(1)}%</span>
                <span>Non-advancing {nonAdvancingPct.toFixed(1)}%</span>
              </div>
            </>
          ) : (
            <span className="sr-metric-note">Breadth unavailable</span>
          )}
        </div>
      </div>
    </article>
  )
}
