import { useEffect } from 'react'
import { X } from 'lucide-react'
import { useData } from './client'
import { stockPath } from './context'
import { costs, swings } from './copy'
import {
  change,
  cleanName,
  dailyMove,
  dash,
  fixed,
  money,
  probability,
  scale,
  share,
  signed,
  tone,
  valid,
} from './format'
import { StockActions } from './PersonalActions'
import type { Prediction } from './predictionTypes'
import { cost, swing } from './selectors'
import { Link } from './ui'
import { useRows } from './useRows'

export function QuickPeekDrawer({ symbol, onClose }: { symbol: string | null; onClose: () => void }) {
  const { rows } = useRows()
  const predictions = useData<Prediction>(
    symbol ? '/stocks/' + encodeURIComponent(symbol) + '/predictions' : '',
  )

  useEffect(() => {
    if (!symbol) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [symbol, onClose])

  if (!symbol) return null

  const row = rows?.find((r) => r.symbol === symbol)
  const pred = predictions.value?.data
  const warning = Boolean(row?.volatility_warning)
  const s = row ? swing(row) : null
  const c = row ? cost(row) : null

  const volDirection =
    row && valid(row.vol_20d) && valid(row.vol_60d) && row.vol_60d > 0
      ? row.vol_20d > row.vol_60d * 1.1
        ? 'rising'
        : row.vol_20d < row.vol_60d * 0.9
          ? 'cooling'
          : 'steady'
      : null

  const volSignal = warning
    ? 'Under review'
    : s !== null
      ? `${swings[s]} (${scale(row!.volatility_percentile!)}/100)${volDirection ? ` · ${volDirection}` : ''}`
      : dash

  const liqSignal = warning
    ? 'Under review'
    : (c !== null ? `${costs[c]} cost risk` : 'Cost risk N/A') +
      (valid(pred?.beta_60) ? ` · β ${fixed(pred.beta_60, 2)}` : '')

  const rankValue = row?.rank ?? pred?.rank?.rank
  const sizeValue = row?.size ?? pred?.rank?.size
  const momSignal =
    (valid(row?.ret_21d) ? `1M ${change(row!.ret_21d)}` : '1M ' + dash) +
    (rankValue && sizeValue ? ` · #${rankValue}/${sizeValue}` : '')

  return (
    <>
      <div className="quick-peek-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="quick-peek-drawer" role="dialog" aria-modal="true" aria-label={symbol}>
        <header className="quick-peek-head">
          <div>
            <h2>{symbol}</h2>
            <p>{row?.name ? cleanName(row.name) : 'Loading company details…'}</p>
          </div>
          <button type="button" className="quick-peek-close" aria-label="Close" onClick={onClose}>
            <X size={16} />
          </button>
        </header>

        <div className="quick-peek-stats">
          <div>
            <span>Close</span>
            <strong>{money(row?.close) ?? dash}</strong>
          </div>
          <div>
            <span>1M %</span>
            <strong className={tone(row?.ret_21d)}>{change(row?.ret_21d) ?? dash}</strong>
          </div>
          <div>
            <span>Model rank</span>
            <strong>{rankValue && sizeValue ? `#${rankValue} / ${sizeValue}` : dash}</strong>
          </div>
        </div>

        <section className="quick-peek-verdict">
          <h3>In short</h3>
          <ul>
            <li>
              <span>Volatility</span>
              <strong className={s === 0 ? 'gain' : s === 2 ? 'loss' : ''}>{volSignal}</strong>
            </li>
            <li>
              <span>Liquidity / beta</span>
              <strong className={c === 0 ? 'gain' : c === 2 ? 'loss' : ''}>{liqSignal}</strong>
            </li>
            <li>
              <span>Momentum / rank</span>
              <strong className={tone(row?.ret_21d)}>{momSignal}</strong>
            </li>
          </ul>
        </section>

        <section className="quick-peek-metrics">
          <h3>Core risk metrics</h3>
          <div className="quick-peek-metrics-grid">
            <div>
              <span>Expected swings</span>
              <strong>{s !== null ? (dailyMove(row?.daily_rms_return) ?? dash) : dash}</strong>
              <small>
                {s !== null ? `${swings[s]} · ${scale(row!.volatility_percentile!)}/100` : warning ? 'Under review' : dash}
              </small>
            </div>
            <div>
              <span>Bad-case 1M</span>
              <strong>{!warning && valid(row?.raw_return_floor) ? signed(row!.raw_return_floor) : dash}</strong>
              <small>
                {!warning && valid(row?.raw_return_floor) && valid(row?.close)
                  ? `Floor ≈ ${money(row!.close * (1 + row!.raw_return_floor!))}`
                  : '21 sessions'}
              </small>
            </div>
            <div>
              <span>Trading cost risk</span>
              <strong>
                {!warning && valid(row?.liquidity_probability) ? (probability(row!.liquidity_probability) ?? dash) : dash}
              </strong>
              <small>{!warning && c !== null ? costs[c] : warning ? 'Under review' : dash}</small>
            </div>
            <div>
              <span>Delivery share</span>
              <strong>
                {valid(row?.settlement_delivery_probability)
                  ? (probability(row!.settlement_delivery_probability) ?? dash)
                  : (share(row?.delivery_pct) ?? dash)}
              </strong>
              <small>
                {row?.breakout_watch
                  ? 'Breakout watch'
                  : valid(row?.delivery_pct)
                    ? `Latest ${share(row!.delivery_pct)}`
                    : 'High-delivery chance'}
              </small>
            </div>
          </div>
        </section>

        <footer className="quick-peek-actions">
          <StockActions symbol={symbol} />
          <Link className="quick-peek-dossier" href={stockPath(symbol)} onClick={onClose}>
            Open full dossier ↗
          </Link>
        </footer>
      </aside>
    </>
  )
}
