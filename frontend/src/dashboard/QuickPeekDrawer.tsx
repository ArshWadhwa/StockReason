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
  priceInr,
  probability,
  scale,
  share,
  signed,
  valid,
} from './format'
import { StockActions } from './PersonalActions'
import { Sparkline, useSparklines } from './Sparkline'
import { CalibratedRulerGauge } from './BentoVisuals'
import type { Prediction } from './predictionTypes'
import { cost, swing } from './selectors'
import { Link } from './ui'
import { useRows } from './useRows'

export function QuickPeekDrawer({ symbol, onClose }: { symbol: string | null; onClose: () => void }) {
  const { rows } = useRows()
  const predictions = useData<Prediction>(
    symbol ? '/stocks/' + encodeURIComponent(symbol) + '/predictions' : '',
  )
  const sparklines = useSparklines(symbol ? [symbol] : [], 21)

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

  const rankValue = row?.rank ?? pred?.rank?.rank
  const sizeValue = row?.size ?? pred?.rank?.size

  return (
    <>
      <div className="quick-peek-backdrop" onClick={onClose} aria-hidden="true" />
      <aside
        className="quick-peek-drawer"
        role="dialog"
        aria-modal="true"
        aria-label={symbol}
        style={{
          borderRadius: '24px 0 0 24px',
          background: 'var(--bg-surface)',
          padding: 20,
          display: 'flex',
          flexDirection: 'column',
          gap: 14,
          overflowY: 'auto',
        }}
      >
        <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="bento-monogram" style={{ width: 38, height: 38, fontSize: 12 }}>
              {symbol.slice(0, 3)}
            </span>
            <div>
              <h2 style={{ fontSize: 18, fontWeight: 700, margin: 0 }}>{symbol}</h2>
              <p style={{ fontSize: 12.5, color: 'var(--text-muted)', margin: '2px 0 0' }}>
                {row?.name ? cleanName(row.name) : 'Loading company details…'}
              </p>
            </div>
          </div>
          <button
            type="button"
            className="bento-circle-btn"
            style={{ width: 36, height: 36, minHeight: 36 }}
            aria-label="Close"
            onClick={onClose}
          >
            <X size={18} />
          </button>
        </header>

        {/* Price + 21-Day Sparkline */}
        <div className="bento-panel-card" style={{ background: 'var(--bg-surface-subtle)', border: 'none', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 8 }}>
            <strong style={{ fontSize: 26, fontWeight: 700, letterSpacing: '-0.03em' }}>
              {priceInr(row?.close)}
            </strong>
            <span className={`bento-pill ${(row?.ret_21d ?? 0) >= 0 ? 'pos' : 'neg'}`}>
              {change(row?.ret_21d) ?? dash} (1-Month)
            </span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--text-muted)' }}>
            <span>1-Month Price Trend</span>
          </div>
          <Sparkline
            series={sparklines[symbol]}
            width={340}
            height={44}
            positive={(row?.ret_21d ?? 0) >= 0}
          />
        </div>

        {/* 3-line Plain English Summary */}
        <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.5, padding: '0 2px' }}>
          {warning
            ? 'Split boundary under review · Affected estimates withheld.'
            : `${s !== null ? swings[s] + ' volatility' : 'Volatility unavailable'}${volDirection ? ` (${volDirection})` : ''} · ${c !== null ? costs[c] + ' trading cost' : 'Cost unavailable'} · ${valid(pred?.beta_60) ? `Market sensitivity ${fixed(pred.beta_60, 2)}×` : 'Beta unavailable'} · ${rankValue && sizeValue ? `Ranked #${rankValue} of ${sizeValue}` : ''}`}
        </div>

        {/* Calibrated Expected Swings Gauge */}
        <div className="bento-panel-card" style={{ background: 'var(--bg-surface-subtle)', border: 'none' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-muted)' }}>Expected swings</span>
            {s !== null && (
              <span className={`bento-pill ${s === 0 ? 'pos' : s === 2 ? 'warn' : 'neu'}`}>
                {swings[s]} · {scale(row!.volatility_percentile!)}/100
              </span>
            )}
          </div>
          <strong style={{ fontSize: 22, fontWeight: 700 }}>
            {s !== null ? (dailyMove(row?.daily_rms_return) ?? dash) : dash}
          </strong>
          {s !== null && <CalibratedRulerGauge value={scale(row!.volatility_percentile!)} />}
        </div>

        {/* 1-Month Bad-Case + Delivery & Cost */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
          <div className="bento-panel-card" style={{ background: 'var(--bg-surface-subtle)', border: 'none', gap: 4 }}>
            <span style={{ fontSize: 11.5, color: 'var(--text-muted)', fontWeight: 600 }}>1-Month Bad-Case</span>
            <strong style={{ fontSize: 19, color: 'var(--danger)' }}>
              {!warning && valid(row?.raw_return_floor) ? signed(row!.raw_return_floor) : dash}
            </strong>
            <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
              {!warning && valid(row?.raw_return_floor) && valid(row?.close)
                ? `Floor ≈ ${priceInr(row!.close * (1 + row!.raw_return_floor!))}`
                : '21-Day horizon'}
            </span>
          </div>
          <div className="bento-panel-card" style={{ background: 'var(--bg-surface-subtle)', border: 'none', gap: 4 }}>
            <span style={{ fontSize: 11.5, color: 'var(--text-muted)', fontWeight: 600 }}>High Delivery Probability</span>
            <strong style={{ fontSize: 19 }}>
              {valid(row?.settlement_delivery_probability)
                ? (probability(row!.settlement_delivery_probability) ?? dash)
                : (share(row?.delivery_pct) ?? dash)}
            </strong>
            <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
              {valid(row?.delivery_pct)
                ? `Latest Observed Delivery: ${share(row!.delivery_pct)}`
                : !warning && valid(row?.liquidity_probability)
                  ? `Cost risk ${probability(row!.liquidity_probability)}`
                  : 'End-of-day'}
            </span>
          </div>
        </div>

        <footer style={{ marginTop: 'auto', display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'stretch', width: '100%' }}>
            <StockActions symbol={symbol} />
          </div>
          <Link
            className="bento-obsidian-cta"
            style={{ textDecoration: 'none' }}
            href={stockPath(symbol)}
            onClick={onClose}
          >
            Open Full Stock View ↗
          </Link>
        </footer>
      </aside>
    </>
  )
}
