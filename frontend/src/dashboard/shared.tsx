import { display } from './display'
import { useEffect, useRef, type ReactNode } from 'react'
import { Info, X, AlertTriangle } from 'lucide-react'
import { Link } from './ui'
import { useDashboard } from './context'
import { useData } from './client'
import { copy, labels, terms, type Field, missing, mismatch, review, groups } from './copy'
import { valid, share, dateText, signed, count } from './format'
import { swing, cost, type Row } from './selectors'
import type { RiskProof } from './risk_first_data'
export function Modal({
  title,
  close,
  children,
  kind = '',
}: {
  title: string
  close: () => void
  children: ReactNode
  kind?: string
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = ref.current!
    el.showModal()
    return () => el.close()
  }, [])
  return (
    <dialog
      aria-label={title}
      className={kind}
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div>
        <div className="line">
          <h2>{title}</h2>
          <button aria-label={copy.close2} className="icon" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  )
}
export function InfoPopover({ term, children }: { term: Field; children?: ReactNode }) {
  const ref = useRef<HTMLSpanElement>(null)
  return (
    <span className="info" style={{ whiteSpace: 'nowrap', flexShrink: 0 }}>
      <button
        type="button"
        aria-label={copy.about + labels[term]}
        className="icon"
        onClick={(e) => {
          const p = ref.current!,
            rect = e.currentTarget.getBoundingClientRect()
          p.style.left = Math.max(12, Math.min(innerWidth - 336, rect.left - 16)) + 'px'
          p.style.top = Math.max(12, Math.min(innerHeight - 310, rect.bottom)) + 'px'
          p.togglePopover()
          if (p.matches(':popover-open')) p.querySelector('a')?.focus({ preventScroll: true })
        }}
      >
        <Info size={16} />
      </button>
      <span ref={ref} popover="auto" className="pop">
        <strong>{labels[term]}</strong>
        <span className="explain">
          {terms[term]} {term === 'settlement_delivery_probability' && <Cutoff />} {children}
        </span>
        <Link href={'/how-it-works#' + term} onClick={() => ref.current?.hidePopover()}>
          Read in glossary →
        </Link>
      </span>
    </span>
  )
}
export function Cutoff() {
  const proof = useData<RiskProof>('/risk-evidence')
  const value = share(proof.value?.data.delivery.data.delivery_cutoff)
  return value ? (
    <>
      {copy.currentCutoff} {value}
    </>
  ) : (
    <State request={proof} />
  )
}
export type RequestState = { error?: string; retry: () => void; value?: unknown }
export function State({ request: r }: { request: RequestState }) {
  if (r.error)
    return (
      <span role="alert" className="notice">
        {r.error === mismatch
          ? mismatch
          : r.error === 'unknown'
            ? copy.weDonTHaveThisSymbol
            : copy.couldNotLoadThisSection}{' '}
        <button onClick={r.retry}>{copy.tryAgain}</button>
      </span>
    )
  if (r.value) return <span>{missing}</span>
  return (
    <span role="status" className="loading" aria-label={copy.loading}>
      <i />
      <i />
      <i />
    </span>
  )
}
const compactUniverse = {
  liquid: 'Liquid 400',
  full: 'All scored stocks',
} as const

export function UniverseSwitch({ disableLiquid = false }: { disableLiquid?: boolean } = {}) {
  const { cohort, navigate } = useDashboard()
  return (
    <div
      role="group"
      aria-label={copy.stockList}
      className="switch"
      title="Liquid 400 is determined by the documented trailing trading-value eligibility methodology."
    >
      {(['liquid', 'full'] as const).map((key) => (
        <button
          key={key}
          aria-pressed={cohort === key && !(disableLiquid && key === 'liquid')}
          disabled={disableLiquid && key === 'liquid'}
          title={
            disableLiquid && key === 'liquid'
              ? 'Not in Liquid 400 by trailing trading-value eligibility'
              : key === 'liquid'
                ? 'Liquid 400: determined by trailing trading-value eligibility methodology'
                : 'All scored NSE stocks in the accepted snapshot'
          }
          onClick={() => {
            const q = new URLSearchParams(location.search)
            q.set('universe', key)
            q.delete('page')
            navigate(location.pathname + '?' + q)
          }}
        >
          {compactUniverse[key]}
        </button>
      ))}
    </div>
  )
}
export function PositionRuler({
  value,
  type,
  median,
  compact = false,
}: {
  value: number
  type: 'swing' | 'cost' | 'model' | 'bad'
  median?: number | null
  compact?: boolean
}) {
  const { cohort } = useDashboard()
  const model = type === 'model',
    bad = type === 'bad'
  const point = bad ? Math.max(0, Math.min(100, (100 * (value + 0.3)) / 0.3)) : value
  const mid = valid(median) ? Math.max(0, Math.min(100, (100 * (median + 0.3)) / 0.3)) : null
  const ticks = bad
    ? ['−30%', '−20%', '−10%', '0%']
    : type === 'cost'
      ? ['0%', '30%', '60%', '100%']
      : ['0', '25', '50', '75', '100']
  if (model)
    return (
      <span className={'modelSteps g' + value} role="img" aria-label={groups[value - 1]}>
        {[1, 2, 3, 4, 5].map((i) => (
          <i key={i} aria-hidden="true" className={i <= value ? 'active' : ''} />
        ))}
      </span>
    )
  return (
    <span
      className={'ruler revisedRuler ' + type}
      role="img"
      aria-label={
        bad
          ? 'Downside severity ' +
            signed(value) +
            (valid(median) ? ', universe median ' + signed(median) : '')
          : count(value) + ' on the scale'
      }
    >
      <span className="scale">
        <i style={{ '--point': (bad ? 100 - point : point) + '%' } as React.CSSProperties} />
        <b style={{ left: point + '%' }} />
        {bad && mid !== null && (
          <em style={{ left: mid + '%' }} title={'Universe median ' + signed(median)} />
        )}
      </span>
      {!compact && (
        <span className="zones">
          {ticks.map((t) => (
            <span key={t}>{t}</span>
          ))}
        </span>
      )}
      {bad && valid(median) && (
        <small>{(cohort === 'liquid' ? 'Top 400' : 'All stocks') + ' median: ' + signed(median)}</small>
      )}
      {bad && value < -0.35 && <small>Beyond the chart’s −35% scale</small>}
    </span>
  )
}
export function Warning({ row }: { row: Pick<Row, "volatility_warning"> }) {
  const w = row.volatility_warning
  return w ? (
    <aside className="notice amber">
      <AlertTriangle size={18} /> <strong>{copy.underReviewPriceDataIssue}</strong>
      <p>
        {w.reason} Split boundary {dateText(w.action_date)}.
      </p>
    </aside>
  ) : null
}
export function Value({ r, k, prior }: { r: Row; k: Field; prior?: string }) {
  const v = display(r, k, prior)
  if (v === review)
    return (
      <span className="amber" title={r.volatility_warning?.reason}>
        Under review · Split boundary
      </span>
    )
  const source = r[k === 'company' ? 'name' : k]
  if (source == null)
    return (
      <span title={v ?? undefined} aria-label={v ?? undefined}>
        —
      </span>
    )
  if (k === 'quintile')
    return (
      <span className="modelGroup">
        #{count(r.rank)} · {v}
        <PositionRuler value={r.quintile} type="model" compact />
      </span>
    )
  if (k === 'volatility_percentile' || k === 'liquidity_probability') {
    const level = k === 'volatility_percentile' ? swing(r) : cost(r)
    return (
      <span className={'badge semantic ' + (k === 'liquidity_probability' ? 'impact ' : '') + 'b' + level}>
        {v}
      </span>
    )
  }
  if (k === 'ret_21d' || k === 'ret_63d')
    return <span className={r[k]! > 0 ? 'up' : r[k]! < 0 ? 'down' : ''}>{v}</span>
  if (k === 'rank')
    return (
      <>
        <strong>#{count(r.rank)}</strong>
        {valid(r.rank_change) && r.rank_change !== 0 && (
          <small className={r.rank_change > 0 ? 'up' : 'down'}>
            {r.rank_change > 0 ? '▲' : '▼'}
            {count(Math.abs(r.rank_change))}
          </small>
        )}
      </>
    )
  if (k === 'settlement_delivery_probability')
    return (
      <>
        {v}
        {r.breakout_watch && <small className="amber">Breakout Watch</small>}
      </>
    )
  if (k === 'vol_20d') return <span title={share(r.vol_20d! * 100) + ' annualized'}>{v}</span>
  return <>{v}</>
}
