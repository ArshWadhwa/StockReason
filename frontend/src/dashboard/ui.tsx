import { terms } from './copy'
import { Component, type AnchorHTMLAttributes, type ReactNode } from 'react'
import { CircleHelp, Info, ArrowDown, ArrowUp, Database, CircleAlert, RefreshCw } from 'lucide-react'
import { count, dash, day, fixed, valid } from './format'
import type { Field } from './types'
import { useDashboard } from './context'

export function Link({ href = '', onClick, children, ...props }: AnchorHTMLAttributes<HTMLAnchorElement>) {
  const { navigate } = useDashboard()
  return (
    <a
      {...props}
      href={href}
      onClick={(event) => {
        onClick?.(event)
        if (
          !event.defaultPrevented &&
          event.button === 0 &&
          !event.metaKey &&
          !event.ctrlKey &&
          !event.shiftKey &&
          !event.altKey
        ) {
          event.preventDefault()
          navigate(href)
        }
      }}
    >
      {children}
    </a>
  )
}

export function InfoTip({
  field,
  label = 'Metric information',
  definition,
  source,
  asOf,
}: {
  field?: string
  label?: string
  definition?: string
  source?: string
  asOf?: string
}) {
  const ctx = useDashboard()
  const m: Field | undefined = field ? ctx.meta?.fields[field] : undefined
  const path = source ?? m?.source
  return (
    <details
      className="sr-info"
      style={{ display: 'inline-flex', verticalAlign: 'middle', whiteSpace: 'nowrap' }}
    >
      <summary aria-label={label} title={label}>
        <Info size={15} />
      </summary>
      <div className="sr-popover">
        <b>{label}</b>
        <p>{definition ?? m?.definition ?? 'Definition unavailable.'}</p>
        <small>As of {day(asOf ?? ctx.asOf)}</small>
        <Link href={'/how-it-works#'+(field&&Object.hasOwn(terms,field)?field:
          field&&['ic','buckets','observed','complete'].includes(field)?field:'methodology-terms')}>Read in glossary →</Link>
        {path && (
          <a href={'/api/v2/source?path=' + encodeURIComponent(path)} target="_blank" rel="noreferrer">
            <code>{path}</code>
          </a>
        )}
      </div>
    </details>
  )
}
export function Missing({ reason = 'The saved source has no value for this row.' }: { reason?: string }) {
  return (
    <span className="sr-missing" title={reason} aria-label={reason}>
      {dash}
    </span>
  )
}
export function NumberValue({
  value,
  format,
  reason,
}: {
  value: number | null | undefined
  format: (n: number) => string
  reason?: string
}) {
  return valid(value) ? <>{format(value)}</> : <Missing reason={reason} />
}
export function Quintile({ value }: { value: number }) {
  return (
    <span className={'sr-quintile q' + value} aria-label={'Quintile ' + value}>
      Q{value}
    </span>
  )
}
export function Percentile({ value }: { value: number | null }) {
  return valid(value) ? (
    <span className="sr-percentile">
      <span className="sr-percentile-track" aria-hidden="true">
        <span style={{ width: value + '%' }} />
      </span>
      <span>{fixed(value, 1)}</span>
    </span>
  ) : (
    <Missing />
  )
}
export function RankChange({ value, priorDate }: { value: number | null; priorDate: string }) {
  if (!valid(value))
    return <Missing reason={'No comparable rank on ' + day(priorDate) + ' in this cohort.'} />
  return (
    <span
      className="sr-rank-change"
      title={'Compared with ' + day(priorDate)}
      aria-label={value === 0 ? 'Unchanged' : (value > 0 ? 'Up ' : 'Down ') + Math.abs(value) + ' places'}
    >
      {value > 0 ? <ArrowUp size={14} /> : value < 0 ? <ArrowDown size={14} /> : null}
      {count(Math.abs(value))}
    </span>
  )
}
export function PageTitle({ title, sub, children }: { title: string; sub: string; children?: ReactNode }) {
  return (
    <div className="sr-page-title">
      <div>
        <h2>{title}</h2>
        <p>{sub}</p>
      </div>
      {children}
    </div>
  )
}
export function Panel({
  title,
  sub,
  tools,
  children,
  className = '',
}: {
  title: string
  sub?: string
  tools?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={'sr-panel ' + className}>
      <div className="sr-panel-head">
        <div>
          <h2>{title}</h2>
          {sub && <p>{sub}</p>}
        </div>
        {tools}
      </div>
      {children}
    </section>
  )
}
export function Kpi({
  label,
  value,
  sub,
  info,
}: {
  label: string
  value: ReactNode
  sub?: ReactNode
  info?: ReactNode
}) {
  return (
    <div className="sr-kpi">
      <div className="sr-kpi-label">
        {label}
        {info}
      </div>
      <strong>{value}</strong>
      <small>{sub}</small>
    </div>
  )
}
export function Loading() {
  return (
    <div className="sr-loading" role="status" aria-label="Loading saved data">
      <div />
      <div />
      <div />
      <span className="sr-only">Loading saved data</span>
    </div>
  )
}
export function Empty({
  title = 'No saved observations',
  detail,
  children,
}: {
  title?: string
  detail?: string
  children?: ReactNode
}) {
  return (
    <div className="sr-empty">
      <Database size={20} />
      <strong>{title}</strong>
      {detail && <p>{detail}</p>}
      {children}
    </div>
  )
}
export function ErrorState({ message, retry }: { message: string; retry: () => void }) {
  return (
    <div className="sr-empty sr-error" role="alert">
      <CircleAlert size={20} />
      <strong>Research data unavailable</strong>
      <p>{message}</p>
      <button onClick={retry}>
        <RefreshCw size={14} />
        Retry
      </button>
    </div>
  )
}
export function SessionNote({ asOf, start, label }: { asOf: string; start?: string; label: string }) {
  return (
    <span className="sr-session" title="Saved research observation dates">
      {label}
      <span aria-hidden="true">·</span>
      {start ? day(start) + ' – ' : ''}
      {day(asOf)}
    </span>
  )
}
export function Pill({ children }: { children: ReactNode }) {
  return <span className="sr-pill">{children}</span>
}
export function Explain({ label, children }: { label: string; children: ReactNode }) {
  return (
    <details className="sr-explain">
      <summary>
        <CircleHelp size={15} />
        {label}
      </summary>
      {children}
    </details>
  )
}
export class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    return this.state.failed ? (
      <ErrorState
        message="This view could not be displayed."
        retry={() => this.setState({ failed: false })}
      />
    ) : (
      this.props.children
    )
  }
}
