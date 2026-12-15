import type { ReactNode } from 'react'

export function StockHeading({
  line1,
  line2,
  right,
  className = '',
}: {
  line1: string
  line2: string
  right?: ReactNode
  className?: string
}) {
  return (
    <div className={`st-whead${className ? ` ${className}` : ''}`}>
      <h2 className="st-whead-title">
        <span className="st-whead-l1">{line1}</span>
        <span className="st-whead-l2">{line2}</span>
      </h2>
      {right && <div className="st-whead-right">{right}</div>}
    </div>
  )
}
