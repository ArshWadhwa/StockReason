import type { ReactNode } from 'react'

export function WidgetHeading({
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
    <div className={`sr-whead${className ? ` ${className}` : ''}`}>
      <h2 className="sr-whead-title">
        <span className="sr-whead-l1">{line1}</span>
        <span className="sr-whead-l2">{line2}</span>
      </h2>
      {right && <div className="sr-whead-right">{right}</div>}
    </div>
  )
}
