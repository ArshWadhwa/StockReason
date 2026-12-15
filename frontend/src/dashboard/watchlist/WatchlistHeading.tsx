import type { ReactNode } from 'react'

export function WatchlistHeading({
  line1,
  line2,
  right,
}: {
  line1: string
  line2: string
  right?: ReactNode
}) {
  return (
    <div className="wl-whead">
      <h2 className="wl-heading">
        <span className="wl-heading-l1">{line1}</span>
        <span className="wl-heading-l2">{line2}</span>
      </h2>
      {right ? <div className="wl-whead-right">{right}</div> : null}
    </div>
  )
}
