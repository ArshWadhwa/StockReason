import { useId } from 'react'
import { useData } from './client'

export type SparklineSeries = {
  dates: string[]
  closes: number[]
  start_close: number | null
  end_close: number | null
}

type SparklinesPayload = {
  points: number
  sparklines: Record<string, SparklineSeries>
}

export function useSparklines(symbols: string[], points = 21) {
  const unique = [...new Set(symbols.filter(Boolean))].sort().slice(0, 24)
  const path = unique.length
    ? `/sparklines?symbols=${encodeURIComponent(unique.join(','))}&points=${points}`
    : '/sparklines?symbols=&points=' + points
  const req = useData<SparklinesPayload>(path)
  return req.value?.data.sparklines ?? {}
}

export function Sparkline({
  series,
  width = 68,
  height = 28,
  positive,
}: {
  series?: SparklineSeries
  width?: number
  height?: number
  positive?: boolean
}) {
  const gradId = useId().replace(/:/g, '')
  const closes = series?.closes ?? []
  if (closes.length < 2) {
    return <span className="bento-spark-empty" style={{ width, height }} aria-hidden="true" />
  }
  const min = Math.min(...closes)
  const max = Math.max(...closes)
  const span = max - min || 1
  const padY = 2
  const innerH = height - padY * 2
  const pts = closes.map((v, i) => {
    const x = (i / (closes.length - 1)) * width
    const y = padY + innerH - ((v - min) / span) * innerH
    return `${x.toFixed(1)},${y.toFixed(1)}`
  })
  const linePath = `M ${pts.join(' L ')}`
  const areaPath = `${linePath} L ${width},${height} L 0,${height} Z`
  const up = positive ?? closes[closes.length - 1] >= closes[0]
  const stroke = up ? 'var(--positive)' : 'var(--danger)'
  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      className="bento-sparkline"
      style={{ width: '100%', maxWidth: width, height, display: 'block' }}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={stroke} stopOpacity="0.18" />
          <stop offset="100%" stopColor={stroke} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={areaPath} fill={`url(#${gradId})`} />
      <path d={linePath} fill="none" stroke={stroke} strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}
