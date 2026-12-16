export function ForecastMetric({ value }: { value: string | null }) {
  if (!value || value === '—') return <span className="sr-hero-num">—</span>
  const match = value.match(/^([±−\-+]?)(.+?)((?:%\/day|%)?)$/)
  if (!match) return <span className="sr-hero-num">{value}</span>
  const [, prefix, core, suffix] = match
  return (
    <span className="sr-hero-num">
      {prefix && <span className="sr-num-prefix">{prefix}</span>}
      <span>{core}</span>
      {suffix && <span className="sr-num-suffix">{suffix}</span>}
    </span>
  )
}
