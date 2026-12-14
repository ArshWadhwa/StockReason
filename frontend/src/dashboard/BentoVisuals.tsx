import { useState } from 'react'

export type LollipopBin = {
  label: string
  value: number
  unit?: string
}

export function LollipopGlowChart({
  bins,
  defaultActive,
  height = 200,
}: {
  bins: LollipopBin[]
  defaultActive?: string
  height?: number
}) {
  const maxBin = bins.reduce((best, b) => (b.value > best.value ? b : best), bins[0] ?? { label: '', value: 0 })
  const [selected, setSelected] = useState<string | null>(defaultActive ?? null)
  const activeLabel = selected ?? maxBin?.label
  const maxVal = Math.max(1, ...bins.map((b) => b.value))

  return (
    <div
      style={{
        display: 'grid',
        gridTemplateColumns: `repeat(${Math.max(1, bins.length)}, minmax(0, 1fr))`,
        gap: 8,
        height,
        alignItems: 'end',
        paddingTop: 28,
      }}
    >
      {bins.map((b) => {
        const isActive = b.label === activeLabel
        const pctH = Math.max(12, Math.round((b.value / maxVal) * 100))
        return (
          <button
            key={b.label}
            type="button"
            onClick={() => setSelected(b.label)}
            style={{
              position: 'relative',
              height: '100%',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'flex-end',
              gap: 8,
              background: isActive
                ? 'linear-gradient(180deg, rgba(244, 249, 78, 0.14) 0%, rgba(244, 249, 78, 0.78) 100%)'
                : 'transparent',
              border: 'none',
              borderRadius: 14,
              padding: '8px 4px',
              cursor: 'pointer',
              minHeight: 0,
            }}
          >
            <div
              style={{
                flex: 1,
                width: '100%',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'flex-end',
                position: 'relative',
              }}
            >
              {isActive ? (
                <span
                  style={{
                    marginBottom: 6,
                    padding: '3px 8px',
                    borderRadius: 9999,
                    background: '#f4f94e',
                    color: '#111317',
                    fontSize: 10.5,
                    fontWeight: 700,
                    whiteSpace: 'nowrap',
                    boxShadow: '0 4px 10px rgba(17,19,23,0.1)',
                    fontVariantNumeric: 'tabular-nums',
                  }}
                >
                  {b.value}
                  {b.unit ?? ''}
                </span>
              ) : (
                <span
                  style={{
                    marginBottom: 4,
                    fontSize: 10,
                    fontWeight: 600,
                    color: 'var(--text-muted)',
                    fontVariantNumeric: 'tabular-nums',
                  }}
                >
                  {b.value}
                </span>
              )}
              <span
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: 9999,
                  background: isActive ? '#111317' : 'var(--border-control)',
                  flexShrink: 0,
                }}
              />
              <span
                style={{
                  width: 1.5,
                  height: `${pctH}%`,
                  minHeight: 10,
                  background: isActive ? '#111317' : 'var(--border-subtle)',
                  borderRadius: 9999,
                }}
              />
            </div>
            <span
              style={{
                width: 34,
                height: 34,
                borderRadius: 9999,
                background: isActive ? '#111317' : 'var(--bg-surface-subtle)',
                color: isActive ? '#ffffff' : 'var(--text-secondary)',
                fontSize: 10.5,
                fontWeight: 600,
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
                fontVariantNumeric: 'tabular-nums',
              }}
            >
              {b.label}
            </span>
          </button>
        )
      })}
    </div>
  )
}

export type BubbleItem = {
  label: string
  value: number
  displayValue: string
  pct: number
  color: string
}

export function OverlappingBubbles({ items }: { items: BubbleItem[] }) {
  const sorted = [...items].sort((a, b) => b.value - a.value).slice(0, 3)
  const b0 = sorted[0]
  const b1 = sorted[1]
  const b2 = sorted[2]

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <svg viewBox="0 0 280 175" style={{ width: '100%', height: 175 }} aria-hidden="true">
        {b0 && (
          <g>
            <circle cx="115" cy="92" r="68" fill={b0.color} stroke="var(--bg-surface)" strokeWidth="3" />
            <text x="115" y="88" textAnchor="middle" fill="#111317" fontSize="24" fontWeight="700">
              {b0.displayValue}
            </text>
            <text x="115" y="108" textAnchor="middle" fill="#374151" fontSize="11.5" fontWeight="600">
              {b0.label}
            </text>
          </g>
        )}
        {b1 && (
          <g>
            <circle cx="195" cy="68" r="46" fill={b1.color} stroke="var(--bg-surface)" strokeWidth="3" />
            <text x="195" y="65" textAnchor="middle" fill="#111317" fontSize="18" fontWeight="700">
              {b1.displayValue}
            </text>
            <text x="195" y="82" textAnchor="middle" fill="#374151" fontSize="10.5" fontWeight="600">
              {b1.label}
            </text>
          </g>
        )}
        {b2 && (
          <g>
            <circle cx="192" cy="134" r="35" fill={b2.color} stroke="var(--bg-surface)" strokeWidth="3" />
            <text x="192" y="132" textAnchor="middle" fill="#111317" fontSize="14.5" fontWeight="700">
              {b2.displayValue}
            </text>
            <text x="192" y="147" textAnchor="middle" fill="#4b5563" fontSize="10" fontWeight="600">
              {b2.label}
            </text>
          </g>
        )}
      </svg>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {items.slice(0, 3).map((item) => (
          <div key={item.label} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
              <span style={{ color: 'var(--text-secondary)', fontWeight: 500 }}>{item.label}</span>
              <strong style={{ color: 'var(--text-primary)', fontVariantNumeric: 'tabular-nums' }}>
                {item.pct.toFixed(1)}%
              </strong>
            </div>
            <div style={{ height: 6, borderRadius: 9999, background: 'var(--bg-surface-subtle)', overflow: 'hidden' }}>
              <div
                style={{
                  width: `${Math.max(4, Math.min(100, item.pct))}%`,
                  height: '100%',
                  borderRadius: 9999,
                  background: item.color,
                }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export function CalibratedRulerGauge({ value }: { value: number }) {
  const clamped = Math.max(0, Math.min(100, value))
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 4 }}>
      <div
        style={{
          position: 'relative',
          height: 10,
          borderRadius: 9999,
          background: 'var(--bg-surface-subtle)',
          overflow: 'visible',
        }}
      >
        <div
          style={{
            width: `${clamped}%`,
            height: '100%',
            borderRadius: 9999,
            background: 'var(--bg-obsidian)',
          }}
        />
        <span
          style={{
            position: 'absolute',
            left: `calc(${clamped}% - 7px)`,
            top: -2,
            width: 14,
            height: 14,
            borderRadius: 9999,
            background: '#ffffff',
            border: '3px solid var(--bg-obsidian)',
            boxShadow: '0 2px 6px rgba(0,0,0,0.2)',
          }}
        />
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', height: 8, padding: '0 2px' }}>
        {Array.from({ length: 21 }, (_, i) => (
          <span
            key={i}
            style={{
              width: 1,
              height: i % 5 === 0 ? 7 : 4,
              background: i % 5 === 0 ? 'var(--text-muted)' : 'var(--border-control)',
            }}
          />
        ))}
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: 'var(--text-muted)', fontVariantNumeric: 'tabular-nums' }}>
        <span>0</span>
        <span>25</span>
        <span>50</span>
        <span>75</span>
        <span>100</span>
      </div>
    </div>
  )
}
