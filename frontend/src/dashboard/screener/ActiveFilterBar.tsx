import { BookmarkPlus, RotateCcw, X } from 'lucide-react'
import { useState } from 'react'
import { count } from '../format'
import type { ActiveChip, ScreenerFilterState } from './screenerFilters'

interface ActiveFilterBarProps {
  chips: ActiveChip[]
  matchingCount: number
  onUpdateState: (updater: (prev: ScreenerFilterState) => ScreenerFilterState) => void
  onClearAll: () => void
  onSavePreset: (name: string) => void
}

export function ActiveFilterBar({
  chips,
  matchingCount,
  onUpdateState,
  onClearAll,
  onSavePreset,
}: ActiveFilterBarProps) {
  const [saving, setSaving] = useState(false)
  const [name, setName] = useState('')

  if (chips.length === 0) return null

  return (
    <div className="sc-active-bar" role="region" aria-label="Active screening criteria">
      <div className="sc-active-chips">
        <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--sc-muted-white)', marginRight: 4 }}>
          {count(matchingCount)} matching ·
        </span>
        {chips.map((chip) => (
          <span key={chip.id} className="sc-chip">
            <span>{chip.label}</span>
            <button
              type="button"
              aria-label={`Remove ${chip.label}`}
              onClick={() => onUpdateState((prev) => chip.clear(prev))}
            >
              <X size={12} />
            </button>
          </span>
        ))}
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
        {saving ? (
          <form
            style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
            onSubmit={(e) => {
              e.preventDefault()
              if (name.trim()) {
                onSavePreset(name)
                setName('')
                setSaving(false)
              }
            }}
          >
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Preset name..."
              autoFocus
              maxLength={48}
              style={{
                height: 28,
                padding: '0 8px',
                borderRadius: 8,
                border: '1px solid var(--sc-line-white)',
                background: 'var(--sc-surf-white)',
                color: 'var(--sc-ink-white)',
                fontSize: 12,
                width: 140,
              }}
            />
            <button type="submit" className="sc-btn sc-btn-sm sc-btn-primary">
              Save
            </button>
            <button
              type="button"
              className="sc-btn sc-btn-sm"
              onClick={() => setSaving(false)}
            >
              Cancel
            </button>
          </form>
        ) : (
          <button
            type="button"
            className="sc-btn sc-btn-sm"
            onClick={() => setSaving(true)}
            title="Save current filter combination locally in this browser"
          >
            <BookmarkPlus size={13} />
            <span>Save Preset</span>
          </button>
        )}

        <button
          type="button"
          className="sc-btn sc-btn-sm"
          onClick={onClearAll}
        >
          <RotateCcw size={12} />
          <span>Clear All</span>
        </button>
      </div>
    </div>
  )
}
