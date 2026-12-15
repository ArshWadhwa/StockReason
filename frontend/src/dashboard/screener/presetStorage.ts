import type { ScreenerFilterState } from './screenerFilters'

export interface SavedPreset {
  id: string
  name: string
  createdAt: string
  state: ScreenerFilterState
}

const STORAGE_KEY = 'stockreason-screener-presets-v1'

export function loadSavedPresets(): SavedPreset[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function persist(list: SavedPreset[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list))
  } catch {
    // Ignore storage quota errors
  }
}

export function saveNewPreset(name: string, state: ScreenerFilterState): SavedPreset[] {
  const clean = name.trim().slice(0, 48)
  if (!clean) return loadSavedPresets()
  const next: SavedPreset = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    name: clean,
    createdAt: new Date().toISOString(),
    state,
  }
  const updated = [next, ...loadSavedPresets()]
  persist(updated)
  return updated
}

export function renameSavedPreset(id: string, name: string): SavedPreset[] {
  const clean = name.trim().slice(0, 48)
  if (!clean) return loadSavedPresets()
  const updated = loadSavedPresets().map((p) => (p.id === id ? { ...p, name: clean } : p))
  persist(updated)
  return updated
}

export function deleteSavedPreset(id: string): SavedPreset[] {
  const updated = loadSavedPresets().filter((p) => p.id !== id)
  persist(updated)
  return updated
}
