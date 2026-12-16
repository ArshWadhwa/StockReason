import { useSyncExternalStore } from 'react'
export type Holding = { symbol: string; mode: 'amount' | 'shares'; quantity: number | null }
type Personal = { watch: Holding[]; compare: string[] }
const key = 'stockreason.personal.v1'
const empty: Personal = { watch: [], compare: [] }
const ticker = (x: unknown): x is string => typeof x === 'string' && /^[A-Z0-9&._-]{1,32}$/.test(x)
function read(): Personal {
  try {
    const parsed = JSON.parse(localStorage.getItem(key) ?? 'null')
    if (!parsed) return empty
    const watch: Holding[] = Array.isArray(parsed.watch)
      ? parsed.watch.filter(
          (x: Holding) =>
            x &&
            ticker(x.symbol) &&
            ['amount', 'shares'].includes(x.mode) &&
            (x.quantity === null || (Number.isFinite(x.quantity) && x.quantity > 0)),
        )
      : []
    return {
      watch: [...new Map(watch.map((x) => [x.symbol, x])).values()],
      compare: Array.isArray(parsed.compare)
        ? [...new Set<string>(parsed.compare.filter(ticker))].slice(0, 4)
        : [],
    }
  } catch {
    return empty
  }
}
let state = read()
const listeners = new Set<() => void>()
const publish = () => listeners.forEach((fn) => fn())
const subscribe = (fn: () => void) => {
  listeners.add(fn)
  return () => {
    listeners.delete(fn)
  }
}
function set(next: Personal) {
  state = next
  try {
    localStorage.setItem(key, JSON.stringify(next))
  } catch {
    /* Session-only fallback */
  }
  publish()
}
window.addEventListener('storage', (event) => {
  if (event.key === key || event.key === null) {
    state = read()
    publish()
  }
})
export function usePersonal() {
  return useSyncExternalStore(subscribe, () => state)
}
export function toggleWatch(symbol: string) {
  if (!ticker(symbol)) return
  set({
    ...state,
    watch: state.watch.some((x) => x.symbol === symbol)
      ? state.watch.filter((x) => x.symbol !== symbol)
      : [...state.watch, { symbol, mode: 'amount', quantity: null }],
  })
}
export function clearWatch() {
  set({ ...state, watch: [] })
}
export function seedWatch(symbols: string[]) {
  set({
    ...state,
    watch: [
      ...state.watch,
      ...symbols
        .filter((s) => ticker(s) && !state.watch.some((x) => x.symbol === s))
        .map((symbol) => ({ symbol, mode: 'amount' as const, quantity: null })),
    ],
  })
}
export function setHolding(symbol: string, mode: Holding['mode'], quantity: number | null) {
  set({
    ...state,
    watch: state.watch.map((x) =>
      x.symbol === symbol
        ? {
            symbol,
            mode,
            quantity: quantity !== null && Number.isFinite(quantity) && quantity > 0 ? quantity : null,
          }
        : x,
    ),
  })
}
export function toggleCompare(symbol: string) {
  if (!ticker(symbol)) return
  if (state.compare.includes(symbol)) set({ ...state, compare: state.compare.filter((x) => x !== symbol) })
  else if (state.compare.length < 4) set({ ...state, compare: [...state.compare, symbol] })
}

export function setCompare(compare: string[]) {
  set({ ...state, compare: [...new Set(compare.filter(ticker))].slice(0, 4) })
}

export function importPersonalWatchlist(
  holdings: Holding[],
  compareSymbols: string[] = [],
  mode: 'merge' | 'replace' = 'merge',
): number {
  const validHoldings = holdings.filter(
    (x) =>
      x &&
      ticker(x.symbol) &&
      (x.mode === 'amount' || x.mode === 'shares') &&
      (x.quantity === null || (Number.isFinite(x.quantity) && x.quantity > 0)),
  )
  const nextWatchMap = new Map<string, Holding>(
    mode === 'replace' ? [] : state.watch.map((h) => [h.symbol, h]),
  )
  for (const h of validHoldings) {
    nextWatchMap.set(h.symbol, { symbol: h.symbol, mode: h.mode, quantity: h.quantity })
  }
  const validCompare = compareSymbols.filter(ticker)
  const nextCompare =
    mode === 'replace'
      ? [...new Set(validCompare)].slice(0, 4)
      : [...new Set([...state.compare, ...validCompare])].slice(0, 4)
  set({
    watch: [...nextWatchMap.values()],
    compare: nextCompare,
  })
  return validHoldings.length
}
