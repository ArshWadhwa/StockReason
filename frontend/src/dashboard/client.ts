import { useEffect, useSyncExternalStore } from 'react'
import type { Envelope, Meta } from './types'
import { mismatch } from './copy'
type State<T> = { value?: Envelope<T>; error?: string }
const cache = new Map<string, State<unknown>>(),
  pending = new Map<string, Promise<void>>()
const empty = {},
  listeners = new Set<() => void>()
const subscribe = (fn: () => void) => {
  listeners.add(fn)
  return () => {
    listeners.delete(fn)
  }
}
function emit() {
  listeners.forEach((fn) => fn())
}
export function peek<T>(path: string) {
  return cache.get(path)?.value as Envelope<T> | undefined
}
type MockModule = { getMockEnvelope: <T>(path: string) => Envelope<T> | null }
const mockModules = import.meta.glob('./mockData.ts') as Record<string, () => Promise<MockModule>>
let cachedMockLoader: Promise<MockModule | null> | null = null
function loadMock(): Promise<MockModule | null> {
  if (!cachedMockLoader) {
    const loader = mockModules['./mockData.ts']
    cachedMockLoader = loader ? loader().catch(() => null) : Promise.resolve(null)
  }
  return cachedMockLoader
}
async function read<T>(path: string) {
  if (import.meta.env.VITE_USE_MOCK === '1') {
    const mod = await loadMock()
    const mocked = mod?.getMockEnvelope<T>(path)
    if (mocked) return mocked
  }
  const response = await fetch('/api/v2' + path, { cache: 'no-store' })
  if (response.status === 404) throw Error('unknown')
  if (!response.ok) throw Error(response.status === 503 ? 'check' : 'failed')
  const body: Envelope<T> = await response.json()
  if (body.status !== 'available') throw Error('check')
  if (path === '/engines') {
    // The engine catalogue is release metadata, independent of the daily snapshot.
    return { ...body, data: body as unknown as T }
  }
  if (body.data == null) throw Error('check')
  return body
}

function snapshotMatches(path: string, value: Envelope<unknown>, meta: Envelope<Meta>) {
  const archive = meta.data.market_archive
  const archivePath =
    path === '/evidence' || path === '/limits' || path.startsWith('/risk?') || path.startsWith('/sparklines?')
  const date = archivePath && archive ? archive.as_of : meta.as_of
  const hash = archivePath && archive ? archive.sha256 : meta.data.manifest_hash
  return value.as_of === date && (!value.snapshot_sha256 || value.snapshot_sha256 === hash)
}

let epoch = 0
function reset() {
  epoch++
  pending.clear()
  cache.clear()
  emit()
}
function fetchData(path: string, force = false): Promise<void> {
  if (pending.has(path)) return pending.get(path)!
  if (!force && cache.has(path)) return Promise.resolve()
  const generation = epoch
  const task = (async () => {
    try {
      if (path !== '/meta') await fetchData('/meta')
      const start = peek<Meta>('/meta')
      if (path !== '/meta' && !start) throw Error('check')
      const value = await read<Meta>(path)
      if (generation !== epoch) return
      if (path === '/meta') {
        if (
          (start && (
            start.data.manifest_hash !== value.data.manifest_hash ||
            start.as_of !== value.as_of ||
            start.data.market_archive?.sha256 !== value.data.market_archive?.sha256
          )) ||
          cache.get(path)?.error
        )
          reset()
      } else if (path !== '/risk-evidence' && path !== '/engines') {
        if (!start || !snapshotMatches(path, value, start)) {
          // A publication can land between the metadata and data requests.
          await fetchData('/meta', true)
          if (generation !== epoch) return
          throw Error('check')
        }
        if (path === '/risk-forward') {
          const next = (value.data as unknown as { current_receipt_sha256?: string }).current_receipt_sha256
          const previous = peek<{ current_receipt_sha256?: string }>(path)?.data.current_receipt_sha256
          if ((previous && previous !== next) || cache.get(path)?.error) {
            reset()
            cache.set('/meta', { value: start })
          }
        } else if (
          path.startsWith('/risk-screener') ||
          path.endsWith('/predictions') ||
          path.startsWith('/compare?') ||
          path.startsWith('/market-pulse?')
        ) {
          const forward = peek<{ current_receipt_sha256?: string }>('/risk-forward')?.data
            .current_receipt_sha256
          if (forward && forward !== value.current_receipt_sha256) throw Error('check')
        }
      }
      cache.set(path, { value })
    } catch (e) {
      if (generation !== epoch) return
      const reason = e instanceof Error ? e.message : 'failed'
      if (path === '/meta' || (path === '/risk-forward' && cache.has(path))) reset()
      cache.set(path, { error: reason === 'check' ? mismatch : reason })
    } finally {
      if (epoch === generation) pending.delete(path)
      emit()
    }
  })()
  pending.set(path, task)
  return task
}
export function usePolling() {
  useEffect(() => {
    // Establish a comparison point even on routes without a progress card.
    void fetchData('/risk-forward')
    const check = async () => {
      await fetchData('/meta', true)
      await fetchData('/risk-forward', true)
    }
    const timer = setInterval(check, 60000)
    window.addEventListener('focus', check)
    return () => {
      clearInterval(timer)
      window.removeEventListener('focus', check)
    }
  }, [])
}
export function useData<T>(path: string) {
  const state = useSyncExternalStore(subscribe, () => cache.get(path) ?? empty) as State<T>
  useEffect(() => {
    if (path && !state.error && !state.value) void fetchData(path)
  }, [path, state])
  return {
    ...state,
    retry: () => {
      reset()
    },
  }
}
