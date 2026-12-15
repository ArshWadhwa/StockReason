import { useMemo } from 'react'
import type { Rankings, Cohort } from './types'
import { useDashboard } from './context'
import { useData } from './client'
import { useScreener } from './risk_first_data'
import { join } from './selectors'
import { mismatch } from './copy'
export function useRows(override?: Cohort, research = false) {
  const context = useDashboard()
  const { meta } = context
  const cohort = override ?? context.cohort
  const forward = useData<{ current_receipt_sha256: string }>('/risk-forward')
  const ranks = useData<Rankings>('/rankings?cohort=' + cohort),
    risk = useScreener(cohort === 'full', research)
  const a = ranks.value,
    b = risk.value
  const rows = useMemo(() => {
    if (
      !a ||
      !b ||
      !meta ||
      !forward.value ||
      a.snapshot_sha256 !== meta.manifest_hash ||
      b.snapshot_sha256 !== meta.manifest_hash ||
      (a.qualification !== 'release_candidate_prospective_pending' &&
        b.current_receipt_sha256 !== forward.value.data.current_receipt_sha256) ||
      a.as_of !== b.as_of ||
      a.data.cohort !== cohort ||
      a.data.rows.length !== meta.counts[cohort] ||
      new Set(a.data.rows.map((r) => r.symbol)).size !== a.data.rows.length ||
      b.data.forward.available_through !== a.as_of
    )
      return
    const map = new Map(b.data.rows.map((row) => [row.symbol, row]))
    if (map.size !== b.data.rows.length) return
    const matched = new Set<string>()
    const result = a.data.rows.map((r) => {
      const v = map.get(r.symbol)
      if (v && v.return_rank === r.rank && v.quintile === r.quintile) matched.add(r.symbol)
      return join(r, v, b.data.instruments)
    })
    if (matched.size === map.size && result.every((r) => r.date === a.as_of)) return result
  }, [a, b, meta, cohort, forward.value])
  return {
    rows,
    research: rows ? b?.data.research : undefined,
    summary: rows ? b?.data.summary_stats : undefined,
    prior: a?.data.prior_date,
    state:
      forward.error || !forward.value
        ? forward
        : ranks.error
          ? ranks
          : risk.error
            ? risk
            : !a
              ? ranks
              : !b
                ? risk
                : { error: mismatch, retry: ranks.retry },
  }
}
