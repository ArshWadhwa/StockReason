import { useData } from './client'
import { day, pct } from './format'
import { ErrorState, Link, Loading } from './ui'
import { stockPath, useDashboard } from './context'
import type { Risk as ArchivedData } from './types'

export default function Archive() {
  const { cohort } = useDashboard()
  const saved = useData<ArchivedData>('/risk?cohort=' + cohort)
  const intervals = saved.value?.data.intervals ?? []
  return saved.error ? (
    <ErrorState message={saved.error} retry={saved.retry} />
  ) : !saved.value ? (
    <Loading />
  ) : (
    <div className="sr-scroll-table">
      <table>
        <thead>
          <tr>
            <th>Symbol</th>
            <th>Reference date</th>
            <th>Saved interval</th>
            <th>Observed coverage</th>
          </tr>
        </thead>
        <tbody>
          {intervals.map((row) => (
            <tr key={row.symbol}>
              <th>
                <Link href={stockPath(row.symbol)}>{row.symbol}</Link>
              </th>
              <td>{day(row.as_of)}</td>
              <td>
                {pct(row.lower)} to {pct(row.upper)}
              </td>
              <td>{pct(row.observed_coverage)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
