import { PanelRightOpen } from 'lucide-react'
import { StockActions } from './PersonalActions'
import { useDashboard, stockPath } from './context'
import { Link } from './ui'
import type { Row } from './selectors'
import { copy, labels, type Field } from './copy'
import { InfoPopover, Value } from './shared'
import { cleanName } from './format'

export function Table({
  rows,
  columns,
  sort,
  desc,
  onSort,
  prior,
  combined = false,
  onPeek,
}: {
  rows: Row[]
  columns: Field[]
  sort?: string
  desc?: boolean
  onSort?: (k: Field) => void
  prior?: string
  combined?: boolean
  onPeek?: (symbol: string) => void
}) {
  const { cohort } = useDashboard()
  const keys: Field[] =
    columns[0] === 'rank' ? ['rank', 'company', ...columns.slice(1)] : ['company', ...columns]
  return (
    <div className="tableWrap auditedTable" tabIndex={0} aria-label="Stock table">
      <table>
        <thead>
          <tr>
            {keys.map((k) => (
              <th
                key={k}
                scope="col"
                data-key={k}
                className={k === 'company' ? 'companyCell' : 'num'}
                aria-sort={sort === k ? (desc ? 'descending' : 'ascending') : undefined}
              >
                <div style={{ display: 'inline-flex', alignItems: 'center', justifyContent: k === 'company' ? 'flex-start' : 'flex-end', gap: 4, width: '100%' }}>
                  {(() => {
                    const label = k === 'rank' ? 'Rank' : labels[k]
                    const arrow =
                      sort === k ? (
                        <span aria-hidden="true">{desc ? '▼' : '▲'}</span>
                      ) : (
                        <span aria-hidden="true" style={{ opacity: 0.35 }}>
                          ↕
                        </span>
                      )
                    return onSort ? (
                      <>
                        <button
                          onClick={() => onSort(k)}
                          style={{
                            display: 'inline',
                            minWidth: 0,
                            minHeight: 0,
                            border: 'none',
                            background: 'transparent',
                            padding: 0,
                            fontWeight: 600,
                            cursor: 'pointer',
                          }}
                        >
                          {label} {arrow}
                        </button>
                        <InfoPopover term={k} />
                      </>
                    ) : (
                      <>
                        <span>{label}</span>
                        <InfoPopover term={k} />
                      </>
                    )
                  })()}
                  {k === 'raw_return_floor' && <small className="forwardBadge">Forward test</small>}
                </div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.symbol}>
              {keys.map((k) =>
                k === 'company' ? (
                  <th key={k} scope="row" className="companyCell">
                    <Link href={stockPath(r.symbol) + '?universe=' + cohort}>{r.symbol}</Link>
                    {r.name && (
                      <small title={r.name} className="companyName">
                        {cleanName(r.name)}
                      </small>
                    )}
                    {cohort === 'full' && r.liquid && <small title={copy.top400}>L400</small>}
                    {r.is_fund && <small>{copy.fund.trim()}</small>}
                    {r.volatility_warning && <small className="amber">Split boundary under review</small>}
                    <StockActions compact symbol={r.symbol} />
                    {onPeek && (
                      <button
                        type="button"
                        className="icon"
                        aria-label="Quick peek"
                        title="Quick peek"
                        onClick={() => onPeek(r.symbol)}
                      >
                        <PanelRightOpen size={16} />
                      </button>
                    )}
                  </th>
                ) : (
                  <td key={k} data-key={k} className="num">
                    <span className="cellName">{labels[k]}</span>
                    <Value r={r} k={k} prior={prior} />
                    {combined && k === 'close' && (
                      <small>
                        1-Month <Value r={r} k="ret_21d" />
                      </small>
                    )}
                    {combined && k === 'volatility_percentile' && (
                      <small>
                        <Value r={r} k="daily_rms_return" />
                      </small>
                    )}
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
