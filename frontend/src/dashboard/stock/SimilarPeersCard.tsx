import { GitCompareArrows } from 'lucide-react'
import { stockPath } from '../context'
import { change, cleanName, count, pct, priceInr, probability, signed, traded, valid } from '../format'
import { toggleCompare, usePersonal } from '../personalStore'
import type { Row } from '../selectors'
import { Sparkline, useSparklines } from '../Sparkline'
import { Link } from '../ui'
import { StockHeading } from './StockHeading'
import { selectSimilarPeers } from './stockMetrics'

export function SimilarPeersCard({ row, peerRows }: { row: Row; peerRows: Row[] }) {
  const { compare } = usePersonal()
  const peers = selectSimilarPeers(row, peerRows, 5)
  const sparklines = useSparklines(
    [row.symbol, ...peers.map((p) => p.symbol)],
    21,
  )

  const tableRows = [row, ...peers]

  return (
    <article className="st-card st-surf-white st-span-12" aria-label="Similar-Risk Peers">
      <StockHeading
        line1="SIMILAR-RISK"
        line2="PEERS"
        right={
          <span style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--card-muted)' }}>
            Matched by vol. pct &amp; rank quintile (Liquid 400)
          </span>
        }
      />

      {row.volatility_warning || !peers.length ? (
        <p className="st-subline">
          {row.volatility_warning
            ? 'Similar-risk peer matching is paused while this listing is under split-boundary review.'
            : 'No eligible Liquid 400 peers with matching risk coverage available.'}
        </p>
      ) : (
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5 }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--card-line)', color: 'var(--card-muted)', fontSize: 11, textTransform: 'uppercase' }}>
                <th align="left" style={{ padding: '6px 6px 8px 0', whiteSpace: 'nowrap' }}>Listing</th>
                <th align="left" style={{ padding: '6px 6px 8px', whiteSpace: 'nowrap' }}>21d Trend</th>
                <th align="right" style={{ padding: '6px 6px 8px', whiteSpace: 'nowrap' }}>Close</th>
                <th align="right" style={{ padding: '6px 6px 8px', whiteSpace: 'nowrap' }}>Rank</th>
                <th align="right" style={{ padding: '6px 6px 8px', whiteSpace: 'nowrap' }}>Exp. RMS</th>
                <th align="right" style={{ padding: '6px 6px 8px', whiteSpace: 'nowrap' }}>21d Floor</th>
                <th align="right" style={{ padding: '6px 6px 8px', whiteSpace: 'nowrap' }}>Liq. Prob</th>
                <th align="right" style={{ padding: '6px 6px 8px', whiteSpace: 'nowrap' }}>1M Ret</th>
                <th align="right" style={{ padding: '6px 0 8px 6px', whiteSpace: 'nowrap' }}>Compare</th>
              </tr>
            </thead>
            <tbody>
              {tableRows.map((item, idx) => {
                const isSelf = idx === 0
                const inCompare = compare.includes(item.symbol)
                return (
                  <tr
                    key={item.symbol}
                    style={{
                      borderBottom: idx < tableRows.length - 1 ? '1px solid var(--card-line)' : 'none',
                      background: isSelf ? 'rgba(79, 70, 229, 0.05)' : undefined,
                    }}
                  >
                    <td style={{ padding: '9px 8px 9px 0', whiteSpace: 'nowrap' }}>
                      {isSelf ? (
                        <strong style={{ color: 'var(--card-ink)' }}>{item.symbol} (Selected)</strong>
                      ) : (
                        <Link
                          href={stockPath(item.symbol) + '?universe=liquid'}
                          style={{ fontWeight: 700, color: 'var(--card-ink)', textDecoration: 'none' }}
                          title={item.name ? cleanName(item.name) : item.symbol}
                        >
                          {item.symbol}
                        </Link>
                      )}
                      <div style={{ fontSize: 11, color: 'var(--card-muted)' }}>
                        {traded(item.turnover_value) ?? '—'}
                      </div>
                    </td>
                    <td style={{ padding: '8px 6px', width: 80 }}>
                      <Sparkline
                        series={sparklines[item.symbol]}
                        width={76}
                        height={24}
                        positive={(item.ret_21d ?? 0) >= 0}
                      />
                    </td>
                    <td align="right" style={{ padding: '8px 6px', fontWeight: 600, whiteSpace: 'nowrap' }}>
                      {priceInr(item.close)}
                    </td>
                    <td align="right" style={{ padding: '8px 6px', whiteSpace: 'nowrap' }}>
                      #{count(item.rank)}
                    </td>
                    <td align="right" style={{ padding: '8px 6px', whiteSpace: 'nowrap' }}>
                      {valid(item.daily_rms_return) ? `±${(item.daily_rms_return * 100).toFixed(2)}%` : pct(item.daily_rms_return)}
                    </td>
                    <td align="right" style={{ padding: '8px 6px', whiteSpace: 'nowrap' }}>
                      {signed(item.raw_return_floor)}
                    </td>
                    <td align="right" style={{ padding: '8px 6px', whiteSpace: 'nowrap' }}>
                      {probability(item.liquidity_probability) ?? '—'}
                    </td>
                    <td
                      align="right"
                      style={{
                        padding: '8px 6px',
                        fontWeight: 700,
                        whiteSpace: 'nowrap',
                        color: valid(item.ret_21d)
                          ? item.ret_21d >= 0
                            ? 'var(--st-candle-up)'
                            : 'var(--st-candle-down)'
                          : 'var(--card-muted)',
                      }}
                    >
                      {change(item.ret_21d) ?? '—'}
                    </td>
                    <td align="right" style={{ padding: '8px 0 8px 6px', whiteSpace: 'nowrap' }}>
                      {!isSelf && (
                        <button
                          type="button"
                          className={`st-preset-btn${inCompare ? ' active' : ''}`}
                          style={{ minHeight: 26, padding: '0 9px', fontSize: 11, whiteSpace: 'nowrap' }}
                          aria-pressed={inCompare}
                          onClick={() => toggleCompare(item.symbol)}
                        >
                          <GitCompareArrows size={12} style={{ marginRight: 4, verticalAlign: '-2px' }} />
                          {inCompare ? 'Added' : 'Compare'}
                        </button>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      <p className="st-subline">
        Similar-risk peers share comparable volatility percentile and rank quintile; similarity is not an investment recommendation.
      </p>
    </article>
  )
}
