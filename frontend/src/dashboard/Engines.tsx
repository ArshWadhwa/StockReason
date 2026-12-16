import { useState } from 'react'
import { useData } from './client'
import { stockPath } from './context'
import { cleanName, dailyMove, dateText, pct, rank, signed } from './format'
import { usePersonal } from './personalStore'
import type { Prediction } from './predictionTypes'
import { State } from './shared'
import { Link } from './ui'

type Engine = {
  engine_id: string
  domain_label: string
  engine_label: string
  target_definition: string
  output_units: string
  horizon_sessions: number
}
type Catalogue = { release_version: string; engines: Record<string, Engine> }
type SearchRow = { symbol: string; name: string | null; liquid: boolean }
type StockOutput = Prediction & {
  volatility_warning?: unknown
  engines: Record<string, { value: number | null }>
}

function engineValue(engine: Engine, prediction: StockOutput | undefined) {
  if (!prediction || prediction.volatility_warning) return null
  const value = prediction.engines[engine.engine_id]?.value
  if (value == null) return null
  switch (engine.output_units) {
    case 'daily_fractional_volatility': return dailyMove(value)
    case 'fractional_return': return signed(value)
    case 'probability': return pct(value)
    case 'cross_sectional_score_and_rank':
      return prediction.rank ? `${rank(prediction.rank.rank)} / ${prediction.rank.size}` : null
    default: return null
  }
}

export default function Engines() {
  const catalogue = useData<Catalogue>('/engines')
  const index = useData<SearchRow[]>('/search-index')
  const { watch } = usePersonal()
  const [selected, setSelected] = useState('')
  const stocks = index.value?.data ?? []
  const known = new Set(stocks.map((stock) => stock.symbol))
  const symbol = (known.has(selected) && selected)
    || watch.find((holding) => known.has(holding.symbol))?.symbol
    || stocks.find((stock) => stock.liquid)?.symbol
    || stocks[0]?.symbol
    || ''
  const output = useData<StockOutput>(symbol ? `/stocks/${encodeURIComponent(symbol)}/predictions` : '')
  const release = catalogue.value?.data

  return (
    <div style={{ display: 'grid', gap: 18 }}>
      <header>
        <h1>Model Engines</h1>
        {release && <p>{release.release_version}{output.value && ` · ${dateText(output.value.as_of)} snapshot`}</p>}
      </header>
      {stocks.length > 0 ? (
        <div className="line">
          <label>
            Stock for engine outputs{' '}
            <select style={{ maxWidth: 'min(100%, 420px)' }} value={symbol} onChange={(event) => setSelected(event.target.value)}>
              {stocks.map((stock) => (
                <option key={stock.symbol} value={stock.symbol}>
                  {stock.symbol}{stock.name ? ` · ${cleanName(stock.name)}` : ''}
                </option>
              ))}
            </select>
          </label>
          <Link href={stockPath(symbol)}>Open {symbol} stock page →</Link>
        </div>
      ) : !index.value ? <State request={index} /> : null}
      {symbol && !output.value && <State request={output} />}
      {release ? (
        <div className="quant-grid">
          {Object.values(release.engines).map((engine) => {
            const value = engineValue(engine, output.value?.data)
            return (
              <article key={engine.engine_id} className="bento-card" aria-label={engine.engine_label}>
                <h2>{engine.engine_label}</h2>
                <p>{engine.target_definition}</p>
                {value && <strong>{value}</strong>}
              </article>
            )
          })}
        </div>
      ) : <State request={catalogue} />}
    </div>
  )
}
