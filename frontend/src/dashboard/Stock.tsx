import { useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { useData } from './client'
import { useDashboard } from './context'
import { copy, mismatch } from './copy'
import { dateText } from './format'
import { usePersonal } from './personalStore'
import type { Prediction } from './predictionTypes'
import { useScreener } from './risk_first_data'
import { join } from './selectors'
import { State, Warning } from './shared'
import type { Stock as Detail } from './types'
import { Link } from './ui'
import { useRows } from './useRows'
import { CandlestickChart } from './stock/CandlestickChart'
import { OwnershipCard } from './stock/OwnershipCard'
import { PositionSimulatorCard } from './stock/PositionSimulatorCard'
import { PredictiveIntelligenceRow } from './stock/PredictiveIntelligenceRow'
import { RankTrajectoryCard } from './stock/RankTrajectoryCard'
import { ReturnRankCard } from './stock/ReturnRankCard'
import { RiskProfileCard } from './stock/RiskProfileCard'
import { SimilarPeersCard } from './stock/SimilarPeersCard'
import { StockHeader } from './stock/StockHeader'
import './stock/stock.css'

export default function Stock({ symbol }: { symbol: string }) {
  const [simMode, setSimMode] = useState<'Amount' | 'Shares'>('Amount')
  const [simInput, setSimInput] = useState('50000')
  const { cohort, meta, search } = useDashboard()
  const { watch, compare } = usePersonal()

  const path = '/stocks/' + encodeURIComponent(symbol) + '?cohort='
  const predictions = useData<Prediction>(
    symbol ? '/stocks/' + encodeURIComponent(symbol) + '/predictions' : '',
  )
  const peers = useRows('liquid')
  const initial = useData<Detail>(path + cohort)
  const outside = cohort === 'liquid' && initial.value?.data.ranked === null
  const all = useData<Detail>(outside ? path + 'full' : '')
  const activeCohort = outside ? 'full' : cohort
  const cohortRows = useRows(activeCohort)
  const risk = useScreener(activeCohort === 'full')
  const detail = outside ? all : initial
  const d = detail.value?.data

  const back = (
    <div className="st-breadcrumb">
      <Link
        href="/stocks"
        className="st-breadcrumb-back"
        onClick={(e) => {
          if (history.state?.fromList && !e.metaKey && !e.ctrlKey) {
            e.preventDefault()
            history.back()
          }
        }}
      >
        <ArrowLeft size={16} /> {copy.backToStocks}
      </Link>
      <span style={{ color: 'var(--text-muted)' }}>
        <Link href="/stocks" style={{ color: 'var(--text-muted)', textDecoration: 'none' }}>
          Stocks
        </Link>{' '}
        › <strong style={{ color: 'var(--text-primary)' }}>{symbol}</strong>
      </span>
    </div>
  )

  if (!symbol) {
    return (
      <div className="st-terminal-page">
        <h1>{copy.weDonTHaveThisSymbol}</h1>
        <button type="button" className="st-action-btn" onClick={() => search()}>
          {copy.searchStocks}
        </button>
      </div>
    )
  }

  if (!d || !meta) {
    return (
      <div className="st-terminal-page">
        {back}
        <h1 className="st-company-title">{symbol}</h1>
        <State request={detail} />
        <div>
          <button type="button" className="st-action-btn" onClick={() => search()}>
            {copy.searchStocks}
          </button>
        </div>
      </div>
    )
  }

  const riskRow = risk.value?.data.rows.find((v) => v.symbol === symbol)
  if (
    d.identity.symbol !== symbol ||
    d.cohort !== activeCohort ||
    (d.ranked && d.ranked.date !== detail.value?.as_of) ||
    (d.ranked && riskRow && (riskRow.return_rank !== d.ranked.rank || riskRow.quintile !== d.ranked.quintile))
  ) {
    return (
      <div className="st-terminal-page">
        <h1>{symbol}</h1>
        <State request={{ error: mismatch, retry: risk.retry }} />
      </div>
    )
  }

  const warning = d.volatility_warning ?? riskRow?.volatility_warning
  const r = d.ranked && { ...join(d.ranked, riskRow, risk.value?.data.instruments), volatility_warning: warning }
  const predData = predictions.value?.data
  const ext = predData?.extras ?? {}
  const quarantined = Boolean(warning)
  const latestPrice = d.prices.at(-1)
  const quote = {
    ...d.identity,
    close: d.quote?.close ?? latestPrice?.close ?? null,
    close_date: d.quote?.close_date ?? latestPrice?.date ?? null,
    ret_21d: d.quote?.ret_21d ?? null,
    is_fund: r?.is_fund,
  }
  const intelligence = {
    ...(r ?? quote),
    volatility_warning: warning,
    daily_rms_return: r?.daily_rms_return ?? predData?.modules.pairwise_risk_ranking.prediction,
    overnight_volatility: r?.overnight_volatility ?? predData?.modules.volatility_yz.prediction,
    raw_return_floor: r?.raw_return_floor ?? predData?.modules.raw_downside_floor.prediction,
    liquidity_probability: r?.liquidity_probability ?? predData?.modules.liquidity_regime.prediction,
    settlement_delivery_probability: r?.settlement_delivery_probability ?? predData?.modules.delivery_churn.prediction,
    vol_20d: r?.vol_20d ?? d.quote?.vol_20d,
    vol_60d: r?.vol_60d ?? d.quote?.vol_60d,
    delivery_pct: r?.delivery_pct ?? d.quote?.delivery_pct,
    volatility_percentile: r?.volatility_percentile,
    breakout_watch: r?.breakout_watch ?? predData?.modules.delivery_churn.breakout_watch,
    volume_ratio: r?.volume_ratio ?? ext.vol_ratio_20d,
  }
  const isWatched = watch.some((w) => w.symbol === symbol)
  const isCompared = compare.includes(symbol)

  return (
    <div className="st-terminal-page">
      {back}
      <Warning row={intelligence} />

      <StockHeader
        symbol={symbol}
        row={r ?? quote}
        outside={outside && !d.identity.liquid}
        quarantined={quarantined}
        isWatched={isWatched}
        isCompared={isCompared}
        extras={ext}
        onSearch={() => search()}
      />

      <div className="st-bento-grid">
        <section className="st-span-12 st-forecast-section" aria-labelledby="stock-forecast-heading">
          <div className="st-forecast-heading">
            <h2 id="stock-forecast-heading">Model Forecasts</h2>
            <span>{dateText(detail.value?.as_of)} snapshot</span>
          </div>
          <div className="st-card-group">
            <PredictiveIntelligenceRow
              row={intelligence}
              cohortRows={cohortRows.rows ?? []}
              medianDailyRms={risk.value?.data.summary_stats?.median_daily_rms}
              medianDownsideFloor={
                risk.value?.data.summary_stats?.median_raw_return_floor ??
                risk.value?.data.median_raw_return_floor
              }
              predictions={predData}
            />
            {r && !quarantined && (
              <ReturnRankCard row={r} cohort={cohort} outside={outside} priorDate={d.prior_date} />
            )}
          </div>
        </section>

        <CandlestickChart key={symbol} data={d} rawFloor={intelligence.raw_return_floor} quarantined={quarantined} />

        <div className="st-span-12 st-card-group">
          {r && !quarantined && (
            <RiskProfileCard row={r} cohortRows={cohortRows.rows ?? []} cohort={cohort} outside={outside} />
          )}
          <PositionSimulatorCard
            row={intelligence}
            mode={simMode}
            setMode={setSimMode}
            rawInput={simInput}
            setRawInput={setSimInput}
          />
          <OwnershipCard
            row={r ?? undefined}
            ownership={predData?.ownership}
            institutionalPct={d.institutional_pct}
            asOf={detail.value?.as_of ?? d.prior_date}
          />
        </div>
        {r && !quarantined && d.history.filter((point) => !d.rank_history_warning_from || point.date < d.rank_history_warning_from).length >= 2 &&
          <RankTrajectoryCard data={d} />
        }
        {r && !quarantined && <SimilarPeersCard row={r} peerRows={peers.rows ?? []} />}
      </div>
    </div>
  )
}
