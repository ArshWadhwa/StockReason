import { useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { useData } from './client'
import { useDashboard } from './context'
import { copy, mismatch } from './copy'
import { usePersonal } from './personalStore'
import type { Prediction } from './predictionTypes'
import { useScreener } from './risk_first_data'
import { join } from './selectors'
import { State, Warning } from './shared'
import type { Stock as Detail } from './types'
import { Link } from './ui'
import { useRows } from './useRows'
import { CandlestickChart } from './stock/CandlestickChart'
import { GapRiskCard } from './stock/GapRiskCard'
import { MarketSensitivityCard } from './stock/MarketSensitivityCard'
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
  const risk = useScreener(outside)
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

  if (!d?.ranked || !risk.value || !meta) {
    return (
      <div className="st-terminal-page">
        {back}
        <h1 className="st-company-title">{symbol}</h1>
        <State request={!d?.ranked ? detail : risk} />
        <div>
          <button type="button" className="st-action-btn" onClick={() => search()}>
            {copy.searchStocks}
          </button>
        </div>
      </div>
    )
  }

  const riskRow = risk.value.data.rows.find((v) => v.symbol === symbol)
  if (
    detail.value?.as_of !== risk.value.as_of ||
    d.ranked.symbol !== symbol ||
    d.ranked.date !== detail.value?.as_of ||
    risk.value.data.forward.available_through !== detail.value?.as_of ||
    d.cohort !== activeCohort ||
    (riskRow && (riskRow.return_rank !== d.ranked.rank || riskRow.quintile !== d.ranked.quintile))
  ) {
    return (
      <div className="st-terminal-page">
        <h1>{symbol}</h1>
        <State request={{ error: mismatch, retry: risk.retry }} />
      </div>
    )
  }

  const r = {
    ...join(d.ranked, riskRow),
    volatility_warning: d.volatility_warning ?? riskRow?.volatility_warning,
  }
  const warning = r.volatility_warning
  const quarantined = Boolean(warning)
  const predData = predictions.value?.data
  const ext = predData?.extras ?? {}
  const isWatched = watch.some((w) => w.symbol === symbol)
  const isCompared = compare.includes(symbol)

  return (
    <div className="st-terminal-page">
      {back}
      <Warning row={r} />

      <StockHeader
        symbol={symbol}
        row={r}
        outside={outside}
        quarantined={quarantined}
        isWatched={isWatched}
        isCompared={isCompared}
        extras={ext}
        onSearch={() => search()}
      />

      {/* Clean 12-Column Bento Terminal */}
      <div className="st-bento-grid">
        {/* Row 1: Full-Width Price Performance Chart (12 cols) */}
        <CandlestickChart key={symbol} data={d} rawFloor={r.raw_return_floor} quarantined={quarantined} />

        {/* Row 2: 4-Up Core Predictive Intelligence */}
        <PredictiveIntelligenceRow
          row={r}
          cohortRows={cohortRows.rows ?? []}
          medianDailyRms={risk.value.data.summary_stats?.median_daily_rms}
          medianDownsideFloor={
            risk.value.data.summary_stats?.median_raw_return_floor ??
            risk.value.data.median_raw_return_floor
          }
          predictions={predData}
        />

        {/* Row 3: Return Rank + Risk Profile + Market Sensitivity (4 + 4 + 4) */}
        <ReturnRankCard row={r} cohort={cohort} outside={outside} priorDate={d.prior_date} />
        <RiskProfileCard row={r} cohortRows={cohortRows.rows ?? []} cohort={cohort} outside={outside} />
        <MarketSensitivityCard
          data={d}
          beta60={predData?.beta_60}
          betaReason={predData?.beta_reason}
          quarantined={quarantined}
        />

        {/* Row 4: Position Simulator + Ownership Structure (6 + 6) */}
        <PositionSimulatorCard
          row={r}
          mode={simMode}
          setMode={setSimMode}
          rawInput={simInput}
          setRawInput={setSimInput}
        />
        <OwnershipCard
          row={r}
          ownership={predData?.ownership}
          institutionalPct={d.institutional_pct}
          asOf={detail.value?.as_of ?? d.prior_date}
        />

        {/* Row 5: Rank Trajectory + Overnight Gap Risk (6 + 6) */}
        <RankTrajectoryCard data={d} />
        <GapRiskCard predictions={predData} quarantined={quarantined} />

        {/* Row 6: Similar-Risk Peers (12 cols) */}
        <SimilarPeersCard row={r} peerRows={peers.rows ?? []} />
      </div>
    </div>
  )
}
