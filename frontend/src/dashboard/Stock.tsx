import { useState } from 'react'
import { ArrowLeft, Bookmark, GitCompareArrows, Search } from 'lucide-react'
import { useData } from './client'
import { useDashboard } from './context'
import { copy, missing, mismatch, universe } from './copy'
import { change, cleanName, dateText, priceInr, tickerStyle, valid } from './format'
import { DevPanel } from './mode'
import { toggleCompare, toggleWatch, usePersonal } from './personalStore'
import type { Prediction } from './predictionTypes'
import { useScreener, type RiskProof } from './risk_first_data'
import { join } from './selectors'
import { State, Warning } from './shared'
import type { Stock as Detail } from './types'
import { Link } from './ui'
import { useRows } from './useRows'
import { CandlestickChart } from './stock/CandlestickChart'
import { GapRiskCard } from './stock/GapRiskCard'
import { MarketSensitivityCard } from './stock/MarketSensitivityCard'
import { ModelAgreementCard } from './stock/ModelAgreementCard'
import { NineEnginesFlowerCard } from './stock/NineEnginesFlowerCard'
import { OwnershipCard } from './stock/OwnershipCard'
import { PositionSimulatorCard } from './stock/PositionSimulatorCard'
import { PredictiveIntelligenceRow } from './stock/PredictiveIntelligenceRow'
import { RankTrajectoryCard } from './stock/RankTrajectoryCard'
import { ResearchIntegrityCard } from './stock/ResearchIntegrityCard'
import { ReturnRankCard } from './stock/ReturnRankCard'
import { RiskProfileCard } from './stock/RiskProfileCard'
import { SimilarPeersCard } from './stock/SimilarPeersCard'
import { TradingActivityCard } from './stock/TradingActivityCard'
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
  const evidence = useData<RiskProof>('/risk-evidence')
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

      {/* Canvas Stock Identity Header (No White Wrapper Card) */}
      <header className="st-header-canvas">
        <div className="st-identity-cluster">
          <span className="st-monogram" style={tickerStyle(symbol)}>
            {symbol.slice(0, 2)}
          </span>
          <div style={{ minWidth: 0 }}>
            <h1 className="st-company-title" title={r.name ?? undefined}>
              {r.name ? cleanName(r.name) : symbol}
            </h1>
            <div className="st-identity-meta">
              <span className="st-ticker-code">{symbol}</span>
              <span>· {r.liquid ? universe.liquid : universe.full}</span>
              {outside && (
                <span className="tag" title={copy.notInTheTop400RankedAgainst}>
                  Not in the Top 400
                </span>
              )}
              {r.is_fund && <span>· {copy.fund}</span>}
              {ext.is_prolonged_suspension === 1 && (
                <span className="bento-pill warn">Prolonged suspension</span>
              )}
              {ext.is_trading_resumption === 1 && (
                <span className="bento-pill warn">Trading resumption</span>
              )}
            </div>
          </div>
        </div>

        <div className="st-price-cluster">
          <div className="st-price-block">
            <div className="st-price-row">
              <strong className="st-hero-price">{priceInr(r.close)}</strong>
              {quarantined ? (
                <span className="bento-pill warn">Split review</span>
              ) : (
                valid(r.ret_21d) && (
                  <span className={`bento-pill ${r.ret_21d >= 0 ? 'pos' : 'neg'}`}>
                    {change(r.ret_21d)} (1M)
                  </span>
                )
              )}
            </div>
            <div className="st-price-caption">
              Verified {copy.close.toLowerCase()} · {dateText(r.close_date) ?? missing}
            </div>
          </div>

          <div className="st-action-group" role="group" aria-label="Stock actions">
            <button
              type="button"
              className={`st-action-btn${isWatched ? ' active' : ''}`}
              aria-pressed={isWatched}
              onClick={() => toggleWatch(symbol)}
            >
              <Bookmark size={14} />
              {isWatched ? 'Watching' : 'Watch'}
            </button>
            <button
              type="button"
              className={`st-action-btn${isCompared ? ' active' : ''}`}
              aria-pressed={isCompared}
              onClick={() => toggleCompare(symbol)}
            >
              <GitCompareArrows size={14} />
              {isCompared ? 'In Compare' : 'Compare'}
            </button>
            <button type="button" className="st-action-btn" onClick={() => search()}>
              <Search size={14} />
              Open stock
            </button>
          </div>
        </div>
      </header>

      {/* 12-Column Bento Intelligence Terminal */}
      <div className="st-bento-grid">
        {/* Section A: Price Performance (8 cols) + Return Rank & Position Simulator (4 cols stacked) */}
        <CandlestickChart key={symbol} data={d} rawFloor={r.raw_return_floor} quarantined={quarantined} />
        <div className="st-span-4 st-stack-col">
          <ReturnRankCard row={r} cohort={cohort} outside={outside} priorDate={d.prior_date} />
          <PositionSimulatorCard
            row={r}
            mode={simMode}
            setMode={setSimMode}
            rawInput={simInput}
            setRawInput={setSimInput}
          />
        </div>

        {/* Section B: 4-Up Predictive Intelligence */}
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

        {/* Section C: Risk Profile (4) + Rank Trajectory (4) + Market Sensitivity (4) */}
        <RiskProfileCard row={r} cohortRows={cohortRows.rows ?? []} cohort={cohort} outside={outside} />
        <RankTrajectoryCard data={d} />
        <MarketSensitivityCard
          data={d}
          beta60={predData?.beta_60}
          betaReason={predData?.beta_reason}
          quarantined={quarantined}
        />

        {/* Section D: Ownership Structure (5) + Trading & Delivery Activity (7) */}
        <OwnershipCard
          row={r}
          ownership={predData?.ownership}
          institutionalPct={d.institutional_pct}
          asOf={detail.value?.as_of ?? d.prior_date}
        />
        <TradingActivityCard data={d} row={r} />

        {/* Section E: Nine Risk Engines (5) + Model Agreement (4) + Overnight Gap Risk (3) */}
        <NineEnginesFlowerCard predictions={predData} evidence={evidence.value?.data} />
        <ModelAgreementCard predictions={predData} quarantined={quarantined} />
        <GapRiskCard predictions={predData} quarantined={quarantined} />

        {/* Section F: Similar-Risk Peers (8) + Model Evidence & Integrity (4) */}
        <SimilarPeersCard row={r} peerRows={peers.rows ?? []} />
        <ResearchIntegrityCard
          data={d}
          predictions={predData}
          evidence={evidence.value?.data}
        />
      </div>

      <DevPanel
        title={copy.stockSourcesRankingRiskPilotNewsSentiment}
        data={{ ranking: d.ranked, risk: riskRow, pilot: d.pilot }}
      >
        {detail.value?.source.map((v) => (
          <p key={v}>
            <a href={'/api/v2/source?path=' + encodeURIComponent(v)}>{v}</a>
          </p>
        ))}
      </DevPanel>
    </div>
  )
}
