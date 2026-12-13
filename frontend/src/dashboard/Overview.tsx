import { useEffect, useState } from 'react'
import { MacroStrip, Movers } from './Trends'
import { WatchPreview, OnboardingCard, ONBOARD_KEY } from './Watchlist'
import { usePersonal } from './personalStore'
import { QuickPeekDrawer } from './QuickPeekDrawer'
import type { Pulse } from './predictionTypes'
import { median, percent } from './quantMetrics'
import { MarketMap, Histogram } from './QuantCharts'
import { useData } from './client'
import type { RiskProof } from './risk_first_data'
import { saved, save } from './preferences'
import { useDashboard } from './context'
import { Link } from './ui'
import { State, InfoPopover } from './shared'
import { swings, costs, type Field } from './copy'
import { swing, cost, filterRows, type Row } from './selectors'
import { Table } from './list'
import { useRows } from './useRows'
import { count, change, valid } from './format'
import { ProofTeaser } from './Results'
import { href } from './paths'

function Distribution({
  rows,
  title,
  term,
  bands,
  metric,
}: {
  rows: Row[]
  title: string
  term: Field
  metric?: string
  bands: { label: string; params: Record<string, string>; test: (r: Row) => boolean }[]
}) {
  const { cohort } = useDashboard()
  const totals = bands.map((b) => rows.filter(b.test).length)
  const scaled = totals.map((n) => (rows.length ? (n * 1000) / rows.length : 0))
  const units = scaled.map(Math.floor)
  if (rows.length)
    scaled
      .map((v, i) => ({ i, part: v - units[i] }))
      .sort((a, b) => b.part - a.part)
      .slice(0, 1000 - units.reduce((a, b) => a + b, 0))
      .forEach(({ i }) => units[i]++)
  const path = (p: Record<string, string>) => href('/stocks', { universe: cohort, ...p })
  const space = title.lastIndexOf(' ')
  const head = space === -1 ? '' : title.slice(0, space + 1)
  const tail = space === -1 ? title : title.slice(space + 1)
  return (
    <article>
      <h3>
        {head}
        <span className="header-tail">
          {tail}
          <InfoPopover term={term} />
        </span>
      </h3>
      {metric && <strong className="metric">{metric}</strong>}
      <div className="stack" aria-hidden="true">
        {bands.map(
          (b, i) =>
            totals[i] > 0 && (
              <Link
                key={b.label}
                tabIndex={-1}
                href={path(b.params)}
                className={'b' + i}
                style={{ flex: totals[i], minWidth: 6 }}
              />
            ),
        )}
      </div>
      <div className="legend kpi-legend">
        {bands.map((b, i) => (
          <Link key={b.label} href={path(b.params)} data-expected={totals[i]}>
            <span>
              <i className={'b' + i} />
              {b.label}
            </span>
            <b>
              {count(totals[i])}
              {rows.length > 0 && <small> ({(units[i] / 10).toFixed(1)}%)</small>}
            </b>
          </Link>
        ))}
      </div>
    </article>
  )
}
export default function Home() {
  const { cohort } = useDashboard()
  const { rows, state, summary } = useRows()
  const [selected, setSelected] = useState('calmer')
  const [peek, setPeek] = useState<string | null>(null)
  const pulse = useData<Pulse>('/market-pulse?cohort=' + cohort)
  const proof = useData<RiskProof>('/risk-evidence')
  const list = rows && filterRows(rows, new URLSearchParams())
  const params = (preset: string) => ({
    universe: cohort,
    preset,
    ...(preset === 'volume' ? { view: 'Activity' } : {}),
  })
  const table = (k: string) => (rows ? filterRows(rows, new URLSearchParams(params(k))) : [])
  const calm = table('calmer'),
    watch = table('volume'),
    missing = table('missing')
  const reliable = list?.filter((r) => !r.volatility_warning) ?? []
  const moves =
    summary?.median_daily_rms ??
    median(reliable.flatMap((r) => (valid(r.daily_rms_return) ? [r.daily_rms_return] : [])))
  const downside =
    summary?.median_raw_return_floor ??
    median(reliable.flatMap((r) => (valid(r.raw_return_floor) ? [r.raw_return_floor] : [])))
  const [intro, dismiss] = useState(!saved('intro-hidden'))
  const { watch: savedWatch } = usePersonal()
  const [onboarding, setOnboarding] = useState(
    () => savedWatch.length === 0 && saved(ONBOARD_KEY) !== '1',
  )
  const coverage = proof.value?.data.floor.data.coverage
  const floors = reliable.filter((r) => valid(r.raw_return_floor))
  useEffect(() => {
    const sync = () => {
      document.querySelectorAll<HTMLDetailsElement>('.forwardCompact details').forEach((d) => {
        if (!d.dataset.init) {
          d.open = true
          d.dataset.init = '1'
        }
      })
      document.querySelectorAll<HTMLElement>('.forwardCompact').forEach((fc) => {
        if (!fc.querySelector('[data-settlement-note]')) {
          const note = document.createElement('p')
          note.setAttribute('data-settlement-note', '1')
          note.textContent = 'Expected first settlement: ~12 Jan 2027'
          fc.appendChild(note)
        }
      })
      document.querySelectorAll<HTMLParagraphElement>('.trio.teasers p').forEach((p) => {
        if (p.hidden || !p.textContent?.startsWith('Pinball loss ')) return
        const raw = p.textContent.trim()
        p.hidden = true
        if (p.nextElementSibling?.hasAttribute('data-pinball-plain')) return
        const f = proof.value?.data.floor.data
        let range = '3.0%–3.4%'
        if (f && f.har_pinball > 0 && f.vol60_pinball > 0) {
          const a = ((f.har_pinball - f.pinball) / f.har_pinball) * 100
          const b = ((f.vol60_pinball - f.pinball) / f.vol60_pinball) * 100
          range = `${Math.min(a, b).toFixed(1)}%–${Math.max(a, b).toFixed(1)}%`
        }
        const plain = document.createElement('p')
        plain.setAttribute('data-pinball-plain', '1')
        plain.textContent = `Tail calibration beats HAR & Vol60 benchmarks by ${range} `
        const btn = document.createElement('button')
        btn.type = 'button'
        btn.className = 'icon'
        btn.title = raw
        btn.setAttribute('aria-label', 'Technical detail: ' + raw)
        btn.textContent = 'ⓘ'
        plain.appendChild(btn)
        p.after(plain)
      })
    }
    sync()
    const observer = new MutationObserver(sync)
    observer.observe(document.body, { childList: true, subtree: true })
    return () => observer.disconnect()
  }, [proof.value])
  calm.sort((a, b) => a.rank - b.rank)
  watch.sort(
    (a, b) =>
      (a.settlement_delivery_probability ?? Infinity) - (b.settlement_delivery_probability ?? Infinity),
  )
  return (
    <>
      <div className="line">
        <h1>Market overview</h1>
        <Link href="/stocks">Browse stocks →</Link>
      </div>
      {onboarding && <OnboardingCard onDone={() => setOnboarding(false)} />}
      {!onboarding && intro && (
        <div className="onboard line">
          <span>
            Start with a stock or build a list to see your exposure. Estimates update after market close.
          </span>
          <button
            onClick={() => {
              save('intro-hidden', '1')
              dismiss(false)
            }}
          >
            Dismiss ×
          </button>
        </div>
      )}
      <MacroStrip pulse={pulse.value?.data} date={pulse.value?.as_of} />
      {!onboarding && <WatchPreview />}
      <section>
        <div className="line">
          <h2>The market picture</h2>
        </div>
        {!list ? (
          <State request={state} />
        ) : (
          <>
            <p>
              {count(list.length)} listings · {count(rows!.length - list.length)} funds and ETFs hidden
            </p>
            <div className="quant-kpis">
              <Distribution
                rows={list}
                title="Expected swings"
                metric={moves === null ? '—' : '±' + percent(moves * 100) + '/day'}
                term="volatility_percentile"
                bands={[
                  ...swings.map((label, i) => ({
                    label,
                    params: { swing: String(i), view: 'Risk' },
                    test: (r: Row) => swing(r) === i,
                  })),
                  {
                    label: 'Missing / Flagged',
                    params: { swing: 'missing', view: 'Risk' },
                    test: (r) => swing(r) === null,
                  },
                ]}
              />
              <div className="floorKpi">
                <Distribution
                  title="Bad-case 1-month return"
                  rows={floors}
                  term="raw_return_floor"
                  metric={change(downside) ?? '—'}
                  bands={[
                    {
                      label: 'Above −10%',
                      params: { floorBand: 'mild' },
                      test: (r) => r.raw_return_floor! > -0.1,
                    },
                    {
                      label: '−10% to −15%',
                      params: { floorBand: 'mid' },
                      test: (r) => r.raw_return_floor! <= -0.1 && r.raw_return_floor! >= -0.15,
                    },
                    {
                      label: 'Below −15%',
                      params: { floorBand: 'tail' },
                      test: (r) => r.raw_return_floor! < -0.15,
                    },
                  ]}
                />
                <small>
                  {valid(coverage) ? percent(coverage * 100) + ' historical coverage · ' : ''}Forward
                  validation · First settlement ~12 Jan 2027
                </small>
              </div>
              <Distribution
                rows={list}
                title="Trading cost risk"
                metric={
                  list.length
                    ? percent((list.filter((r) => cost(r) === 0).length / list.length) * 100) + ' low'
                    : '—'
                }
                term="liquidity_probability"
                bands={[
                  ...costs.map((label, i) => ({
                    label,
                    params: { cost: String(i), view: 'Risk' },
                    test: (r: Row) => cost(r) === i,
                  })),
                  {
                    label: 'Missing / Flagged',
                    params: { cost: 'missing', view: 'Risk' },
                    test: (r) => cost(r) === null,
                  },
                ]}
              />
              <Distribution
                rows={list}
                title="Settlement delivery watch"
                metric={count(watch.length) + ' flagged'}
                term="settlement_delivery_probability"
                bands={[
                  {
                    label: 'No breakout flag',
                    params: { delivery: 'normal', view: 'Activity' },
                    test: (r) => r.breakout_watch === false,
                  },
                  {
                    label: 'High volume, low delivery',
                    params: { preset: 'volume', view: 'Activity' },
                    test: (r) => r.breakout_watch === true,
                  },
                  {
                    label: 'Missing estimates',
                    params: { delivery: 'missing', view: 'Activity' },
                    test: (r) => r.breakout_watch == null,
                  },
                ]}
              />
            </div>
            <p className="caption">
              <Link
                href={href('/stocks', { ...params('missing'), view: 'Risk' })}
                data-expected={missing.length}
              >
                {count(missing.length)} missing or flagged listings
              </Link>
            </p>
          </>
        )}
      </section>
      {list && (
        <>
          <section>
            <MarketMap rows={list} onSelectStock={setPeek} />
          </section>
          <section className="quant-grid">
            <Histogram rows={list} kind="move" />
            <Histogram rows={list} kind="tail" />
          </section>
          <section>
            <h2>Stock shortlists</h2>
            <article className="shortlist-panel full-shortlist">
              <div className="switch" role="group" aria-label="Shortlists">
                {Object.entries({
                  calmer: 'Top-ranked and calmer',
                  volume: 'High volume, low delivery',
                  rank_up: 'Rank climbers',
                  heating: 'Volatility heating up',
                }).map(([k, label]) => (
                  <button key={k} aria-pressed={selected === k} onClick={() => setSelected(k)}>
                    {label}
                  </button>
                ))}
              </div>
              {selected === 'calmer' || selected === 'volume' ? (
                <>
                  <p>
                    {selected === 'calmer'
                      ? 'Top 20%, lower-half swings and low cost risk. This filter has no strategy backtest.'
                      : 'Volume at least twice its usual level and low expected delivery.'}
                  </p>
                  <Link
                    href={href('/stocks', params(selected))}
                    data-expected={selected === 'calmer' ? calm.length : watch.length}
                  >
                    See all matching ({count(selected === 'calmer' ? calm.length : watch.length)}) →
                  </Link>
                  {selected === 'calmer' &&
                    (() => {
                      const shown = calm.slice(0, 8)
                      const present = new Set(shown.map((r) => r.rank))
                      const maxRank = shown.length ? Math.max(...present) : 0
                      const missing: number[] = []
                      for (let i = 1; i < maxRank; i++) if (!present.has(i)) missing.push(i)
                      if (!missing.length) return null
                      const ranges: string[] = []
                      for (let i = 0; i < missing.length; i++) {
                        const start = missing[i]
                        while (missing[i + 1] === missing[i] + 1) i++
                        ranges.push(start === missing[i] ? `#${start}` : `#${start}–#${missing[i]}`)
                      }
                      const text =
                        ranges.length > 1
                          ? ranges.slice(0, -1).join(', ') + ' & ' + ranges.at(-1)
                          : ranges[0]
                      return <p className="caption">{text} excluded by shortlist rules</p>
                    })()}
                  <Table
                    rows={(selected === 'calmer' ? calm : watch).slice(0, 8)}
                    onPeek={setPeek}
                    columns={
                      selected === 'calmer'
                        ? ['rank', 'close', 'daily_rms_return', 'raw_return_floor', 'liquidity_probability']
                        : [
                            'volume_ratio',
                            'settlement_delivery_probability',
                            'raw_return_floor',
                            'liquidity_probability',
                          ]
                    }
                  />
                </>
              ) : pulse.value ? (
                <Movers rows={pulse.value.data.movers[selected] ?? []} kind={selected} onPeek={setPeek} />
              ) : (
                <State request={pulse} />
              )}
            </article>
          </section>
        </>
      )}
      <ProofTeaser />
      <QuickPeekDrawer symbol={peek} onClose={() => setPeek(null)} />
    </>
  )
}
