import { Columns } from './QuantCharts'
import { copy } from './copy'
import { useState } from 'react'
import { useData } from './client'
import { useDashboard } from './context'
import { DevPanel } from './mode'
import { useDevMode } from './preferences'
import { State, UniverseSwitch } from './shared'
import type { Limits as Data } from './types'
import Evidence from './Evidence'
import Limits from './Limits'
import Archive from './Risk'
import { ForwardPanel } from './RiskFirst'
import { count, dateText, indiaTime } from './format'
import { CopyHash } from './hash'
import './risk_first.css'
function trial(text: string) {
  const numbers = text
    .replaceAll('−', '-')
    .match(/[+-]?\d+\.\d+/g)
    ?.map(Number)
  const [value, low, high] = numbers ?? []
  return {
    value: value ?? null,
    interval:
      low !== undefined && high !== undefined && low <= value && value <= high
        ? ([value - low, high - value] as [number, number])
        : null,
  }
}
const tabs = [
  copy.dataHealth,
  copy.snapshotAndLineage,
  copy.forwardLedger,
  copy.modelEvidence,
  copy.features,
  copy.experiments,
  copy.audit,
  copy.archive,
]
export default function Developer() {
  const mode = useDevMode()
  return mode.active ? (
    <Tools />
  ) : (
    <>
      <h1>{copy.thisPageIsForDevelopers}</h1>
      <button className="primary" onClick={mode.toggle}>
        {copy.turnOnDeveloperMode}
      </button>
    </>
  )
}
function Tools() {
  const [i, set] = useState(0)
  const { meta } = useDashboard()
  const limits = useData<Data>('/limits'),
    d = limits.value?.data
  const forward = useData('/risk-forward'),
    proof = useData('/risk-evidence'),
    ev = useData('/evidence')
  const raw = [
    meta?.refresh,
    meta,
    forward.value,
    { proof: proof.value, ranking: ev.value },
    d?.registry,
    d?.verdicts,
    d,
    meta?.sources,
  ]
  return (
    <>
      <div className="line">
        <h1>{copy.developer}</h1>
        {i === 3 && <UniverseSwitch />}
      </div>
      <div className="chips">
        {tabs.map((t, j) => (
          <button key={t} aria-pressed={j === i} onClick={() => set(j)}>
            {t}
          </button>
        ))}
      </div>
      <DevPanel title={tabs[i]} key={i} data={raw[i]}>
        {i === 0 && meta && (
          <>
            <div className="quant-kpis">
              <article>
                <h3>Refresh status</h3>
                <strong className="metric">{meta.refresh?.status ?? '—'}</strong>
              </article>
              <article>
                <h3>Sessions behind</h3>
                <strong className="metric">{count(meta.refresh?.sessions_behind)}</strong>
              </article>
              <article>
                <h3>Last successful refresh</h3>
                <p>{indiaTime(meta.refresh?.last_successful_refresh)}</p>
              </article>
              <article>
                <h3>Ranked listings</h3>
                <strong className="metric">{count(meta.counts.full)}</strong>
              </article>
            </div>
            {(['Active production feeds', 'Archived 16-stock pilot'] as const).map((title, i) => (
              <section key={title}>
                <h3>{title}</h3>
                <div className="structuredTable">
                  <table>
                    <thead>
                      <tr>
                        <th>Source</th>
                        <th>As of</th>
                        <th>Age</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {meta.sources
                        .filter((v) => v.label.startsWith('Pilot') === (i === 1))
                        .map((v) => (
                          <tr key={v.label}>
                            <th scope="row">{v.label}</th>
                            <td>{dateText(v.as_of) ?? '—'}</td>
                            <td>{count(v.age)} days</td>
                            <td>
                              <span className={'statusPill ' + (i ? 'archived' : v.status)}>
                                {i ? 'Archived' : v.status}
                              </span>
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </section>
            ))}
            <h3>Refresh attempt log</h3>
            <div className="structuredTable">
              <table>
                <thead>
                  <tr>
                    <th>Time (IST)</th>
                    <th>Status</th>
                    <th>Sessions added</th>
                    <th>Rejections</th>
                  </tr>
                </thead>
                <tbody>
                  {meta.refresh?.attempts.map((v, j) => (
                    <tr key={j}>
                      <th scope="row">{indiaTime(v.time)}</th>
                      <td>
                        <span className={'statusPill ' + v.status}>{v.status.replaceAll('_', ' ')}</span>
                      </td>
                      <td>{count(v.sessions_added)}</td>
                      <td>{count(v.rejected.length)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
        {i === 1 && meta && (
          <>
            <dl className="lineageGrid">
              {(
                [
                  ['Selected model', meta.lineage.model],
                  ['Fold', meta.lineage.year],
                  ['Last fit', dateText(meta.lineage.last_fit_observation)],
                  ['Embargo starts', dateText(meta.lineage.embargo_starts)],
                  ['Training cutoff', dateText(meta.lineage.calendar_training_end)],
                  ['Horizon', meta.lineage.horizon + ' sessions'],
                  ['Model built', indiaTime(meta.lineage.model_built_at)],
                ] as const
              ).map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v ?? '—'}</dd>
                </div>
              ))}
              <div>
                <dt>Manifest SHA-256</dt>
                <dd>
                  <CopyHash value={meta.manifest_hash} />
                </dd>
              </div>
            </dl>
            <div className="structuredTable">
              <table>
                <thead>
                  <tr>
                    <th>Artifact</th>
                    <th>Path</th>
                    <th>As of</th>
                    <th>Rows</th>
                    <th>Bytes</th>
                    <th>SHA-256</th>
                  </tr>
                </thead>
                <tbody>
                  {meta.artifacts?.map((v) => (
                    <tr key={v.label}>
                      <th scope="row">{v.label}</th>
                      <td>
                        <a href={'/api/v2/source?path=' + encodeURIComponent(v.path)}>{v.path}</a>
                      </td>
                      <td>{dateText(v.as_of) ?? '—'}</td>
                      <td>{count(v.rows)}</td>
                      <td>{count(v.bytes)}</td>
                      <td>
                        <CopyHash value={v.sha256} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
        {i === 2 && <ForwardPanel expanded />}
        {i === 3 && <Evidence />}
        {i === 4 && d && (
          <Columns
            label="Feature family coverage"
            format={count}
            data={d.registry.families.map((f) => ({
              label: f.name.split(/[: ·]/)[0],
              registered: f.registered,
              physical: f.physical,
              populated: f.populated,
            }))}
            series={[
              { key: 'registered', name: 'Registered' },
              { key: 'physical', name: 'Physical' },
              { key: 'populated', name: 'Populated' },
            ]}
          />
        )}
        {i === 5 && d && (
          <Columns
            label="Dataset trial change in rank IC"
            format={(n) => n.toFixed(4)}
            data={d.verdicts.map((r) => {
              const all = trial(r.full),
                liquid = trial(r.liquid)
              return {
                label: r.dataset.split('.')[0],
                all: all.value,
                liquid: liquid.value,
                allInterval: all.interval,
                liquidInterval: liquid.interval,
              }
            })}
            series={[
              { key: 'all', name: 'All stocks', error: 'allInterval' },
              { key: 'liquid', name: 'Top 400', error: 'liquidInterval' },
            ]}
          />
        )}
        {i >= 4 && i <= 6 && (!d ? <State request={limits} /> : <Limits tab={i} />)}
        {i === 7 && (
          <>
            <a href="/archive">{copy.openOriginalArchive}</a>
            <Archive />
          </>
        )}
      </DevPanel>
    </>
  )
}
