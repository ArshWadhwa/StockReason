import { useState } from 'react'
import { copy, labels, terms, type Field } from './copy'
import { Cutoff, State } from './shared'
import { useData } from './client'
import type { RiskProof } from './risk_first_data'

const stages = [
  [
    '15:30 IST · NSE closes',
    'The score date is a completed exchange session. Closing values are end-of-day observations.',
  ],
  [
    'After the close · Settlement delivery',
    'Delivery may arrive around 18:30 IST. Provider completion and validation determine availability.',
  ],
  [
    '22:30 IST · Verify inputs',
    'When the refresher is enabled, verify source revisions, expected sessions, prices, index coverage and feature parity. A late or failed check leaves the prior verified snapshot in place.',
  ],
  [
    'Frozen scoring and receipt',
    'The model pair for the scoring date consumes verified features. A separate risk ledger verifies and records the accepted input and score hashes.',
  ],
  [
    '21-session outcome matching',
    'The forward ledger compares records on the exact future trading session once available. Missing outcomes are counted explicitly.',
  ],
]
const categories: Record<string, Field[]> = {
  'Risk estimates': [
    'volatility_percentile',
    'daily_rms_return',
    'raw_return_floor',
    'liquidity_probability',
    'vol_20d',
    'vol_60d',
    'settlement_delivery_probability',
    'breakout_watch',
  ],
  'Model rankings': ['quintile', 'rank', 'rank_change', 'percentile'],
  'Price & activity': ['close', 'ret_21d', 'ret_63d', 'turnover_value', 'volume_ratio', 'delivery_pct'],
  'Universe & methodology': ['company', 'liquid'],
}
const historicalTerms = [
  [
    'ic',
    'Rank IC',
    'Correlation of model order with later return order across stocks. The displayed mean averages the eligible sessions.',
  ],
  [
    'buckets',
    'Rank groups',
    'Groups form from the saved ranking on each date. Returns are averaged within a group and then across dates.',
  ],
  [
    'observed',
    'Observed-member comparison',
    'Keep outcomes observed after portfolio formation and show the number of qualifying periods.',
  ],
  [
    'complete',
    'Complete-leg sensitivity',
    'Keep only comparisons where the required outcomes are available for every selected member.',
  ],
] as const

const plainTerm = (text: string) =>
  text
    .replace(/annualized with √252/gi, 'scaled to a 1-year equivalent across ~252 NSE trading days')
    .replace(
      /Converted from the saved annualized value using √252\./gi,
      'The saved 60-day value is scaled to a 1-year equivalent across ~252 NSE trading days.'
    )

export default function How() {
  const resource = useData<RiskProof>('/risk-evidence')
  const data = resource.value?.data
  const [glossaryQuery, setGlossaryQuery] = useState('')
  const query = glossaryQuery.trim().toLowerCase()
  const matches = (title: string, desc: string) =>
    !query || title.toLowerCase().includes(query) || desc.toLowerCase().includes(query)
  const filteredCategories = Object.entries(categories)
    .map(([name, keys]) => [name, keys.filter((k) => matches(labels[k], plainTerm(terms[k])))] as const)
    .filter(([, keys]) => keys.length > 0)
  const filteredHistorical = historicalTerms.filter(([, title, desc]) => matches(title, desc))
  return (
    <>
      <h1>{copy.howItWorks}</h1>
      <section id="updates">
        <h2>From market close to verified outcome</h2>
        <ol className="process">
          {stages.map(([title, note]) => (
            <li key={title}>
              <b>{title}</b>
              <p>{note}</p>
            </li>
          ))}
        </ol>
      </section>
      <section>
        <h2>Data sources and cadence</h2>
        <div className="structuredTable">
          <table>
            <thead>
              <tr>
                <th>Source</th>
                <th>How it enters scoring</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">NSE daily Bhavcopy and adjusted prices</th>
                <td>
                  Completed daily quotes and dated corporate actions; price histories use verified adjusted
                  closes.
                </td>
              </tr>
              <tr>
                <th scope="row">NSE settlement delivery</th>
                <td>Delivered quantity and share join by dated stock record after completion.</td>
              </tr>
              <tr>
                <th scope="row">NIFTY 50 and India VIX</th>
                <td>
                  Completed index closes and benchmark context. Missing observations can block acceptance.
                </td>
              </tr>
              <tr>
                <th scope="row">BSE XBRL ownership</th>
                <td>
                  Quarterly holdings join after the evidenced submission date with a one-calendar-day lag and
                  a 120-day availability limit.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p>
          Promoted estimates cover the next 21 trading sessions. The latest verified close appears in the
          header.
        </p>
      </section>
      <section>
        <h2>Nine research modules and their release status</h2>
        <div className="structuredTable">
          <table>
            <thead>
              <tr>
                <th>Module</th>
                <th>Status and scope</th>
              </tr>
            </thead>
            <tbody>
              {[
                'Expected swings',
                'Raw downside floor',
                'Trading cost risk',
                'Settlement delivery share',
              ].map((label, i) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  <td>
                    <b className={i === 1 ? 'shadow-tag' : 'tag gain'}>
                      {i === 1 ? 'Forward validation' : 'Active'}
                    </b>{' '}
                    Published when verified
                  </td>
                </tr>
              ))}
              <tr>
                <th scope="row">Portfolio diversification</th>
                <td>
                  <b className="tag">Historical study</b> Descriptive comparison
                </td>
              </tr>
              {data?.deferred
                .filter((r) => !/conformal/i.test(r.module))
                .map((r) => {
                  const rejected = /market[- ]driven|materiality/i.test(r.module)
                  return (
                    <tr key={r.module}>
                      <th scope="row">{r.module}</th>
                      <td>
                        <b className={rejected ? 'tag loss' : 'tag research'}>
                          {rejected ? 'Rejected' : 'Research'}
                        </b>{' '}
                        {rejected ? r.reason.replace(/^\s*Rejected\b[.:]?\s*/i, '') : r.reason}
                      </td>
                    </tr>
                  )
                })}
            </tbody>
          </table>
        </div>
        {!data && <State request={resource} />}
        {data?.deferred
          .filter((r) => /conformal/i.test(r.module))
          .map((r) => (
            <p className="prediction-tier" key={r.module}>
              <b className="tag loss">Rejected</b> Downside calibration variant ·{' '}
              {r.reason.replace(/^\s*Rejected\b[.:]?\s*/i, '')}
            </p>
          ))}
      </section>
      <section id="methodology-terms">
        <h2>Glossary</h2>
        <div className="glossary-search">
          <input
            type="search"
            value={glossaryQuery}
            onChange={(e) => setGlossaryQuery(e.target.value)}
            placeholder="Filter glossary terms…"
            aria-label="Filter glossary terms"
          />
        </div>
        {filteredCategories.map(([name, keys]) => (
          <section key={name} className="glossaryGroup">
            <h3>{name}</h3>
            {keys.map((k) => (
              <div key={k} id={k} className="term">
                <h4>{labels[k]}</h4>
                <p>
                  {plainTerm(terms[k])} {k === 'settlement_delivery_probability' && <Cutoff />}
                </p>
              </div>
            ))}
          </section>
        ))}
        {filteredCategories.length === 0 && filteredHistorical.length === 0 && (
          <p>No matching glossary terms.</p>
        )}
      </section>
      {filteredHistorical.length > 0 && (
        <section className="glossaryGroup">
          <h3>Historical evaluation</h3>
          {filteredHistorical.map(([id, title, desc]) => (
            <div key={id} className="term" id={id}>
              <h4>{title}</h4>
              <p>{desc}</p>
            </div>
          ))}
        </section>
      )}
      <section>
        <h2>Reading a saved estimate</h2>
        <p>
          A ranking orders stocks within the chosen list. Probabilities and historical results describe
          distinct measured outcomes. Corporate actions or insufficient history can move a stock into review
          or unavailable status.
        </p>
      </section>
    </>
  )
}
