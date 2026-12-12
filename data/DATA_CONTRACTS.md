# StockReason data contracts

| Dataset or family | Source and observation date | Publication-time evidence | Allowed role |
| --- | --- | --- | --- |
| Canonical price and feature panel | Frozen `processed/canonical_panel.parquet`, date, symbol and explicit label realization date | Exchange observation date. Historical source lineage varies by field. | Research only with feature-level checks. Nominal returns are distinct from realized execution proceeds. |
| Daily exchange prices and adjusted opens | Vendor daily NSE/BSE files under `indian-markets`, session date | After the recorded session. Split adjustments are not evidence of trade fills. | Point-in-time price inputs and explicitly labeled adjusted-open research replay. |
| Index tapes and VIX | Local NIFTY and VIX exchange series, session date | Daily close date. Local tape coverage varies. | Market context and observed-session lookup. Missing dates and beyond-tape targets are unavailable. |
| Corporate actions, symbols and listings | Vendor `actions`, `symbol_history` and universe snapshots | Publication provenance is incomplete in the current joins. | Quarantine and reconciliation input. Do not turn unknown exits into economic returns. |
| First-release ownership and delivery | `_flat.csv` and exchange delivery tape, `period`/submission and session date | Use verified filing dates after the ownership period and earliest valid version; delivery is session-dated. | Historical research features with the documented lag. Quarterly ownership is not a daily flows series. |
| Financial reports | Annual Phddata and quarterly sample, fiscal year and report date | Verified original annual filing vintages are unavailable. Quarterly sample provenance is not sufficient for historical model inclusion. | Excluded from current model. An explicitly provided annual source must carry original publication dates and pass vintage checks. |
| Announcements | Local NSE announcement archive, broadcast and dissemination times | The columns exist. Symbol mapping, publication lineage and rights still need validation. | Excluded from active models. |
| Daily FII/DII, OI and PCR | No verified standalone dataset | None | Unavailable for modeling. |
| Pilot OHLC, news and sentiment | Cached local artifacts under `raw/` and `processed/`, date or timestamp | Historical observations as stored. Ingestion and scoring vintage can differ. | Dated serving context only. |
| Predictions, ranking metrics and snapshot | Archived tape and immutable bundle | Forecast origin and evaluation cohort must be tracked independently from quote date. | Offline evidence and approved nominal operations only. No recommendation or probability implied by file presence. |
| Vendor reports, caches, CSV alternates and logs | Dataset packaging and operational metadata | Varies or unverified | No automatic model consumption. |

A future data join must identify both observation and publication time and reject rows with unknown publication vintage. Adding a feed requires evidence that later revisions cannot change an older feature row.
