# StockReason risk-first dashboard

13 December 2026 · Branch `feat/promote-verified-risk-modules` · Redesign base `bef4ffd`

## What disconnected the dashboard

Two problems reproduced locally. The running API on port 8000 was an older `main.py` process that returned HTTP 404 for `/api/v2/risk-evidence`. Starting the current API with its default settings gave HTTP 200 for risk evidence and HTTP 503 for stock risk estimates. The verified receipt and forward status were in the private dry-run directory, while the dashboard default expected `data/refresh/risk_ledger`, which did not exist. With the original dry-run location configured, both endpoints returned 200.

I installed the existing receipt and status at the default path after verifying their SHA-256 digests and accepted manifest identity. The installer is idempotent and checks already-present files before using them. The original accepted dashboard manifest `8bc68d1b51…` is unchanged. I replaced the older port-8000 service with the current API bound to loopback in offline mode. The normal Vite proxy on port 5173 returned 200 for the new screener route. Provider refresh scheduling is off in this API process.

## Visible changes

| Route | Changes |
| --- | --- |
| `/` | Risk benchmark cards, dated risk posture, forward progress, controlled-risk and breakout screens, and relevant source freshness. |
| `/risk` | Full screener with company search, decision presets, ETF toggle, sorting, CSV, and an expandable dated pilot archive. |
| `/baskets` | Dated walk-forward KPIs, realized returns by rank, original basket comparisons, risk columns in the full ranking, and an optional current risk-gated top-decile screen. Bookmarks on `/rankings` redirect here with their query retained. Historical returns belong to the original criteria. |
| `/evidence` | Matched volatility and return comparison, scorecard and benchmark references, downside quartile coverage, forward status, descriptive portfolio errors, and retained yearly return evidence. |
| `/methodology` | Purged risk and walk-forward ranking flows, the rejection table, retained feature and dataset research, and grouped repeat refresh events. |
| `/stocks/:symbol` | Dated four-card dossier, adjusted-price and rank history, compact turnover, and a clear flag for the affected INTERARCH volatility measures. |

New API routes are `/api/v2/risk-screener` and `/api/v2/risk-forward`. The existing risk scores, risk evidence, return evidence, and stock routes still serve their established data. The full screener had **1,273** scored instruments and **1,236** with both volatility and downside history. The corresponding Liquid 400 counts were **400** and **398**. The first raw floor receipt is **13 December 2026, 19:24 IST**, with **0/21** sessions and **0/6** non-overlapping windows. The ETF toggle matched five liquid/debt funds in the full scored risk rows using the verified quote ISIN and a debt-style ticker or name. General fund identifiers alone leave equity funds visible. The classification is a display heuristic based on saved metadata.

## INTERARCH

The accepted **25 November** feature row has a daily return of **+389.34%**. Its numerator is the nominal ₹1,551.60 close and the prior close on the later-adjusted basis was ₹317.08. The accepted adjusted close pair, ₹317.08 to ₹310.32, implies **−2.13%**. The saved action file records a share face-value split from ₹10 to ₹2 effective **30 November**. On that date the adjusted close moved from ₹305.30 to ₹305.60, roughly **+0.10%**. The spike enters at the historical-to-refreshed input boundary before the effective split date. It is consistent with mixing the pre-split nominal price and the back-adjusted prior close. The **1,383.58%** trailing 20-day volatility remains in the frozen record. The UI flags the affected historical and expected volatility displays and excludes the flagged ticker from volatility-based posture and shortlist filters. Its already-captured downside floor remains visibly in forward validation. No adjusted return, model score, or historical result was rewritten.

## Verification

- **140 tests**, including three new dashboard tests, TypeScript no-emit, lint, and the production Vite build.
- Browser checks on all six routes at **1440 px** and **390 px**, including the redirect, the ETF control, compact turnover with no percentile-bar overlap, and zero API or runtime errors in the walkthrough.
- Source/API smoke checks for risk modules, screener, forward status, risk evidence, return evidence, and stock detail. All returned HTTP 200 and finite JSON. The displayed historical floor coverage is explicitly retrospective.
- SHA-256 verification compared **680 protected files with zero changes**. SHA-256 comparison against `bef4ffd` matched **39 tracked model and benchmark files**. The original receipt and status retain digests `0ce5d1c25363d01762c36583fc25a67cd702aa873c92fe6e6f0e896398042220` and `8a4017743fa4e5f4c78e1bef7337491a5cfe3a27c48150fd83f74e37d0327dc8`.

Open `http://localhost:5173` on this Mac. To restart the API and frontend manually from the repository root, use separate terminals.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -B -m uvicorn api.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend run dev
```

For another local checkout with the same accepted snapshot, install an existing verified copy of the private ledger before opening the dashboard.

```sh
.venv/bin/python -B scripts/quant_integration/install_risk_snapshot.py /path/to/verified/risk-promotion-dry-run
```
