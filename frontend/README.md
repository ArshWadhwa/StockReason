# StockReason Frontend

React 19 + TypeScript + Vite + Recharts decision-support dashboard for StockReason (`frontend/src/dashboard/`).

## Scripts

```bash
npm install
npm run dev      # Start Vite dev server at http://localhost:5173 (proxies /api to :8000)
npm run lint     # Run oxlint across frontend/src
npm run build    # Typecheck (tsc -b) and build production bundle
```

## Workspace Structure

- `src/dashboard/Dashboard.tsx` — Top navbar, collapsible workspace sidebar, search modal (`⌘K`), and floating Compare pill.
- `src/dashboard/Overview.tsx` — Home market overview, new-user onboarding, shortlist table, and validation summary.
- `src/dashboard/Watchlist.tsx` — My Stocks workspace with position sizing, portfolio attribution, and risk charts.
- `src/dashboard/Rankings.tsx` — Stocks screener (`Summary`, `Risk`, `Price & rank`, `Activity`, `Scatter Map`, `Experimental`).
- `src/dashboard/Trends.tsx` — Market pulse and mover cards.
- `src/dashboard/Compare.tsx` — Side-by-side differentiation, winner tallies, and NIFTY 50 base-100 overlay.
- `src/dashboard/Stock.tsx`, `History.tsx`, `PredictionDossier.tsx` — Stock detail dossier, price/rank charts, and challenger panel.
- `src/dashboard/QuickPeekDrawer.tsx` — Slide-over stock inspection drawer.
- `src/dashboard/Track.tsx` & `How.tsx` — Historical benchmarks, calibration evidence, and searchable glossary.
