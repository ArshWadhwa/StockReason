# StockReason risk dashboard and daily ledger

13 December 2026 · Feature branch `feat/promote-verified-risk-modules` from checkpoint `01cfe43`

The dashboard now displays the original delivery, liquidity, and volatility estimates, the raw 10th-percentile floor with a **Forward validation** badge, and a descriptive portfolio chart. Production liquidity is continuous. The methodology drawer records the decision and source for each deferred or rejected module. The risk and evidence APIs expose production estimates and aggregate historical evidence. Challenger scores stay in the private ledger.

## Files and behavior

| Area | Added or changed |
| --- | --- |
| Risk view | `frontend/src/dashboard/RiskModules.tsx`, `risk_modules.css`, and `Risk.tsx` add the dated, searchable, sortable risk table, definition and eligibility notes, and the portfolio chart. |
| Evidence and methodology | `Evidence.tsx` displays dated historical benchmarks. `Limits.tsx` displays the transparency drawer. `client.ts` rechecks the risk ledger each minute and on focus. |
| Dashboard API | `api/risk_modules.py` and `api/main.py` add `/api/v2/risk-modules` and `/api/v2/risk-evidence`. Missing, mismatched, or unverified score receipts return unavailable. |
| Daily ledger | `scripts/quant_integration/daily_risk_ledger.py` handles record dates, causality, idempotence, outcome settlement, coverage, and comparators. `risk_ledger_inputs.py` binds frozen private artifacts and accepted local inputs. |
| Local operations | `run_daily_risk_ledger.sh` sets offline mode and rotates its private log. `refresh_scores.py` invokes it after successful publication when opted in through `STOCKREASON_RISK_INPUTS`. `ops/launchd/com.stockreason.daily-risk-ledger.plist.template` provides another opt-in trigger. |
| Provenance and tests | `risk_promotion_lock.json` pins private model and archive digests. `risk_probability_evidence.json` records original benchmark-review metrics and that file’s SHA-256. `tests/test_daily_risk_ledger.py` covers contract, integrity, causality, missing observations, and idempotence. |

## Dry run using the accepted 11 December 2026 snapshot

Exactly **one** immutable date receipt held the following records. A second run returned `created=false` and retained the receipt SHA-256.

| Module | Predictions |
| --- | ---: |
| Settlement delivery share | 1,273 |
| Original liquidity probability | 1,273 |
| Original pairwise volatility | 1,236 |
| Raw downside floor | 1,236 |
| Liquidity challenger | 1,273 |
| Huber plus range volatility challenger | 1,236 |
| Yang–Zhang volatility challenger | 1,236 |
| Next-session gap challenger | 1,283 |
| 21-session gap-regime challenger | 1,225 |
| 60- and 126-session beta challengers | 0 each, explicitly marked unavailable |

The full dashboard returned **1,273 / 1,236 / 37** for delivery and liquidity coverage, joint volatility and floor coverage, and missing lookback respectively. Liquid 400 returned **400 / 398 / 2**. All 1,273 displayed symbols had a main dashboard stock page.

| SHA-256 | Value |
| --- | --- |
| Accepted manifest | `8bc68d1b513b0a97b6408bdbe499688d04932854c9acb299147e1646e196bc0e` |
| Private `receipts/2026-12-11.json` | `0ce5d1c25363d01762c36583fc25a67cd702aa873c92fe6e6f0e896398042220` |
| Private `forward_status.json` | `8a4017743fa4e5f4c78e1bef7337491a5cfe3a27c48150fd83f74e37d0327dc8` |

The status JSON reports `available_through=2026-12-11`, `receipt_count=1`, `minimum_windows_for_review=6`, no matured windows, and the first raw floor receipt at `2026-12-13T19:24:36.923154+05:30` with 0 of 21 sessions observed. The original score timestamps were preserved. The runner writes an exact target timestamp when the verified tape includes that target session. Until then the timestamp is null. For the one-session gap receipt, settlement must establish that capture preceded the next verified session’s open. Longer-horizon captures for this date preceded even the earliest possible outcome date. Settlement uses exact session alignment, counts unavailable stock outcomes separately, and compares each baseline with the challenger on their shared stock rows. The archived Yang–Zhang comparison has a valid trailing baseline for 1,188 of its 1,236 predictions.

## Limits on scoring future dates

- The checkpoint includes reusable private weights for the original and challenger liquidity estimators and the raw downside floor. These can score new accepted snapshots with eligible rows.
- Delivery, original volatility, range volatility, Yang–Zhang, and gap research saved predictions without exporting model weights. Their original 11 December receipts are supported. Future dates explicitly mark those estimators unavailable until suitable frozen artifacts are provided. Benchmark scripts that fit models were excluded from the daily path.
- Both archived beta receipts had zero rows. The accepted history lacks a benchmark return on 23 November 2026, inside both required complete trailing windows. The archived research also did not export reusable beta weights.
- The gate remains six non-overlapping settled windows per module. The ledger has no prospective result for the new date yet. Local research forecasts and private models are outside Git. There was no public deployment.

## Inspect the local dashboard

Run from the StockReason repository root. The inputs and ledger paths below point to the verified local dry run.

```sh
export STOCKREASON_RISK_INPUTS="/Users/aryan/Documents/Codex/2026-12-12/in-x20/outputs/risk-promotion-inputs"
export STOCKREASON_RISK_LEDGER="/Users/aryan/Documents/Codex/2026-12-12/in-x20/outputs/risk-promotion-dry-run"
scripts/quant_integration/run_daily_risk_ledger.sh
.venv/bin/python -B -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start the frontend from a second terminal in the same repository.

```sh
npm --prefix frontend run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173/risk`, `/evidence`, and `/methodology`. Vite proxies the API to port 8000. If a server is already using that port, restart it with the ledger environment above before inspecting the new pages. The Uvicorn entry point leaves the existing provider schedule disabled. Inspect the local status with `python3 -m json.tool "$STOCKREASON_RISK_LEDGER/forward_status.json"`. The optional post-publication hook uses the same environment variables when the normal refresh was independently requested.

## Optional macOS schedule

The template runs daily at 23:30 in the Mac’s local timezone, after the repository’s existing 22:30 and 23:15 IST refresh checks. Set the Mac clock to India time or adjust the template by the local offset. The job reads accepted files only and can safely run again after the same snapshot. With the exports above set, the three lines below render the plist, install the job, and uninstall it respectively. Use the third line when removing the job.

```sh
mkdir -p "$HOME/Library/LaunchAgents" && .venv/bin/python -c 'from pathlib import Path; import os, plistlib; p=plistlib.loads(Path("ops/launchd/com.stockreason.daily-risk-ledger.plist.template").read_bytes()); p["ProgramArguments"][1]=p["ProgramArguments"][1].replace("__REPO__",str(Path.cwd())); p["EnvironmentVariables"]={k:os.environ[k] for k in p["EnvironmentVariables"]}; (Path.home()/"Library/LaunchAgents/com.stockreason.daily-risk-ledger.plist").write_bytes(plistlib.dumps(p))'
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.stockreason.daily-risk-ledger.plist"
launchctl bootout "gui/$(id -u)/com.stockreason.daily-risk-ledger" && rm "$HOME/Library/LaunchAgents/com.stockreason.daily-risk-ledger.plist"
```

## Verification

- Offline regression suite with the actual 11 December ledger fixture. **137 passed**, including seven new tests. TypeScript no-emit and the production frontend build passed.
- Real local API smoke requests for full, liquid, evidence, and the existing Risk route returned HTTP 200. The smoke exercised API responses and the frontend was build-checked.
- SHA-256 matched the checkpoint for 39 tracked model or historical benchmark files. Eight private frozen model and manifest files matched their original bytes and lock. The existing protected-file verification reported **680 checked, zero changed**.
- The launchd template passed `plutil -lint`. The wrapper passed `sh -n`. The job was left uninstalled.
