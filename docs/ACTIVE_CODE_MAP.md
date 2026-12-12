# Active code map

| Surface | Authoritative reader | Historical or secondary path |
| --- | --- | --- |
| Live quote and history | `api/data_hub.py` loads the pilot Parquet and validates the file version. | CSV alternates and dataset build notebooks are separate vintages. |
| Sentiment and headlines | `api/data_hub.py` loads cached local news Parquet/JSON. | No live text model runs in the API. |
| API forecast | `api/main.py` → `api/service.py` → named inference in `src/inference/predictor.py`, gated by `src/inference/releases.py`. | Root layout is verified v1. Legacy model downloader and `models/legacy` preserve old binaries. |
| Watchlist, digest and archived prediction context | `api/data_hub.py` consumes release policy and observed inputs. | Retired heuristic BUY/HOLD/AVOID calls have no live replacement. |
| Historical intervals | `api/data_hub.py` calls `src/risk/intervals.py` and `src/risk/volatility.py` for 21-session No-Change risk. | Arbitrary-horizon scaled range and latest-only historical path are retired. |
| Research evaluation | `src/evaluation/ranking_experiment.py` consumes the frozen panel and provenance-checked joins; `src/evaluation/walk_forward.py` defines portfolio evaluation. | `pipeline/` entries diagnose existing files; they are not source builders. |
| Archived replay | `src/evaluation/legacy_replay.py` reads archived forecasts and adjusted prices; `scripts/archive_benchmark_report.py` regenerates close-price benchmark tables. | `docs/archive` and saved metrics preserve earlier publications. |
| Code excerpts and visualizations | `report_material/code_excerpts` and `report_material/visualization_scripts` support historical reports only. | The current API and experiment never load these as implementations. |
| Duplicate external formats | See `data/DATA_CONTRACTS.md`. | Annual and quarterly archives, alternate ownership tables and unused sector feeds remain on disk. |

The historical files are retained for reproducibility. Start at the route, experiment or diagnostic entry point above when changing behavior.
