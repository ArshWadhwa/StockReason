# StockReason private risk integration

13 Dec 2026

The offline prototype uses the verified **11 Dec 2026** snapshot. It combines 1,273 tickers from the frozen delivery and liquidity models, with volatility ranks and raw downside floors for 1,236 eligible tickers. It shows the settlement delivery probability, the volatility rank, and the continuous high-impact liquidity probability. The downside column carries a **Forward validation** label. The supporting portfolio chart reports descriptive volatility forecast error at the individual-stock and portfolio scales.

- [Open the private risk prototype](StockReason-Risk-Prototype.html)
- [Filing holdout metrics](filing_materiality.json)
- [Filing benchmark protocol](FILING_MATERIALITY_PREREGISTRATION.md)
- [Initial downside outcome status](maturity/20261212T141208Z-7c99a61c.json)

## Frozen downside model

The raw 10th-percentile model was serialized and reproduced all **1,236** saved raw floors exactly. Its first standalone receipt uses the **11 Dec 2026** market snapshot and records its actual capture on **13 Dec 2026 at 19:24 IST**, before the outcomes start becoming measurable. The receipt is pending a full **21 trading sessions** of outcome data. The historical 89.62% coverage describes the already inspected historical sample. The first completed batch will be an initial observation.

The collector reads the last accepted StockReason snapshot, records the model and input checksums, and writes one local receipt per published session. After an outcome window closes, it reads the verified return tape, counts missing outcomes and reports coverage on observed rows. Its local polling mode checks once a minute while the process is running. It makes no provider calls or production updates.

## Filing materiality holdout

The headline-text model **failed the frozen gates**. The protocol was committed as `c9d7b6c` before any holdout metrics were read. The test covers **46,731** deduplicated filing windows across **218** outcome start dates from the 2026 holdout. **13.42%** saw average share volume at least double their pre-filing reference in the three-session outcome window. This is an abnormal-volume proxy for market attention.

| Classifier | ROC-AUC | Average precision | F1 on positive events | Brier loss |
| --- | ---: | ---: | ---: | ---: |
| Market data only | 0.6103 | 0.1745 | 0.2743 | 0.11644 |
| Filing category and market data | **0.6541** | 0.2202 | **0.2978** | **0.11342** |
| Headline text, category and market data | 0.6527 | **0.2247** | 0.2896 | 0.11446 |
| Calibrated persistence | 0.5123 | 0.1376 | 0.2367 | 0.11634 |
| Training prevalence | 0.5000 | 0.1342 | 0.2367 | 0.11631 |

The headline model gained **0.0045** in average precision relative to the category model, below the **0.01** gate. It produced higher probability error and lower positive-event F1. Its paired Brier skill interval against the category model was **−1.47% to −0.47%**. Keep the filing model in research. The export's timezone-naive fields were handled conservatively, and the evaluation excluded later annotations and unverified attachment flags. Original historical broadcast text vintages remain a limitation.

## Reproduction

Run these commands from the StockReason root using private data folders. The raw model and per-stock HTML are kept in the local output folder.

```sh
.venv/bin/python scripts/quant_integration/filing_materiality.py --output /path/to/private/filing_materiality.json
.venv/bin/python scripts/quant_integration/raw_downside_ledger.py --output /path/to/private/integration --watch
.venv/bin/python scripts/quant_integration/build_private_view.py --research /path/to/private/quant-followup --inputs /path/to/private/integration --output /path/to/private/StockReason-Risk-Prototype.html
```
