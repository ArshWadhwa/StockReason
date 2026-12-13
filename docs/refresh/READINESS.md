# StockReason reliability and display review

13 Dec 2026 · Local research deployment

## After-close operation

Use the [manual refresh command](SCHEDULING.md) after 22:30 IST. A local file lock serializes full refresh runs. Transient connection failures and selected server errors have a three-attempt limit with backoff. HTTP 403 and 429 stop the request immediately. Incomplete provider stages and dates in the future fail verification. A provider date behind the saved snapshot is a no-op with a warning. After a failure, use the last verified snapshot, inspect the latest attempt in the header or logs/refresh and rerun the same command when the source recovers.

The status uses the most recent timestamped attempt. A failed or unfinished update makes the displayed snapshot stale. A check older than 72 hours or snapshot older than three calendar days also triggers the warning. An unchanged provider date after a missed weekday cutoff is flagged conservatively. An exchange holiday can trigger that message. The weekday check does not certify a market calendar. The browser polls metadata every minute and on focus. A changed bundle hash reloads the page, which can reset transient UI state. A network failure during polling displays a warning.

The 13 Dec manual provider check and full refresh returned the 11 Dec 2026 session. The full run added zero sessions and the active pointer was byte-identical before and after. A future trading day must exercise actual new publication. No unattended job was installed.

## Annual model verification

The [2027 model manifest](../../models/experimental/t1_2027fold/manifest.json) records both local LightGBM models. The annual build uses the existing 58 inputs, stride of ten sessions, 21-session embargo, realized-date purge and inner validation. The frozen research panel ends on 23 Nov. The last sampled training date was 22 Oct and the latest sampled outcome was 20 Nov. The 13 later feature dates run from 25 Nov to 11 Dec. Each serialized model reproduced an independent fit exactly on those rows.

| Cohort | Trees | Training rows | Replay rows | Maximum absolute difference |
| --- | ---: | ---: | ---: | ---: |
| Full | 80 | 439,452 | 16,725 | 0 |
| Liquid | 80 | 163,128 | 5,200 | 0 |

The date-routing test shifts held-out features across a calendar boundary solely to exercise dispatch. The first real 2027 file, year-boundary adjustments and end-to-end January publication remain unobserved. The annual check measures repeatability. It supplies no estimate of 2027 accuracy. Scores for 2028 require another verified annual fit.

## Public display decisions

This is an engineering release review. Keep the deployed system private pending the permissions below. These decisions cover browser views, public APIs, CSV exports and screenshots containing the same data.

| Material | Public display decision |
| --- | --- |
| Original workflow diagrams, glossary, evaluation formulas and interface descriptions | Suitable for a public explanation with original text and no third-party data. |
| TejHQ prices, chart points, delivery, corporate actions and vendor-derived fields | Private research only for now. The publisher identifies exchange rights and distinguishes the pipeline licence from data permissions. Review exchange terms and secure display rights for the intended audience. [TejHQ data card](https://huggingface.co/datasets/tejhq/indian-markets#source-and-license) |
| NIFTY and India VIX history, comparisons and exports | Retain the provider notice. The publisher grants limited personal, non-commercial and educational research rights. Public distribution and commercial use need separate review. [Aswin V licence](https://github.com/aswinv90/indian-market-historical-data/blob/main/LICENSE) |
| Ownership, pilot headlines, sentiment, historical stock charts and linked documents | Reliable public republication permissions have yet to be established for each source. Keep private. |
| Individual rankings and research performance | Review derived-data terms, evaluation representations, and the intended service with a qualified Indian securities professional before releasing. Applicability depends on the actual product and business model. [SEBI research analyst master circular](https://www.sebi.gov.in/legal/master-circulars/feb-2026/master-circular-for-research-analysts_99571.html) |
| Private archive, raw downloads and credentials | Exclude from public hosting. The archive sits outside the published ranking pipeline. |

The review did not authorize an internet deployment. Public hosting would also require access controls, a supervised runner, monitoring and recovery testing on the chosen host.
