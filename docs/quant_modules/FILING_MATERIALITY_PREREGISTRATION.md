# Filing materiality benchmark protocol

Frozen 13 Dec 2026, before inspecting any filing-model test metrics.

## Outcome and timing

The label is an abnormal-volume event. It is true when mean share volume in the first three eligible consecutive full exchange sessions is at least twice the mean daily share volume over the last 20 consecutive completed sessions before the filing. Both averages require complete observed volumes. Only a positive, finite baseline counts. This is a measurable proxy for market attention after a filing. It does not establish legal materiality, causation or investor identity.

Use the later of the local-date interpretations of the saved timezone-naive broadcast and dissemination stamps. Interpret the stamps as IST and as UTC, and use the next exchange session strictly after the latest resulting local calendar date as the first outcome. Infer features from sessions strictly before the earliest possible local filing date. Keep only records where both timestamps are present and dissemination is at or after broadcast. Require the saved ISIN to match the EQ quote on the feature observation date, all three outcome dates and the beginning of the 20-session reference window. Drop outcome windows with listed ex-date actions. The first filing for each symbol and outcome start is the observation, ordered by dissemination time and exchange sequence ID. Same-time records never contribute to prior-filing counts. Exclude the exchange-generated Spurt in Volume category. Report all sample attrition.

## Inputs and splits

Inputs are exchange category and the raw summary text in the saved archive, clipped to 1,000 characters, plus the count of filings in the prior seven calendar days and trailing stock volatility and turnover. Use no attachment bodies or attachment availability flags, AI summaries, flags, flag times or later vendor annotations. Attachment availability lacks verified release vintages. The raw summary and category are archive copies attributed to the broadcast. Historical vendor revisions cannot be ruled out. Do not claim independently certified publication vintages.

Train on eligible filings from 1 Feb 2024 to 30 Jun 2025, calibrate from 1 Jul to 30 Nov 2025 and test once on eligible filings from 1 Jan to 23 Nov 2026. Assign a split using the possible filing date range. Use a five-exchange-session embargo before each stage boundary and require the full outcome to precede it. December 2025 is unused. Exclude rows whose final observed outcome date exceeds the frozen 23 Nov 2026 canonical endpoint.

## Estimation and gates

Compare a fixed logistic classifier on TF-IDF word unigrams and bigrams, category one-hot encodings and standardised numeric inputs against market-only logistic, category plus numeric logistic, and calibrated persistence. Persistence estimates the training event rate conditional on whether the last three observed sessions had twice the previous twenty sessions' average volume. All transformers and baselines fit only on train. Use no hyperparameter search. Fix word minimum frequency at five, maximum vocabulary at 35,000, sublinear term frequency, and logistic C at 1. Choose the F1 threshold separately for each estimator on 2025 calibration using 0.01 to 0.99 in increments of 0.01. Report the training prevalence as a reference.

On the 2026 holdout report prevalence, ROC-AUC, average precision, top 5% precision and recall, macro-F1, positive event F1, Brier loss and skill versus calibrated persistence, including sample sizes. Pass only if text plus metadata improves average precision by at least 0.01 versus every baseline, its Brier loss beats every baseline with a positive lower 95% paired skill interval against the strongest baseline, and its positive event F1 beats every baseline at frozen cutoffs. Resample 2,000 blocks of five successive scored exchange dates for the paired error interval. All gates are required. A pass merits a private forward validation prototype.

## Integration

Use the sealed delivery, pairwise volatility and liquidity receipts in a private research view. Raw downside remains a prospective measurement and carries a Forward validation label. A single matured 21-session observation window is a first milestone. There is no automatic promotion. Leave binary gap and liquidity alerts disabled in the prototype and exclude unverified public data.
