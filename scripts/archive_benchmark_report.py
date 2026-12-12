"""Render benchmark tables using only the published archive, with no model execution."""

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metric_definitions import directional_accuracy
import pyarrow.parquet as pq


def report(tape: Path) -> str:
    parquet = pq.ParquetFile(tape)
    names = parquet.schema_arrow.names
    tags = [name.removeprefix('pred_ret_') for name in names if name.startswith('pred_ret_')]
    fields = ['date', 'india_vix_level', 'target_price_21d', 'target_return_nominal_21d']
    table = parquet.read(columns=fields + [f'pred_{kind}_{tag}' for tag in tags for kind in ('ret','price')]).to_pandas()
    rows = [f'The archived prediction tape has **{len(table):,} rows and {len(names)} columns**.',
            'These are archived close-to-close results for a different artifact than the serving regressors.',
            '', '| Archived model ID | Cohort | Rows | MAPE | INR MAE | Signed accuracy |',
            '| --- | --- | ---: | ---: | ---: | ---: |']
    for cohort, frame in [('All archived rows', table), ('India VIX ≥ 20', table.loc[table.india_vix_level.ge(20)])]:
        truth = frame.target_return_nominal_21d
        for tag in tags:
            error = (frame[f'pred_price_{tag}'] - frame.target_price_21d).abs()
            accuracy = directional_accuracy(truth, frame[f'pred_ret_{tag}'], event="nominal_sign")
            rows.append(f'| `{tag}` | {cohort} | {len(frame):,} | {100*(error/frame.target_price_21d).mean():.4f}% | ₹{error.mean():.2f} | {100*accuracy:.2f}% |')
    high = table.loc[table.india_vix_level.ge(20)]
    rows += ['', f'India VIX ≥ 20 contains {len(high):,} rows across {high.date.nunique()} dates, with '
                 f'{100*high.target_return_nominal_21d.gt(0).mean():.2f}% positive returns. '
                 'The high-VIX result for hierarchical shrinkage and that for LightGBM refer to separate saved forecasts.',
             'A trading target date is available only where the local observed calendar covers the horizon. '
             'Displayed watchlist context is research-only. Attribution is unavailable unless separately supplied and verified.']
    return '\n'.join(rows) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape', type=Path, default=Path('results/predictions/predictions.parquet'))
    args = parser.parse_args()
    print(report(args.tape), end='')


if __name__ == '__main__':
    main()
