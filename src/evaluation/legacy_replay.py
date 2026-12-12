"""Score the archived prediction tape on its available 2024–2026 observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from src.evaluation.exit_provenance import audit_exits, excluding_extreme

from src.evaluation.walk_forward import (
    HORIZON, json_safe, portfolio_metrics, score_predictions, simulate_portfolios,
)


def replay(repo, models=None):
    dates = pd.DatetimeIndex(pd.read_parquet(
        repo/'data/processed/canonical_panel.parquet', columns=['date']
    ).date.unique()).sort_values()
    benchmark = pd.read_parquet(repo/'results/predictions/predictions.parquet')
    benchmark = benchmark.sort_values(['date','symbol'], kind='stable').reset_index(drop=True)
    price_frames = []
    for year in (2024, 2025, 2026):
        ohlc = pd.read_parquet(
            repo/f'data/indian-markets/prices_adjusted/nse_{year}.parquet',
            columns=['date','symbol','series','open','adj_factor_cumulative'],
        )
        ohlc['date'] = ohlc.date.astype(benchmark.date.dtype)
        price_frames.append(ohlc)
    raw = pd.concat(price_frames,ignore_index=True)
    keys = pd.read_parquet(repo/'data/processed/canonical_panel.parquet',columns=['date','symbol','series'],
                           filters=[('date','>=',pd.Timestamp(2024,1,1))])
    raw = raw.merge(keys,on=['date','symbol','series'])
    raw = raw.loc[~raw.duplicated(['date','symbol'],keep=False)]
    opens = raw.assign(open=raw.open*raw.adj_factor_cumulative).set_index(['date','symbol']).open
    date_index = dates.get_indexer(benchmark.date)
    def at(offset):
        date = date_index + offset
        valid = (date >= 0) & (date < len(dates))
        observation = np.full(len(date),np.datetime64('NaT','ns'),dtype='datetime64[ns]')
        observation[valid] = dates[date[valid]].to_numpy()
        return opens.reindex(pd.MultiIndex.from_arrays([observation,benchmark.symbol])).to_numpy()
    entry, exit_ = at(1), at(HORIZON+1)
    benchmark['execution_return'] = np.divide(exit_,entry,out=np.full(len(entry),np.nan),where=entry>0)-1
    rebalances = set(dates[dates.searchsorted(pd.Timestamp(2020,1,1)):-(HORIZON+1):HORIZON])
    result = {}
    for col in benchmark.columns:
        if not col.startswith('pred_ret_'):
            continue
        tag=col.removeprefix('pred_ret_')
        if models is not None and tag not in models:
            continue
        scores=benchmark[col].to_numpy()
        result[tag] = {}
        for period in ('2024–2026',2024,2025,2026):
            mask=np.ones(len(benchmark),dtype=bool) if isinstance(period,str) else benchmark.date.dt.year.eq(period).to_numpy()
            frame=benchmark.loc[mask]
            metrics, _, orders=score_predictions(frame,scores[mask],scores[mask],scores[mask],rebalances)
            schedule = [d for d in rebalances if frame.date.min() <= d <= frame.date.max()]
            portfolio = simulate_portfolios(orders, scheduled=schedule)
            _, _, restricted = score_predictions(excluding_extreme(frame), scores[mask], scores[mask], scores[mask], rebalances)
            stress = simulate_portfolios(restricted, scheduled=schedule)
            metrics['long'] = portfolio_metrics(portfolio, 'long')
            metrics['long_short'] = portfolio_metrics(portfolio, 'spread')
            metrics['exit_provenance'] = audit_exits(frame)
            metrics['ex_post_extreme_cash_sensitivity'] = portfolio_metrics(stress, 'spread')
            result[tag][str(period)]=metrics
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--model', action='append')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing result")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(json_safe(replay(args.repo,args.model)), indent=2, allow_nan=False))
