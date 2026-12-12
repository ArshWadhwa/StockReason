"""Write the observed-outcome sensitivity and paired win denominators."""
from pathlib import Path

import pandas as pd

from experiment import CACHE, HORIZON, OUT, basket_table, benchmark_returns, write_json


def run():
    dates = pd.DatetimeIndex(pd.read_parquet(CACHE/'panel.parquet', columns=['date']).date.unique()).sort_values()
    schedule = set(dates[dates.searchsorted(pd.Timestamp(2020,1,1)):-(HORIZON+1):HORIZON])
    market = benchmark_returns(Path.cwd(), dates)
    scored = pd.read_parquet(OUT/'baseline_scores.parquet')
    for cohort, frame in [('full',scored),('liquid',scored.loc[scored.liquid])]:
        table = basket_table(frame,f'score_{cohort}',schedule,market,complete=False)
        write_json(OUT/f'baseline_{cohort}_observed_basket.json',table)


if __name__ == '__main__':
    run()
