"""Write format-compatible T1 baskets and same-universe random controls."""
import json
from pathlib import Path

import pandas as pd

from scripts.dataset_value.experiment import CACHE, HORIZON, OUT, basket_table, benchmark_returns, write_json


def run():
    dates = pd.DatetimeIndex(pd.read_parquet(CACHE/'panel.parquet', columns=['date']).date.unique()).sort_values()
    schedule = set(dates[dates.searchsorted(pd.Timestamp(2020,1,1)):-(HORIZON+1):HORIZON])
    market = benchmark_returns(Path.cwd(), dates)
    scored = pd.read_parquet(OUT/'baseline_scores.parquet')
    for complete, suffix in ((True,''),(False,'_observed')):
        together={'model_id':'T1 Rank + New Features',
                  'schedule':'Every 21st observed exchange session from the first 2020 session',
                  'nifty_return_method':'NIFTY 50 close-to-close across the exact 21-session grid',
                  'random_baseline':{'seed':42,'method':'Sort universe by ticker then draw one uniform equal-weight decile and disjoint random short decile, seed 42 plus date ordinal'}}
        for cohort, frame in [('full',scored),('liquid',scored.loc[scored.liquid])]:
            table=basket_table(frame,f'score_{cohort}',schedule,market,complete=complete)
            write_json(OUT/f'baseline_{cohort}{suffix}_basket.json',table)
            together[cohort]={'status':'available',**table}
            together['return_type']=table['return_type']
        write_json(OUT/f'basket_win_rate{suffix}.json',together)
    for cohort in ('full','liquid'):
        path=OUT/f'announcements_{cohort}_scores.parquet'
        if path.exists():
            tape=pd.read_parquet(path)
            for name in ('matched_base','announcements','shuffled'):
                write_json(OUT/f'announcements_{cohort}_{name}_basket.json',basket_table(tape,name,schedule,market,complete=False))


if __name__ == '__main__':
    run()
