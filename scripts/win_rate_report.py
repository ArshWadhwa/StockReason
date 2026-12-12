"""Replay nominal basket win rates from saved predictions, without reading other market data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = 'target_return_nominal_21d'
SCORE = 'pred_ret_F8_direct_log'
REALIZED = 'target_realization_date_21d'
HORIZON = 21
SEED = 42


def _summary(rows, selection):
    result = {}
    for event in ('beat_universe_median', 'beat_nifty_50', 'long_short_positive'):
        observed = [row[selection][event] for row in rows if row[selection][event] is not None]
        result[event] = {'wins': sum(observed), 'periods': len(observed),
                         'win_rate': sum(observed)/len(observed) if observed else None}
    return result


def _comparisons(long_ret, short_ret, median, index_return):
    return {
        'beat_universe_median': bool(long_ret > median),
        'beat_nifty_50': bool(long_ret > index_return) if index_return is not None else None,
        'long_short_positive': bool(long_ret > short_ret),
    }


def evaluate(tape):
    if tape.duplicated(['date','symbol']).any():
        raise ValueError('Tape must have unique date/symbol keys')
    groups = dict(tuple(tape.groupby('date', sort=True)))
    sessions = list(groups)
    market = {}
    for day, group in groups.items():
        daily = group.nifty50_ret_1d.dropna().unique()
        if len(daily) == 1 and np.isfinite(daily[0]):
            market[day] = float(daily[0])
    rng = np.random.default_rng(SEED)
    rows = []
    for offset in range(0, len(sessions), HORIZON):
        day = sessions[offset]
        group = groups[day]
        ranked = group.loc[np.isfinite(group[SCORE]) & np.isfinite(group[TARGET])].sort_values([SCORE,'symbol'])
        if len(ranked) < 10 or ranked[SCORE].nunique() < 2:
            continue
        realized = ranked[REALIZED].dropna().unique()
        benchmark = None
        window = sessions[offset+1:offset+1+HORIZON]
        if len(realized) == 1 and len(window) == HORIZON and pd.Timestamp(realized[0]) == window[-1] and all(d in market for d in window):
            benchmark = float(np.prod([1+market[d] for d in window])-1)
        size = len(ranked)//10
        random_positions = rng.permutation(len(ranked))
        returns = ranked[TARGET].to_numpy()
        median = float(np.median(returns))
        top, bottom = float(returns[-size:].mean()), float(returns[:size].mean())
        random_top = float(returns[random_positions[:size]].mean())
        random_bottom = float(returns[random_positions[size:2*size]].mean())
        rows.append(dict(date=str(day.date()), count=len(ranked), basket_size=size, top_return=top,
                         bottom_return=bottom, median_return=median, nifty_return=benchmark,
                         random_top_return=random_top, random_bottom_return=random_bottom,
                         strategy=_comparisons(top, bottom, median, benchmark),
                         random_equal_weight=_comparisons(random_top, random_bottom, median, benchmark)))
    return {
        'model_id': 'archived F8_direct_log', 'return_type': 'saved nominal close-to-close labels',
        'schedule': 'every 21st observed tape session, anchored on its first session',
        'nifty_return_method': 'compound the saved NIFTY daily returns only over complete 21-session windows matching label realization',
        'random_baseline': {'seed': SEED, 'method': 'one reproducible equal-weight uniform 10% draw per rebalance; disjoint random short sleeve'},
        'full': {'status': 'available' if rows else 'unavailable', 'strategy': _summary(rows, 'strategy'),
                 'random_equal_weight': _summary(rows, 'random_equal_weight'), 'periods': rows},
        'liquid': {'status': 'unavailable',
                   'reason': 'Tape has no point-in-time liquid membership or 60-session INR turnover history. New ranking scores and memberships were not saved.'},
        'limitations': ['The archival tape only contains rows with realized nominal labels.',
                        'No execution-price or fill field exists on this tape. No next-open portfolio performance is claimed.'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape', type=Path, default=Path('results/predictions/predictions.parquet'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tape = pd.read_parquet(args.tape, columns=['date','symbol',REALIZED,TARGET,SCORE,'nifty50_ret_1d'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(evaluate(tape), stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
