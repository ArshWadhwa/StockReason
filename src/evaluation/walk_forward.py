"""Expanding 21-session folds, comparable metrics, and execution simulation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZON = 21
TARGET = 'target_return_nominal_21d'
REALIZED = 'target_realization_date_21d'
ROUND_TRIP_COST = 0.0025


def json_safe(value):
    """Convert undefined statistics to JSON null while preserving numeric counts."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


@dataclass(frozen=True)
class Fold:
    year: int
    train: np.ndarray
    test: np.ndarray


def purged_training(frame, cutoff, sessions):
    """Apply the exchange-session embargo and verify actual label maturity."""
    boundary = sessions.searchsorted(cutoff)
    if boundary <= HORIZON:
        raise ValueError('Insufficient sessions before the fold boundary')
    return (
        frame[TARGET].notna()
        & frame.date.lt(sessions[boundary - HORIZON])
        & frame[REALIZED].lt(cutoff)
    ).to_numpy()


def expanding_folds(frame, sessions, years=range(2020, 2027)):
    for year in years:
        start = pd.Timestamp(year, 1, 1)
        end = pd.Timestamp(year + 1, 1, 1)
        train = purged_training(frame, start, sessions)
        test = (frame.date.ge(start) & frame.date.lt(end)).to_numpy()
        yield Fold(year, train, test)


def daily_statistics(frame, score, rebalances):
    """Select deciles using the entire observable cohort before reading outcomes."""
    data = frame[['date', 'symbol', TARGET, 'execution_return']].assign(score=score)
    data = data.dropna(subset=['score'])
    daily = []
    orders = []
    for date, group in data.groupby('date', sort=True):
        labeled = group.dropna(subset=[TARGET])
        ic = np.nan
        if len(labeled) >= 2 and labeled.score.nunique() > 1 and labeled[TARGET].nunique() > 1:
            ic = labeled.score.rank().corr(labeled[TARGET].rank())
        spread = np.nan
        if len(group) >= 10 and group.score.nunique() > 1:
            ranked = group.sort_values(['score', 'symbol'], kind='stable')
            n = len(ranked) // 10
            bottom, top = ranked.iloc[:n], ranked.iloc[-n:]
            spread = top[TARGET].mean() - bottom[TARGET].mean()
            if date in rebalances:
                orders.append((date, top.set_index('symbol').execution_return, bottom.set_index('symbol').execution_return))
        daily.append((date, ic, spread))
    return pd.DataFrame(daily, columns=['date', 'ic', 'spread']), orders


def simulate_portfolios(orders, cost=ROUND_TRIP_COST):
    """Use next-open holding returns, with explicit missing-price and turnover accounting."""
    records = []
    weights = {'long': pd.Series(dtype=float), 'short': pd.Series(dtype=float)}
    for date, long_returns, short_returns in orders:
        record = {'date': date}
        for name, returns in [('long', long_returns), ('short', short_returns)]:
            signed = returns.fillna(0) * (1 if name == 'long' else -1)
            target = pd.Series(1 / len(signed), index=signed.index)
            previous, current = weights[name].align(target, fill_value=0)
            traded = (current - previous).abs().sum()
            gross = float(target.dot(signed))
            weights[name] = target * (1 + signed) / (1 + gross) if 1 + gross > 0 else target
            record[name + '_gross'] = gross
            record[name + '_turnover'] = traded / 2
            record[name + '_net'] = gross - traded * cost / 2
            record[name + '_missing'] = int(returns.isna().sum())
        for suffix in ('gross', 'net', 'turnover', 'missing'):
            record['spread_' + suffix] = (record['long_' + suffix] + record['short_' + suffix]) / 2
        records.append(record)
    if records:
        for name in ('long', 'short'):
            records[-1][name + '_net'] -= cost / 2
            records[-1][name + '_turnover'] += 0.5
        for suffix in ('net', 'turnover'):
            records[-1]['spread_' + suffix] = (records[-1]['long_' + suffix] + records[-1]['short_' + suffix]) / 2
    return pd.DataFrame(records)


def portfolio_metrics(returns, kind):
    if returns.empty:
        return {}
    gross, net = returns[kind+'_gross'].to_numpy(), returns[kind+'_net'].to_numpy()
    periods = 252 / HORIZON
    wealth = np.cumprod(1 + net)
    high = np.maximum.accumulate(np.r_[1, wealth])[1:]
    def annualized(pnl):
        return (np.prod(1 + pnl)**(periods / len(pnl)) - 1) if (pnl > -1).all() else np.nan
    return dict(
        periods=len(net), net=annualized(net), gross=annualized(gross),
        sharpe=net.mean()/net.std(ddof=1)*np.sqrt(periods) if len(net)>1 and net.std(ddof=1)>0 else np.nan,
        drawdown=(wealth/high-1).min(), turnover=returns[kind+'_turnover'].mean(),
        missing=returns[kind+'_missing'].sum(),
    )


def score_predictions(frame, score, signal, nominal_return, rebalances, benchmark_target=None):
    labeled = frame[TARGET].notna().to_numpy()
    selected = labeled & np.isfinite(signal)
    actual = frame[TARGET].to_numpy() if benchmark_target is None else benchmark_target
    selected &= np.isfinite(actual)
    truth = actual[selected]
    positive = (truth > 0).mean() if len(truth) else np.nan
    direction = np.sign(signal[selected])
    accuracy = (direction == np.sign(truth)).mean() if len(truth) else np.nan
    # Probability and rank signals have a binary sign, with flat included as nonpositive.
    if benchmark_target is not None and len(truth):
        accuracy = ((direction > 0) == (truth > 0)).mean()
    daily, orders = daily_statistics(frame, score, rebalances)
    available = daily.ic.dropna()
    nonoverlap = daily.loc[daily.date.isin(rebalances), 'ic'].dropna()
    def ir(values):
        return values.mean()/values.std(ddof=1) if len(values)>1 and values.std(ddof=1)>0 else np.nan
    result = dict(
        n=int(selected.sum()), coverage=selected.sum()/labeled.sum(), accuracy=accuracy,
        base=positive, acc_vs_base=accuracy-max(positive, 1-positive),
        ic=available.mean(), nonoverlap_ic=nonoverlap.mean(), daily_ir=ir(available),
        nonoverlap_ir=ir(nonoverlap), spread=daily.spread.mean(), ic_days=len(available),
        nonoverlap_days=len(nonoverlap),
    )
    if nominal_return is not None:
        quoted = frame.target_price_21d.to_numpy()
        use = labeled & (quoted > 0) & np.isfinite(nominal_return)
        error = abs(frame.close.to_numpy()[use]*(1+nominal_return[use])-quoted[use])
        result.update(mape=(error/quoted[use]).mean(), mae=error.mean())
    return result, daily, orders
