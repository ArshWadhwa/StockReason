"""Expanding 21-session folds, comparable metrics, and execution simulation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.evaluation.metric_definitions import DEFINITIONS, daily_rank_ic, directional_accuracy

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
        ic = daily_rank_ic(labeled[TARGET], labeled.score)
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


def simulate_portfolios(orders, cost=ROUND_TRIP_COST, *, scheduled=None):
    """Mark signed notional on each sleeve; no quote pair means an unfilled cash slot."""
    by_date = {date: (long, short) for date, long, short in orders}
    dates = sorted(by_date if scheduled is None else by_date.keys() | set(scheduled))
    empty = pd.Series(dtype=float)
    records = []
    drifted = {"long": empty, "short": empty}
    for date in dates:
        record = {"date": date}
        for name, returns in zip(("long", "short"), by_date.get(date, (empty, empty))):
            observed = returns[np.isfinite(returns) & returns.ge(-1)]
            side = 1 if name == "long" else -1
            signed_target = pd.Series(side / len(returns), index=observed.index) if len(returns) else empty
            previous, current = drifted[name].align(signed_target, fill_value=0)
            traded = float((current - previous).abs().sum())
            gross = float(signed_target.dot(observed))
            marked = signed_target * (1 + observed)
            exit_traded = float(marked.abs().sum()) if date == dates[-1] else 0.0
            net = gross - (traded + exit_traded) * cost / 2
            drifted[name] = marked / (1 + net) if 1 + net > 0 else empty
            total = marked.abs().sum()
            record.update({
                name + "_gross": gross, name + "_turnover": (traded + exit_traded) / 2,
                name + "_net": net, name + "_missing": len(returns) - len(observed),
                name + "_filled": len(observed),
                name + "_largest_notional_share": float(marked.abs().max()/total) if total else np.nan,
            })
        for suffix in ("gross", "net", "turnover"):
            record["spread_" + suffix] = (record["long_" + suffix] + record["short_" + suffix]) / 2
        for suffix in ("missing", "filled"):
            record["spread_" + suffix] = record["long_" + suffix] + record["short_" + suffix]
        records.append(record)
    return pd.DataFrame(records)


def portfolio_metrics(returns, kind):
    if returns.empty:
        return {}
    gross, net = returns[kind+'_gross'].to_numpy(), returns[kind+'_net'].to_numpy()
    periods = DEFINITIONS["21_session_portfolio"]["periods_per_year"]
    wealth = np.cumprod(1 + net)
    high = np.maximum.accumulate(np.r_[1, wealth])[1:]
    def annualized(pnl):
        return (np.prod(1 + pnl)**(periods / len(pnl)) - 1) if (pnl > -1).all() else np.nan
    return dict(
        periods=len(net), net=annualized(net), gross=annualized(gross),
        sharpe=net.mean()/net.std(ddof=1)*np.sqrt(periods) if len(net)>1 and net.std(ddof=1)>0 else np.nan,
        drawdown=(wealth/high-1).min(), turnover=returns[kind+'_turnover'].mean(),
        missing=returns[kind+'_missing'].sum(), filled=returns[kind+'_filled'].sum(),
    )


def score_predictions(frame, score, signal, nominal_return, rebalances, benchmark_target=None):
    labeled = frame[TARGET].notna().to_numpy()
    selected = labeled & np.isfinite(signal)
    actual = frame[TARGET].to_numpy() if benchmark_target is None else benchmark_target
    selected &= np.isfinite(actual)
    truth = actual[selected]
    positive = (truth > 0).mean() if len(truth) else np.nan
    event = 'nominal_sign' if benchmark_target is None else 'positive_excess'
    accuracy = directional_accuracy(truth, signal[selected], event=event)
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
