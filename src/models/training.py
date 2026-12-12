"""Train named nominal forecasters using purged inner validation."""

import logging
import time

import numpy as np
import pandas as pd

from src.models.baseline import HierarchicalShrinkageBaseline
from src.models.catboost_model import CatBoostForecaster
from src.models.lightgbm_model import LightGBMForecaster

logger = logging.getLogger("model_training")
CASH_FLOW = {"free_cash_flow": "fcf_to_revenue", "profit_to_fcf_divergence": "profit_fcf_gap_to_revenue"}


def normalize_return_features(frame):
    """Use distinct names so callers cannot accidentally supply raw-scale features."""
    result = frame.copy()
    if {"macd_diff", "close"}.issubset(result):
        result["macd_pct"] = result.macd_diff / result.close.where(result.close > 0)
    if "revenue_from_operations" in result:
        revenue = result.revenue_from_operations.where(result.revenue_from_operations > 0)
        for raw, scaled in CASH_FLOW.items():
            if raw in result:
                result[scaled] = result[raw] / revenue
    return result


def train_production_models(train_df, cal_df, feature_cols, horizon=21):
    """Fit past-only candidates and retain native missing values and feature names."""
    start = time.monotonic()
    target = f"target_return_nominal_{horizon}d"
    realized = f"target_realization_date_{horizon}d"
    price = f"target_price_{horizon}d"
    if all("target_realization_date" in frame for frame in (train_df, cal_df)):
        if any(realized not in frame for frame in (train_df, cal_df)):
            realized = "target_realization_date"
    if any(not {"date", realized, target}.issubset(frame) for frame in (train_df, cal_df)):
        raise ValueError("Model training requires both observation dates and actual label realization dates")

    train = normalize_return_features(train_df)
    calib = normalize_return_features(cal_df)
    features = list(dict.fromkeys(
        CASH_FLOW.get(c, "macd_pct" if c == "macd_diff" else c)
        for c in feature_cols if c != "close"
    ))
    if not features:
        raise ValueError("At least one named training feature is required")
    sessions = pd.DatetimeIndex(pd.concat([train.date, calib.date]).drop_duplicates()).sort_values()
    cutoff = calib.date.min()

    def past(frame, cut):
        boundary = sessions.searchsorted(cut)
        if boundary <= horizon:
            raise ValueError("Insufficient history for the trading-session embargo")
        return frame.loc[
            frame.date.lt(sessions[boundary-horizon]) & frame[realized].lt(cut) & frame[target].notna()
        ]

    train = past(train, cutoff)
    calib = calib.loc[calib[target].notna()]
    base = HierarchicalShrinkageBaseline(horizon=horizon).fit(train, ret_col=target)
    if not calib.empty and price in calib:
        base.tune_alpha(calib, ret_col=target, target_price_col=price)

    inner = []
    last_year = train.date.dt.year.max()
    for year in (last_year - 1, last_year):
        begin, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        valid = train.loc[train.date.ge(begin) & train.date.lt(end) & train[realized].lt(end)]
        if not valid.empty and sessions.searchsorted(begin) > horizon:
            fit = past(train, begin)
            if not fit.empty:
                inner.append((fit, valid))
    if not inner:
        raise ValueError("No usable purged inner validation folds")

    def matrix(frame):
        return frame[features].astype("float32").replace([np.inf, -np.inf], np.nan)

    def select(factory):
        scores = {}
        for count in (24, 48, 80):
            losses = []
            for fit, valid in inner:
                candidate = factory(count).fit(matrix(fit), fit[target])
                losses.append(np.mean(abs(candidate.predict(matrix(valid)) - valid[target])))
            scores[count] = np.mean(losses)
        return factory(min(scores,key=scores.get)).fit(matrix(train),train[target])

    lgb = select(lambda n: LightGBMForecaster(feature_names=features, n_estimators=n))
    cb = select(lambda n: CatBoostForecaster(feature_names=features, iterations=n))
    elapsed = round(time.monotonic()-start,2)
    logger.info("Trained baseline, LightGBM, and CatBoost in %.2f seconds",elapsed)
    return {"baseline":base,"lightgbm":lgb,"catboost":cb,"training_duration":elapsed,"feature_count":len(features)}
