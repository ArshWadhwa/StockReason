"""Metric contracts shared by saved and newly evaluated research results."""

import numpy as np
import pandas as pd

DEFINITIONS = {
    'nominal_sign': {'event': 'positive, flat or negative nominal return', 'cohort': 'matched finite labels and predictions'},
    'positive_excess': {'event': 'strictly positive return above benchmark', 'cohort': 'selected finite pairs'},
    'daily_rank_ic': {'event': 'Spearman rank association', 'minimum_group_size': 2, 'null': 'undefined for constant rankings'},
    '21_session_portfolio': {'cohort': 'full rebalance schedule', 'periods_per_year': 12, 'annualization': 'geometrically compounded'},
}


def directional_accuracy(actual, predicted, *, event):
    a, p = np.asarray(actual), np.asarray(predicted)
    valid = np.isfinite(a) & np.isfinite(p)
    if event == 'nominal_sign':
        matches = np.sign(a[valid]) == np.sign(p[valid])
    elif event == 'positive_excess':
        matches = (a[valid] > 0) == (p[valid] > 0)
    else:
        raise ValueError(f'Unknown directional event {event}')
    return float(matches.mean()) if len(matches) else np.nan


def daily_rank_ic(actual, predicted, *, minimum=None):
    threshold = minimum or DEFINITIONS['daily_rank_ic']['minimum_group_size']
    pairs = pd.DataFrame({'actual': actual, 'predicted': predicted}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pairs) < threshold or pairs.nunique().min() < 2:
        return np.nan
    return float(pairs.actual.rank().corr(pairs.predicted.rank()))
