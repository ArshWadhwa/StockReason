"""Fixed model settings. Neither validation nor test selects tree counts."""
from lightgbm import LGBMClassifier, LGBMRegressor
import numpy as np

PARAMS = dict(n_estimators=100, learning_rate=.07, num_leaves=24, min_child_samples=150,
              max_bin=63, random_state=42, deterministic=True, force_col_wise=True,
              verbosity=-1, n_jobs=4)


def classifier(features, labels, fit, evaluation):
    model = LGBMClassifier(**PARAMS).fit(features.loc[fit], labels[fit])
    return model.predict_proba(features.loc[evaluation])[:, 1]


def regress(features, target, fit, evaluation, quantile=False):
    config = dict(objective="quantile", alpha=.10) if quantile else dict(objective="regression")
    model = LGBMRegressor(**PARAMS, **config).fit(features.loc[fit], target[fit])
    result = np.full(len(features), np.nan)
    result[evaluation] = model.predict(features.loc[evaluation])
    return result
