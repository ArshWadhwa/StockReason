# Archived excerpt. For active implementations, see docs/ACTIVE_CODE_MAP.md.
"""
Code Excerpt: LightGBM Native Wrapper with L1 Regression Objective
Source: src/models/lightgbm_model.py
"""

from pathlib import Path
from typing import List, Optional, Union
import numpy as np
import lightgbm as lgb

class LightGBMForecaster:
    """Production LightGBM Forecaster with native text serialization (.txt) and L1 objective."""
    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        n_estimators: int = 300,
        learning_rate: float = 0.03,
        max_depth: int = 6,
        num_leaves: int = 31,
        objective: str = "regression_l1",
    ):
        self.feature_names = feature_names or []
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.objective = objective
        self.booster_: Optional[lgb.Booster] = None

    def fit(self, X_train, y_train, X_val=None, y_val=None, sample_weights=None, early_stopping_rounds=30):
        self.model_ = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            num_leaves=self.num_leaves,
            objective=self.objective,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )
        eval_set = [(X_val, y_val)] if (X_val is not None and y_val is not None) else None
        callbacks = [lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)] if eval_set else None

        self.model_.fit(X_train, y_train, sample_weight=sample_weights, eval_set=eval_set, callbacks=callbacks)
        self.booster_ = self.model_.booster_
        return self

    def save_model(self, path: Union[str, Path]):
        """Saves native text model (.txt) eliminating pickle dependencies."""
        if self.booster_ is not None:
            self.booster_.save_model(str(path))
