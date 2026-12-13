"""Heterogeneous autoregression on trailing daily, weekly and monthly variance."""
import numpy as np
from sklearn.linear_model import LinearRegression

from .data_loader import trailing


def predictors(returns):
    squared = returns ** 2
    return squared, trailing(squared, 5), trailing(squared, 22)


def fit_har(features, future_volatility, training):
    good = np.isfinite(features).all(axis=1)
    fit = training & good & np.isfinite(future_volatility)
    model = LinearRegression().fit(features[fit], future_volatility[fit] ** 2)
    predictions = np.full(len(features), np.nan)
    predictions[good] = np.sqrt(np.maximum(model.predict(features[good]), 1e-8))
    return predictions
