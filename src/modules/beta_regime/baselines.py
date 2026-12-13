import numpy as np


def shrink(beta, short_beta):
    """Empirical Bayes shrinkage using current cross-sectional dispersion and a noisy short estimate."""
    count = np.isfinite(beta).sum(axis=1, keepdims=True)
    prior = np.divide(np.nansum(beta, axis=1, keepdims=True), count,
                      out=np.ones((len(beta), 1)), where=count > 0)
    spread = np.divide(np.nansum((beta-prior)**2, axis=1, keepdims=True), count,
                       out=np.zeros_like(prior), where=count > 0)
    common = np.isfinite(short_beta) & np.isfinite(beta)
    squared = np.where(common, (short_beta-beta)**2, 0)
    error = np.divide(squared.sum(axis=1, keepdims=True), common.sum(axis=1, keepdims=True),
                      out=np.zeros_like(prior), where=common.any(axis=1, keepdims=True))
    signal = np.maximum(spread-error/3, 0)
    weight = signal / np.maximum(signal+error/3, 1e-12)
    return np.where(np.isfinite(beta), prior + weight*(beta-prior), np.nan)
