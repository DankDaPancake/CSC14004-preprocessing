"""Phillips–Perron Z-t with an intercept and Bartlett HAC correction."""

import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.adfvalues import mackinnonp


def phillips_perron(values, lags=None):
    """Return (Z-t statistic, asymptotic p-value, Newey–West bandwidth)."""
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or y.size < 5 or not np.isfinite(y).all():
        raise ValueError('PP requires at least five finite, 1-D observations')
    y = y - y.mean()
    n = y.size - 1
    if lags is None:
        lags = int(np.ceil(12 * (y.size / 100) ** 0.25))
        lags = min(lags, n - 1)
    if not isinstance(lags, (int, np.integer)) or not 0 <= lags < n:
        raise ValueError('PP bandwidth must be an integer between 0 and n-1')

    design = np.column_stack((y[:-1], np.ones(n)))
    if np.linalg.matrix_rank(design) < 2:
        raise ValueError('PP regression is rank deficient')
    fit = OLS(y[1:], design).fit()
    u = fit.resid
    gamma0 = float(u @ u / n)
    long_run = gamma0
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        long_run += 2 * weight * float(u[lag:] @ u[:-lag] / n)
    beta_se = float(fit.bse[0])
    if gamma0 <= 0 or long_run <= 0 or beta_se <= 0:
        raise ValueError('PP requires positive residual and coefficient variances')
    s = np.sqrt(fit.mse_resid)
    tau = (np.sqrt(gamma0 / long_run) * (fit.params[0] - 1) / beta_se
           - (long_run - gamma0) * n * beta_se / (2 * np.sqrt(long_run) * s))
    return float(tau), float(mackinnonp(tau, regression='c', N=1)), int(lags)
