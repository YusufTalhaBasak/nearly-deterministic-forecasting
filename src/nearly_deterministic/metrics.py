"""Excess prediction risk η(n) relative to the oracle error ε_p = σ_v².

    η(n) = E_task[ E[(x(n) - x̂(n))²] / ε_p ] - 1

η = 0 means the predictor is as good as knowing the true AR filter; for
consistent estimators of known order, η(n) ≈ p / n for large n.

Variance reduction
------------------
On synthetic data the innovation v(n) — the oracle's own error — is known.
Because E[v(n)² / σ_v²] = 1 exactly, the per-task statistic

    z = (e(n)² - v(n)²) / σ_v²

is an unbiased estimate of η whose variance is far smaller than that of
e²/σ_v² - 1 (the χ²₁ noise of v² cancels; only the 2·v·δ + δ² term of the
estimation error δ = e - v remains).  This is a classical control variate and
lets small differences between predictors be resolved with modest batch sizes.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import toeplitz

FloatArray = NDArray[np.float64]

__all__ = ["RiskEstimate", "excess_risk", "filter_excess_risk"]


class RiskEstimate(NamedTuple):
    """Mean excess risk with its standard error over the batch."""

    mean: float
    stderr: float


def excess_risk(
    error: ArrayLike,
    noise_var: ArrayLike,
    innovation: ArrayLike | None = None,
) -> RiskEstimate:
    """Estimate η from per-task one-step errors.

    Parameters
    ----------
    error:
        Prediction errors e = x(n) - x̂(n), shape ``(B,)``.
    noise_var:
        True innovation variances σ_v² (= ε_p) per task, shape ``(B,)``.
    innovation:
        True innovations v(n), shape ``(B,)``.  If given, the control-variate
        estimator is used; otherwise the plain estimator e²/σ_v² - 1.
    """
    e = np.asarray(error, dtype=np.float64)
    s2 = np.asarray(noise_var, dtype=np.float64)
    if innovation is None:
        z = e**2 / s2 - 1.0
    else:
        v = np.asarray(innovation, dtype=np.float64)
        z = (e**2 - v**2) / s2
    n = z.size
    se = float(z.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return RiskEstimate(mean=float(z.mean()), stderr=se)


def filter_excess_risk(
    a_hat: ArrayLike, a_true: ArrayLike, r_true: ArrayLike, noise_var: ArrayLike
) -> FloatArray:
    """Exact excess risk of a *fixed* fitted filter on its own task, per task.

    For a monic filter â applied to fresh samples of a stationary process with
    autocovariance r, the prediction MSE is ε_p + dᵀ R d with d = â - a and R the
    Toeplitz matrix of r, so

        δ = dᵀ R d / σ_v²  >= 0.

    Unlike :func:`excess_risk`, δ has no innovation noise, so its *distribution*
    across tasks (e.g. tail behaviour of an estimator) can be inspected directly.

    Shapes: ``a_hat``, ``a_true`` ``(B, P + 1)``; ``r_true`` ``(B, >= P + 1)``;
    ``noise_var`` ``(B,)``.
    """
    a_hat = np.asarray(a_hat, dtype=np.float64)
    a_true = np.asarray(a_true, dtype=np.float64)
    r = np.asarray(r_true, dtype=np.float64)
    d = a_hat - a_true
    L = d.shape[-1]
    R = np.stack([toeplitz(row[:L]) for row in r])
    quad = np.einsum("bi,bij,bj->b", d, R, d)
    return np.asarray(quad / np.asarray(noise_var, dtype=np.float64), dtype=np.float64)
