"""Classical in-context baselines: estimate an AR filter from a prefix, predict the next sample.

Every estimator maps a batch of prefixes ``x[:, :n]`` (shape ``(B, n)``) and a
model order to prediction-error filters ``[1, â(1..p)]`` of shape ``(B, p + 1)``.

* :func:`yule_walker` — autocorrelation method solved with Levinson-Durbin
  (biased autocorrelation estimate ⇒ the filter is always minimum phase).
* :func:`burg` — Burg's maximum-entropy method; reflection coefficients from the
  harmonic mean of forward/backward errors (always minimum phase, no windowing).
* :func:`least_squares` — covariance method / ordinary least squares on the
  regression ``x(t) ~ x(t-1..t-p)`` (not guaranteed stable).

Processes are zero-mean by construction, so no estimator subtracts a sample mean.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .levinson import levinson_durbin, step_up

FloatArray = NDArray[np.float64]
Estimator = Callable[[FloatArray, int], FloatArray]

__all__ = [
    "ESTIMATORS",
    "Estimator",
    "autocorrelation",
    "burg",
    "least_squares",
    "predict_next",
    "yule_walker",
]


def _as_batch(x: ArrayLike) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"expected shape (B, n) or (n,), got {arr.shape}")
    return arr


def autocorrelation(x: ArrayLike, max_lag: int) -> FloatArray:
    """Biased sample autocorrelation r̂(k) = (1/n) Σ_{t=k}^{n-1} x(t) x(t-k), k = 0..max_lag.

    The 1/n (rather than 1/(n-k)) normalisation makes the Toeplitz matrix
    positive semi-definite, which is what guarantees a stable Yule-Walker filter.
    Lags ``k >= n`` are returned as zero.
    """
    x = _as_batch(x)
    n = x.shape[1]
    r = np.zeros((x.shape[0], max_lag + 1))
    for k in range(min(max_lag, n - 1) + 1):
        r[:, k] = np.einsum("bt,bt->b", x[:, k:], x[:, : n - k]) / n
    return r


def yule_walker(x: ArrayLike, order: int) -> FloatArray:
    """Autocorrelation-method AR estimate via Levinson-Durbin (Hayes §5.2)."""
    x = _as_batch(x)
    p = min(order, x.shape[1] - 1)
    a = np.zeros((x.shape[0], order + 1))
    a[:, 0] = 1.0
    if p <= 0:
        return a
    a[:, : p + 1] = levinson_durbin(autocorrelation(x, p), p).a
    return a


def burg(x: ArrayLike, order: int) -> FloatArray:
    """Burg's method (Hayes §6.4.2).

    At stage j the reflection coefficient minimises the sum of forward and
    backward prediction-error energies,

        Γ_{j+1} = -2 Σ e⁺_j(t) e⁻_j(t-1) / Σ (e⁺_j(t)² + e⁻_j(t-1)²),

    so |Γ| <= 1 by Cauchy-Schwarz and the resulting filter is minimum phase.
    """
    x = _as_batch(x)
    B, n = x.shape
    p = min(order, n - 1)
    a = np.zeros((B, order + 1))
    a[:, 0] = 1.0
    if p <= 0:
        return a
    f = x.copy()  # forward errors  e⁺_j(t), valid for t >= j
    b = x.copy()  # backward errors e⁻_j(t), valid for t >= j
    gammas = np.zeros((B, p))
    for j in range(p):
        ef = f[:, j + 1 :]  # e⁺_j(t),   t = j+1..n-1
        eb = b[:, j : n - 1]  # e⁻_j(t-1), t = j+1..n-1
        num = -2.0 * np.einsum("bt,bt->b", ef, eb)
        den = np.einsum("bt,bt->b", ef, ef) + np.einsum("bt,bt->b", eb, eb)
        g = np.divide(num, den, out=np.zeros(B), where=den > 0)
        f_new = ef + g[:, None] * eb
        b_new = eb + g[:, None] * ef
        f[:, j + 1 :] = f_new
        b[:, j + 1 :] = b_new
        gammas[:, j] = g
    a[:, : p + 1] = step_up(gammas)
    return a


def least_squares(x: ArrayLike, order: int) -> FloatArray:
    """Covariance-method (unwindowed least-squares) AR estimate.

    Minimises Σ_{t=p}^{n-1} (x(t) + Σ_k a(k) x(t-k))².  When the regression is
    under-determined (n - p < p) the minimum-norm solution is returned.
    """
    x = _as_batch(x)
    B, n = x.shape
    p = min(order, n - 1)
    a = np.zeros((B, order + 1))
    a[:, 0] = 1.0
    if p <= 0:
        return a
    rows = n - p
    # Design matrix: X[b, t, k] = x[b, p + t - 1 - k], target y[b, t] = x[b, p + t]
    X = np.stack([x[:, p - 1 - k : p - 1 - k + rows] for k in range(p)], axis=-1)
    y = x[:, p:]
    phi = np.einsum("bkt,bt->bk", np.linalg.pinv(X), y)
    a[:, 1 : p + 1] = -phi
    return a


def predict_next(x: ArrayLike, a: ArrayLike) -> FloatArray:
    """One-step prediction x̂(n) = -Σ_{k=1}^{p} a(k) x(n-k) from prefixes ``x[:, :n]``.

    Prefixes shorter than the filter are implicitly zero-padded on the left.
    """
    x = _as_batch(x)
    a = np.asarray(a, dtype=np.float64)
    p = a.shape[-1] - 1
    n = x.shape[1]
    k = min(p, n)
    if k == 0:
        return np.zeros(x.shape[0])
    recent = x[:, n - 1 : n - 1 - k : -1] if n - 1 - k >= 0 else x[:, ::-1]
    pred: FloatArray = -np.einsum("bk,bk->b", a[:, 1 : k + 1], recent)
    return pred


ESTIMATORS: dict[str, Estimator] = {
    "yule_walker": yule_walker,
    "burg": burg,
    "least_squares": least_squares,
}


MAX_ORDER = 8


def burg_iterates(x: ArrayLike, max_order: int) -> FloatArray:
    """Order-k Burg filters for k = 0 … max_order (Burg is order-recursive as well)."""
    out = np.zeros((max_order + 1, np.asarray(x).shape[0], max_order + 1))
    for k in range(max_order + 1):
        out[k, :, : k + 1] = burg(x, k)[:, : k + 1] if k > 0 else 1.0
    return out


def burg_order_selected(x: np.ndarray, criterion: str) -> tuple[np.ndarray, np.ndarray]:
    """Burg filters of order 0…MAX_ORDER, order chosen per task by AIC or MDL on the prefix."""
    its = burg_iterates(x, MAX_ORDER)  # (MAX_ORDER + 1, B, MAX_ORDER + 1)
    b, n = x.shape
    rows = n - MAX_ORDER
    eps = np.empty((MAX_ORDER + 1, b))
    for k in range(MAX_ORDER + 1):
        e = sum(its[k][:, j : j + 1] * x[:, MAX_ORDER - j : n - j] for j in range(MAX_ORDER + 1))
        eps[k] = (np.asarray(e) ** 2).mean(1)
    ks = np.arange(MAX_ORDER + 1)[:, None]
    penalty = 2.0 * ks if criterion == "aic" else ks * np.log(rows)
    k_best = np.argmin(rows * np.log(np.maximum(eps, 1e-300)) + penalty, axis=0)
    return its[k_best, np.arange(b)], k_best
