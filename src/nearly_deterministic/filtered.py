"""The method of the paper for any forecaster: filter, gate and guard (Section 3).

``filtered_forecast`` calls the forecaster twice, on the context and on the residual of a short
linear filter, and decides for every step which of the two forecasts is used.  The forecaster is a
function ``model(contexts, horizon)`` from an array (series, samples) to an array (series, horizon)
and is not changed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from .ar import FloatArray
from .estimators import burg

Forecaster = Callable[[FloatArray, int], ArrayLike]

# Noise share below which the typical forecast of a model fails (Section 5.2), measured on
# simulated series; the thresholds of the second gate, as in configs/gate_lock.json.
RESOLUTION = {
    "chronos-bolt": 0.0818,
    "chronos-2": 0.0193,
    "moirai-2": 0.0172,
    "tirex": 0.00196,
    "timesfm-2.5": 0.00157,
    "chronos-3": 0.000696,
    "toto-2": 0.000549,
}


def residual(x: FloatArray, k: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Burg-k filter (first entry 1), residual of unit mean square, and its scale s."""
    a, n = burg(x, k), x.shape[1]
    e = np.zeros((len(x), n - k))
    for j in range(k + 1):
        e += a[:, j : j + 1] * x[:, k - j : n - j]
    s = np.sqrt((e**2).mean(1))
    return a, e / np.where(s > 0, s, 1.0)[:, None], s


def invert(a: FloatArray, x: FloatArray, e: FloatArray) -> FloatArray:
    """Run the filter forward from the end of x over the forecast residuals e."""
    k, horizon = a.shape[1] - 1, e.shape[1]
    y = np.concatenate([x[:, x.shape[1] - k :], np.zeros((len(x), horizon))], 1)
    for h in range(horizon):
        y[:, k + h] = e[:, h] - (a[:, 1:] * y[:, h : h + k][:, ::-1]).sum(1)
    return y[:, k:]


def noise_share(x: ArrayLike, horizon: int = 1, order: int = 8) -> FloatArray:
    """W_i: share of the power of the context that cannot be predicted i steps ahead."""
    z = np.atleast_2d(np.asarray(x, dtype=np.float64))
    z = z - z.mean(1, keepdims=True)
    return _noise_share(z, horizon, order)


def _noise_share(x: FloatArray, horizon: int, order: int = 8) -> FloatArray:
    a, _, s = residual(x, order)
    pulse = np.zeros(horizon)
    pulse[0] = 1.0
    psi = np.stack([lfilter([1.0], row, pulse) for row in a])
    power = (x**2).mean(1)
    w = np.cumsum(psi**2, 1) * (s**2 / np.where(power > 0, power, 1.0))[:, None]
    return np.nan_to_num(np.asarray(w, dtype=np.float64), nan=np.inf)


def filtered_forecast(
    x: ArrayLike,
    horizon: int,
    model: Forecaster,
    *,
    k: int = 3,
    tau: float = 0.3,
    guard: float = 5.0,
    center: bool = True,
) -> FloatArray:
    """Forecast with the filter where the noise share is below ``tau``, else as usual.

    ``tau=0.3`` suits series that are known to be nearly deterministic; the resolution of the
    model (``RESOLUTION``) is the safer choice for arbitrary series.  The filter is not used if one
    of the last 8 residuals exceeds ``guard`` times their scale, or if the context is exactly
    predictable up to rounding.
    """
    z = np.atleast_2d(np.asarray(x, dtype=np.float64))
    mean = z.mean(1, keepdims=True) if center else np.zeros((len(z), 1))
    plain = np.asarray(model(z, horizon), dtype=np.float64)
    c = z - mean
    a, e, s = residual(c, k)
    repaired = invert(a, c, s[:, None] * np.asarray(model(e, horizon), dtype=np.float64)) + mean
    exact = s < 1e-9 * np.sqrt((c**2).mean(1))
    calm = np.abs(e[:, -8:]).max(1) <= guard
    use = (_noise_share(c, horizon) < tau) & (calm & ~exact)[:, None]
    return np.where(use, repaired, plain)
