"""The idea of the paper in a few seconds, without downloading a model.

``coarse`` is a stand-in for a neural forecaster with limited relative precision: it knows the best
forecast of every series it is given, but returns it with an error of 2 % of the amplitude of its
input.  This precision is enough for ordinary series and far too low for nearly deterministic ones.
The filter does not make ``coarse`` more precise. It hands it an input on which 2 % is enough.

    python examples/quickstart.py
"""

import numpy as np

from nearly_deterministic.ar import ARConfig, sample_tail_batch
from nearly_deterministic.estimators import burg
from nearly_deterministic.filtered import filtered_forecast, invert

SERIES, N = 1000, 256
rng = np.random.default_rng(0)


def coarse(x: np.ndarray, horizon: int) -> np.ndarray:
    best = invert(burg(x, 16), x, np.zeros((len(x), horizon)))
    amplitude = np.sqrt((x**2).mean(1, keepdims=True))
    return best + 0.02 * amplitude * rng.standard_normal(best.shape)


# nearly deterministic AR series: less than 0.1 % of the power is noise
batch = sample_tail_batch(ARConfig(), SERIES, N + 1, 1e-3, rng=1)
context = batch.x[:, :N]
best = batch.x[:, N] - batch.v[:, N]  # conditional mean of the next value


def failures(forecast: np.ndarray) -> float:
    """Share of forecasts whose avoidable error exceeds the noise."""
    return float(np.mean((forecast[:, 0] - best) ** 2 > batch.noise_var))


print(f"without filter: {failures(coarse(context, 1)):.1%} of the forecasts fail")
print(f"with filter:    {failures(filtered_forecast(context, 1, coarse)):.1%}")
