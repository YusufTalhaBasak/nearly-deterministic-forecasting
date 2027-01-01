"""``filtered_forecast`` is the method that the scripts evaluate."""

import json
from pathlib import Path

import numpy as np
import pytest

from nearly_deterministic.ar import ARConfig, sample_ar_batch, sample_tail_batch
from nearly_deterministic.filtered import RESOLUTION, filtered_forecast, noise_share, residual

HORIZON = 32


def model(x: np.ndarray, horizon: int) -> np.ndarray:
    """Any deterministic function of the context."""
    return x[:, -1:] * 0.9 ** np.arange(1, horizon + 1) + 0.1 * x[:, -horizon:]


@pytest.fixture(scope="module")
def contexts() -> np.ndarray:
    x = np.concatenate(
        [
            sample_ar_batch(ARConfig(), 200, 256, rng=3).x,
            sample_tail_batch(ARConfig(), 200, 256, 1e-3, rng=4).x,
        ]
    )
    x[7, -2] += 30.0  # a jump just before the forecast: the guard must act
    return x


def test_it_agrees_with_the_scripts(contexts: np.ndarray) -> None:
    pytest.importorskip("torch")
    from foundation_confirm import gate, guard
    from foundation_horizon import run_forward, whiten_context

    a, e, s = whiten_context(contexts, 3)
    repaired = run_forward(a, contexts, s[:, None] * model(e, HORIZON))
    use = gate(contexts, HORIZON) & guard(contexts)
    expected = np.where(use, repaired, model(contexts, HORIZON))
    got = filtered_forecast(contexts, HORIZON, model, center=False)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)
    assert 0 < use.mean() < 1 and not guard(contexts)[7]


def test_a_closed_gate_returns_the_forecast_of_the_model(contexts: np.ndarray) -> None:
    got = filtered_forecast(contexts, HORIZON, model, tau=0.0)
    np.testing.assert_array_equal(got, model(contexts, HORIZON))


def test_scale_and_offset_do_not_matter(contexts: np.ndarray) -> None:
    def last(x: np.ndarray, horizon: int) -> np.ndarray:
        return np.repeat(x[:, -1:], horizon, 1)

    a = filtered_forecast(contexts, HORIZON, last)
    b = filtered_forecast(1e3 * contexts + 5e4, HORIZON, last)
    np.testing.assert_allclose(b, 1e3 * a + 5e4, rtol=1e-7)


def test_a_constant_context_is_left_to_the_model() -> None:
    x = np.full((2, 64), 3.0)
    got = filtered_forecast(x, 4, lambda z, h: np.repeat(z[:, -1:], h, 1))
    np.testing.assert_array_equal(got, np.full((2, 4), 3.0))


def test_the_residual_has_unit_power_and_the_share_grows(contexts: np.ndarray) -> None:
    _, e, _ = residual(contexts, 3)
    np.testing.assert_allclose((e**2).mean(1), 1.0)
    assert np.all(np.diff(noise_share(contexts, 16), axis=1) >= 0)


def test_the_resolutions_are_those_of_the_lock() -> None:
    lock = json.loads(Path("configs/gate_lock.json").read_text())["resolution"]
    assert lock.keys() == RESOLUTION.keys()
    for name, value in lock.items():
        assert RESOLUTION[name] == pytest.approx(value, rel=5e-3)
