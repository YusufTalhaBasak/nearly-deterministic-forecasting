import numpy as np
import pytest

from nearly_deterministic import (
    ARConfig,
    ar_autocovariance,
    is_minimum_phase,
    sample_ar_batch,
    sample_ar_coefficients,
)


def test_coefficients_have_requested_pole_radii() -> None:
    rng = np.random.default_rng(0)
    for p in range(1, 9):
        a, poles = sample_ar_coefficients(rng, p, 0.3, 0.9)
        assert a.shape == (p + 1,) and a[0] == 1.0
        assert np.all((np.abs(poles) >= 0.3 - 1e-12) & (np.abs(poles) <= 0.9 + 1e-12))
        np.testing.assert_allclose(np.sort_complex(np.roots(a)), np.sort_complex(poles), atol=1e-8)


def test_ar1_autocovariance_closed_form() -> None:
    a1, s2 = -0.7, 2.0  # x(n) = 0.7 x(n-1) + v(n)
    r = ar_autocovariance([1.0, a1], s2, 6)
    expected = s2 * (-a1) ** np.arange(7) / (1 - a1**2)
    np.testing.assert_allclose(r, expected, rtol=1e-12)


def test_autocovariance_satisfies_yule_walker_recursion() -> None:
    rng = np.random.default_rng(1)
    a, _ = sample_ar_coefficients(rng, 5, 0.2, 0.95)
    r = ar_autocovariance(a, 1.0, 20)
    for k in range(1, 21):
        lagged = np.array([r[abs(k - j)] for j in range(6)])
        assert np.dot(a, lagged) == pytest.approx(0.0, abs=1e-10)


def test_batch_shapes_orders_and_stability() -> None:
    cfg = ARConfig(p_min=2, p_max=6, rho_min=0.1, rho_max=0.95)
    b = sample_ar_batch(cfg, 300, 64, rng=0)
    assert b.x.shape == b.v.shape == (300, 64)
    assert b.a.shape == (300, 7) and b.poles.shape == (300, 6)
    assert set(np.unique(b.order)) <= set(range(2, 7))
    for i in range(b.batch_size):
        p = b.order[i]
        np.testing.assert_allclose(b.a[i, p + 1 :], 0.0)
    assert is_minimum_phase(b.a).all()


def test_innovations_regenerate_the_signal() -> None:
    b = sample_ar_batch(ARConfig(), 50, 200, rng=2)
    P = b.a.shape[1] - 1
    for i in range(b.batch_size):
        # x(n) + Σ a(k) x(n-k) = v(n) for every n with a full history inside the window
        resid = np.convolve(b.x[i], b.a[i])[P : b.length]
        np.testing.assert_allclose(resid, b.v[i, P:], atol=1e-9)


def test_variance_normalisation_and_stationarity() -> None:
    b = sample_ar_batch(ARConfig(rho_max=0.9), 4000, 256, rng=3)
    # Unit stationary variance, at the start (no transient) as well as at the end.
    assert b.x[:, 0].var() == pytest.approx(1.0, abs=0.06)
    assert b.x[:, -1].var() == pytest.approx(1.0, abs=0.06)
    for i in range(5):
        r0 = ar_autocovariance(b.a[i, : b.order[i] + 1], b.noise_var[i], 0)[0]
        assert r0 == pytest.approx(1.0, rel=1e-10)


def test_unnormalised_noise_variance_is_kept() -> None:
    b = sample_ar_batch(ARConfig(noise_var=0.5, normalize="none"), 10, 32, rng=4)
    np.testing.assert_allclose(b.noise_var, 0.5)


def test_reproducible_with_seed() -> None:
    cfg = ARConfig()
    b1, b2 = sample_ar_batch(cfg, 20, 40, rng=7), sample_ar_batch(cfg, 20, 40, rng=7)
    np.testing.assert_array_equal(b1.x, b2.x)
    np.testing.assert_array_equal(b1.a, b2.a)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(p_min=0),
        dict(p_min=5, p_max=3),
        dict(rho_max=1.0),
        dict(rho_min=0.9, rho_max=0.5),
        dict(noise_var=0.0),
    ],
)
def test_config_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ARConfig(**kwargs)  # type: ignore[arg-type]


def test_high_order_batch_has_no_nan() -> None:
    """Regression: an order-11 task near the unit circle once gave r(0) ≤ 0 and a NaN series."""
    cfg = ARConfig(p_min=1, p_max=12, rho_min=0.2, rho_max=0.95)
    b = sample_ar_batch(cfg, 64, 257, rng=[0, 26679])
    assert np.isfinite(b.x).all()
    assert (b.noise_var > 0).all()
