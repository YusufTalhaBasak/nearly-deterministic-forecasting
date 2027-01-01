import numpy as np
import pytest
from scipy.linalg import solve_toeplitz

from nearly_deterministic import (
    ar_autocovariance,
    is_minimum_phase,
    levinson_durbin,
    sample_ar_coefficients,
    step_down,
    step_up,
)


def _random_ar_autocov(
    rng: np.random.Generator, p: int, max_lag: int
) -> tuple[np.ndarray, np.ndarray]:
    a, _ = sample_ar_coefficients(rng, p, 0.1, 0.95)
    return a, ar_autocovariance(a, 1.0, max_lag)


@pytest.mark.parametrize("p", [1, 2, 5, 8, 12])
def test_matches_generic_toeplitz_solver(p: int) -> None:
    rng = np.random.default_rng(p)
    _, r = _random_ar_autocov(rng, p + 3, p)  # higher true order: generic Toeplitz system
    res = levinson_durbin(r, p)
    expected = np.r_[1.0, solve_toeplitz(r[:p], -r[1 : p + 1])]
    np.testing.assert_allclose(res.a, expected, rtol=1e-9, atol=1e-12)


def test_recovers_true_filter_and_innovation_variance() -> None:
    rng = np.random.default_rng(0)
    a, r = _random_ar_autocov(rng, 6, 6)
    res = levinson_durbin(r, 6)
    np.testing.assert_allclose(res.a, a, atol=1e-10)
    assert res.error[-1] == pytest.approx(1.0, rel=1e-9)  # ε_p = σ_v²


def test_overfitting_order_gives_zero_extra_reflections() -> None:
    rng = np.random.default_rng(1)
    _, r = _random_ar_autocov(rng, 3, 10)
    res = levinson_durbin(r, 10)
    np.testing.assert_allclose(res.reflection[3:], 0.0, atol=1e-10)
    np.testing.assert_allclose(res.error[3:], res.error[3], rtol=1e-10)


def test_batched_equals_loop_and_errors_are_monotone() -> None:
    rng = np.random.default_rng(2)
    R = np.stack([_random_ar_autocov(rng, 5, 7)[1] for _ in range(16)])
    batched = levinson_durbin(R, 7)
    for b in range(R.shape[0]):
        single = levinson_durbin(R[b], 7)
        np.testing.assert_allclose(batched.a[b], single.a)
        np.testing.assert_allclose(batched.reflection[b], single.reflection)
    assert np.all(np.diff(batched.error, axis=-1) <= 1e-12)
    assert np.all(np.abs(batched.reflection) < 1.0)


def test_return_all_contains_every_order() -> None:
    rng = np.random.default_rng(3)
    _, r = _random_ar_autocov(rng, 4, 6)
    full = levinson_durbin(r, 6, return_all=True)
    assert full.a_all is not None
    for j in range(7):
        np.testing.assert_allclose(full.a_all[j, : j + 1], levinson_durbin(r, j).a)
        np.testing.assert_allclose(full.a_all[j, j + 1 :], 0.0)


def test_step_up_step_down_roundtrip() -> None:
    rng = np.random.default_rng(4)
    g = rng.uniform(-0.99, 0.99, size=(32, 9))
    a = step_up(g)
    np.testing.assert_allclose(step_down(a), g, atol=1e-9)
    np.testing.assert_allclose(step_up(step_down(a)), a, atol=1e-9)


def test_reflection_coefficients_agree_with_step_down() -> None:
    rng = np.random.default_rng(5)
    a, r = _random_ar_autocov(rng, 7, 7)
    np.testing.assert_allclose(levinson_durbin(r, 7).reflection, step_down(a), atol=1e-9)


def test_schur_cohn_stability() -> None:
    rng = np.random.default_rng(6)
    stable = np.stack([sample_ar_coefficients(rng, 6, 0.1, 0.99)[0] for _ in range(20)])
    assert is_minimum_phase(stable).all()
    assert not is_minimum_phase(np.array([1.0, -2.0]))  # root at z = 2
    assert not is_minimum_phase(np.array([1.0, 0.0, -1.0]))  # roots on the unit circle


def test_degenerate_autocorrelation_stays_finite() -> None:
    res = levinson_durbin(np.zeros(5), 4)
    assert np.all(np.isfinite(res.a)) and np.all(np.isfinite(res.reflection))
    np.testing.assert_allclose(res.a, [1, 0, 0, 0, 0])


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        levinson_durbin(np.ones(3), 5)
    with pytest.raises(ValueError):
        levinson_durbin(np.ones(3), -1)
    with pytest.raises(ValueError):
        step_down(np.array([2.0, 0.5]))
