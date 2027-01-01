import numpy as np
import pytest

from nearly_deterministic import (
    ESTIMATORS,
    ARConfig,
    autocorrelation,
    burg,
    is_minimum_phase,
    least_squares,
    predict_next,
    sample_ar_batch,
    step_down,
    yule_walker,
)


def test_autocorrelation_matches_direct_sum() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 50))
    r = autocorrelation(x, 5)
    for b in range(3):
        full = np.correlate(x[b], x[b], mode="full")[49:] / 50
        np.testing.assert_allclose(r[b], full[:6])
    np.testing.assert_allclose(autocorrelation(x[:, :3], 6)[:, 3:], 0.0)


@pytest.mark.parametrize("name", list(ESTIMATORS))
def test_consistency_on_long_sequences(name: str) -> None:
    b = sample_ar_batch(ARConfig(p_min=4, p_max=4, rho_max=0.7), 8, 20_000, rng=1)
    a_hat = ESTIMATORS[name](b.x, 4)
    np.testing.assert_allclose(a_hat, b.a, atol=0.04)


@pytest.mark.parametrize("estimator", [yule_walker, burg])
def test_stability_guarantee_on_short_noisy_prefixes(estimator) -> None:  # type: ignore[no-untyped-def]
    b = sample_ar_batch(ARConfig(rho_max=0.99), 500, 12, rng=2)
    assert is_minimum_phase(estimator(b.x, 8)).all()


def test_burg_reflections_are_bounded() -> None:
    b = sample_ar_batch(ARConfig(), 200, 40, rng=3)
    assert np.all(np.abs(step_down(burg(b.x, 8))) <= 1.0)


def test_least_squares_matches_lstsq() -> None:
    rng = np.random.default_rng(4)
    x = rng.standard_normal(60)
    p = 3
    X = np.column_stack([x[p - k : len(x) - k] for k in range(1, p + 1)])
    phi, *_ = np.linalg.lstsq(X, x[p:], rcond=None)
    np.testing.assert_allclose(least_squares(x, p)[0], np.r_[1.0, -phi], atol=1e-10)


def test_estimators_handle_orders_beyond_the_prefix() -> None:
    x = np.random.default_rng(5).standard_normal((4, 3))
    for est in ESTIMATORS.values():
        a = est(x, 8)
        assert a.shape == (4, 9) and np.all(np.isfinite(a))
        np.testing.assert_allclose(a[:, 3:], 0.0)  # at most n - 1 = 2 coefficients


def test_predict_next() -> None:
    x = np.array([[1.0, 2.0, 3.0, 4.0]])
    a = np.array([[1.0, -0.5, 0.25]])
    assert predict_next(x, a)[0] == pytest.approx(0.5 * 4.0 - 0.25 * 3.0)
    # Prefix shorter than the filter: missing past samples count as zero.
    assert predict_next(x[:, :1], a)[0] == pytest.approx(0.5 * 1.0)
    assert predict_next(x[:, :0], a)[0] == 0.0


def test_burg_order_selected_finds_the_order() -> None:
    from nearly_deterministic.estimators import MAX_ORDER, burg_iterates, burg_order_selected

    b = sample_ar_batch(ARConfig(p_min=3, p_max=3), 50, 512, rng=2)
    a, k = burg_order_selected(b.x, "mdl")
    its = burg_iterates(b.x, MAX_ORDER)
    np.testing.assert_allclose(a, its[k, np.arange(50)])
    assert a.shape == (50, MAX_ORDER + 1)
    assert np.median(k) <= 3 and (k > 3).mean() < 0.2
