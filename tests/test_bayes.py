"""Checks of the Bayes-optimal predictor: exact likelihood and agreement with grid quadrature."""

from __future__ import annotations

import numpy as np
from scipy.linalg import toeplitz
from scipy.stats import multivariate_normal

from nearly_deterministic import sample_ar_batch
from nearly_deterministic.ar import ARConfig, ar_autocovariance
from nearly_deterministic.bayes import (
    Param,
    Prior,
    _log_logistic,
    autocorrelation_and_noise,
    bayes_predict,
    coefficients,
    log_likelihood,
)


def test_coefficients_match_poles() -> None:
    prior = Prior()
    u = np.array([[0.3, -1.2, 2.0, 0.4, -0.7]])  # two pairs and a real pole
    a = coefficients(u, 2, -1, prior)[0]
    sig = 1.0 / (1.0 + np.exp(-u[0]))
    span = prior.rho_max - prior.rho_min
    poles = []
    for i in range(2):
        z = (prior.rho_min + span * sig[2 * i + 1]) * np.exp(1j * np.pi * sig[2 * i])
        poles += [z, np.conj(z)]
    poles.append(-(prior.rho_min + span * sig[4]))
    np.testing.assert_allclose(a, np.real(np.poly(poles)), atol=1e-12)


def test_exact_stationary_likelihood() -> None:
    rng = np.random.default_rng(0)
    z1, z2, z3 = 0.8 * np.exp(0.7j), 0.5 * np.exp(2.1j), 0.9 * np.exp(0.2j)
    cases = [
        ([0.7], 9),
        ([z1, np.conj(z1), -0.6], 12),
        ([z1, np.conj(z1), z2, np.conj(z2), z3, np.conj(z3)], 15),
        ([z1, np.conj(z1), z2, np.conj(z2), -0.6], 4),  # context shorter than the order
    ]
    for poles, n in cases:
        a = np.real(np.poly(poles))
        _rho, s2 = autocorrelation_and_noise(a[None, :])
        r = ar_autocovariance(a, float(s2[0]), n)
        assert abs(r[0] - 1.0) < 1e-10
        x = rng.multivariate_normal(np.zeros(n), toeplitz(r[:n]))
        ref = multivariate_normal(np.zeros(n), toeplitz(r[:n])).logpdf(x)
        got = log_likelihood(x, a[None, :])[0]
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-8)


def _grid_reference(x: np.ndarray, floor: float = 1e-3) -> tuple[dict[str, float], float]:
    """Brute-force posterior predictive for the prior p ∈ {1, 2} by midpoint quadrature."""
    prior = Prior(p_min=1, p_max=2)
    span = prior.rho_max - prior.rho_min
    n_r, n_th = 4000, 900
    r1 = prior.rho_min + span * (np.arange(n_r) + 0.5) / n_r
    groups = []
    for sign in (1, -1):
        groups.append((np.log(0.25), np.stack([np.ones(n_r), -sign * r1], 1)))
    th = np.pi * (np.arange(n_th) + 0.5) / n_th
    rr = prior.rho_min + span * (np.arange(500) + 0.5) / 500
    tt, rg = np.meshgrid(th, rr, indexing="ij")
    tt, rg = tt.ravel(), rg.ravel()
    groups.append((np.log(0.5), np.stack([np.ones(tt.size), -2 * rg * np.cos(tt), rg**2], 1)))
    log_terms, moments = [], []
    for log_pw, a in groups:
        ll = np.concatenate(
            [log_likelihood(x, a[i : i + 50_000]) for i in range(0, len(a), 50_000)]
        )
        _, s2 = autocorrelation_and_noise(a)
        pred = -(a[:, 1:] @ x[::-1][: a.shape[1] - 1])
        g, gf = 1 / s2, 1 / np.maximum(s2, floor)
        mx = ll.max()
        w = np.exp(ll - mx)
        log_terms.append(log_pw + mx + np.log(w.mean()))
        wn = w / w.sum()
        moments.append(np.array([wn @ pred, wn @ (g * pred), wn @ g, wn @ (gf * pred), wn @ gf]))
    lt = np.array(log_terms)
    post = np.exp(lt - lt.max())
    post /= post.sum()
    m = post @ np.stack(moments)
    preds = {"mse": m[0], "eta": m[1] / m[2], "etaf": m[3] / m[4]}
    return preds, float(lt.max() + np.log(np.exp(lt - lt.max()).sum()))


def test_matches_quadrature() -> None:
    cfg = ARConfig(p_min=1, p_max=2)
    batch = sample_ar_batch(cfg, 6, 49, rng=3)
    rng = np.random.default_rng(1)
    for b, n in zip(range(6), (8, 16, 24, 32, 40, 48), strict=True):
        x = batch.x[b, :n]
        ref, ref_ev = _grid_reference(x)
        got = bayes_predict(x, Prior(p_min=1, p_max=2), rng)
        scale = np.sqrt(batch.noise_var[b])
        for key in ("mse", "eta", "etaf"):
            assert abs(got.pred[key] - ref[key]) < 0.02 * scale, (
                b,
                n,
                key,
                got.pred[key],
                ref[key],
            )
        assert abs(got.log_evidence - ref_ev) < 0.03, (b, n, got.log_evidence, ref_ev)


def test_sorted_prior_density_is_change_of_variables() -> None:
    """Sorted angles: log prior(u) = log(k!/π^k) + log|∂θ/∂u_θ| + the radii's logistic terms."""
    prior = Prior()
    par = Param(7, -1, prior, sorted_angles=True)  # three pairs and a real pole
    rng = np.random.default_rng(4)
    for u in rng.normal(scale=1.5, size=(5, par.d)):
        h = 1e-6
        idx = list(range(0, 2 * par.k, 2))
        jac = np.zeros((par.k, par.k))
        for j, c in enumerate(idx):
            up, um = u.copy(), u.copy()
            up[c] += h
            um[c] -= h
            jac[:, j] = (par.theta(up[None])[0] - par.theta(um[None])[0]) / (2 * h)
        th = par.theta(u[None])[0]
        assert np.all(np.diff(th) > 0) and th[0] > 0 and th[-1] < np.pi
        radii = sum(_log_logistic(u[[1, 3, 5, 6]]))
        ref = np.log(6.0) - 3 * np.log(np.pi) + np.log(abs(np.linalg.det(jac))) + radii
        np.testing.assert_allclose(par.log_prior(u[None])[0], ref, atol=1e-6)


def test_sorted_and_symmetric_samplers_agree() -> None:
    """Two parameterisations of one integral: predictions agree up to Monte Carlo error.

    Orders up to 6 (up to three pairs, so the k! constant is exercised): for orders 7-8 with
    weakly identified pole pairs both samplers have small effective sample sizes."""
    prior = Prior(p_max=6)
    batch = sample_ar_batch(ARConfig(p_max=6), 40, 129, rng=21)
    for b, n in ((0, 32), (5, 128), (9, 64), (17, 128)):
        x = batch.x[b, :n]
        sym = bayes_predict(x, prior, np.random.default_rng(1))
        srt = bayes_predict(x, prior, np.random.default_rng(2), sorted_angles=True)
        scale = np.sqrt(batch.noise_var[b])
        for key in ("mse", "eta", "etaf"):
            assert abs(sym.pred[key] - srt.pred[key]) < 0.05 * scale, (
                b,
                n,
                key,
                sym.pred,
                srt.pred,
            )
        # a wrong labelling constant would shift the evidence by log 2! or log 3! (≥ 0.69 nats)
        assert abs(sym.log_evidence - srt.log_evidence) < 0.45, (
            b,
            n,
            sym.log_evidence,
            srt.log_evidence,
        )
