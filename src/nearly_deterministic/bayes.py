"""Bayes-optimal one-step prediction under the training prior of the AR tasks.

The prior is the one :func:`nearly_deterministic.ar.sample_ar_batch` samples from:

* order p uniform on {p_min, …, p_max};
* p // 2 complex-conjugate pole pairs, radius ~ U[ρ_min, ρ_max], angle ~ U(0, π);
* for odd p one real pole, |pole| ~ U[ρ_min, ρ_max] with a random sign;
* the innovation variance σ² set so that the stationary series has unit variance.

For a context x(0…n−1) the posterior predictive mean is

    E[x(n) | x] = Σ_m P(m | x) E[−Σ_j a_j x(n−j) | x, m],

where m runs over the orders (and, for odd orders, the sign of the real pole).  The predictor that
minimises a *weighted* squared error E[g(task) (x(n) − f)²] is E[g x(n) | x] / E[g | x]; with
g = 1/σ² this is the Bayes predictor for the excess-risk metric η, and with g = 1/max(σ², floor)
it is the minimiser of the η-loss the GPTs were trained on.

Each sub-posterior is integrated by adaptive importance sampling in an unconstrained space,
r = ρ_min + (ρ_max − ρ_min)·σ(u_r), θ = π·σ(u_θ), where the uniform prior is a product of
standard logistic densities.  The first proposal is a Laplace approximation found by damped
Newton steps from Burg's fit; later proposals are refitted to the weighted samples.  Every
proposal is a multivariate t, symmetrised over relabellings of the pole pairs (the posterior has
one mode per labelling) and mixed with the prior.  All samples are pooled with the balance
heuristic.  The likelihood is the exact stationary Gaussian likelihood of the whole context.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular
from scipy.special import gammaln, logsumexp

from .estimators import burg

FloatArray = NDArray[np.float64]

LOGISTIC_VAR = math.pi**2 / 3.0
MOMENTS = ("pred", "g_pred", "g", "gf_pred", "gf")


@dataclass(frozen=True)
class Prior:
    p_min: int = 1
    p_max: int = 8
    rho_min: float = 0.2
    rho_max: float = 0.95


@dataclass(frozen=True)
class Sampler:
    stages: tuple[int, ...] = (2000, 2000, 2000)
    defensive: float = 0.15
    df: float = 5.0
    inflate: float = 1.3
    newton_steps: int = 12
    fd_step: float = 1e-3
    # optional: keep adding stages of stages[-1] samples while a sub-posterior's ESS is below
    # min_ess, up to max_stages in all (0 = off: exactly the stages above)
    min_ess: float = 0.0
    max_stages: int = 10


@dataclass
class SubPosterior:
    log_z: float  # log evidence of one (order, sign) model
    moments: dict[str, float]  # posterior expectations of MOMENTS
    ess: float


@dataclass
class Prediction:
    pred: dict[str, float]  # "mse", "eta", "etaf"
    order_posterior: FloatArray  # P(p | x) for p = p_min … p_max
    log_evidence: float
    ess_min: float  # smallest ESS among sub-posteriors with ≥ 1 % of the posterior mass


# ----------------------------------------------------------------------------- parameterisation


def _sig(u: FloatArray) -> FloatArray:
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * u)))


def _log_logistic(u: FloatArray) -> FloatArray:
    """Log density of the standard logistic distribution, elementwise (stable)."""
    au = np.abs(u)
    return np.asarray(-au - 2.0 * np.log1p(np.exp(-au)))


class Param:
    """Unconstrained coordinates u ↔ poles of one (order p, real-pole sign) model.

    Row layout: (u_θ, u_r) for each of the k = p // 2 pole pairs, then u_r of the real pole when
    sign ≠ 0.  Radii are r = ρ_min + (ρ_max − ρ_min)·σ(u_r).  Angles are either θ_i = π·σ(u_θi)
    ("symmetric": the posterior has k! copies, one per labelling of the pairs) or the sorted
    θ_1 < … < θ_k built by stick-breaking, θ_i = θ_{i−1} + (π − θ_{i−1})·σ(u_θi) ("sorted":
    one copy; the order statistics of k uniform angles have density k!/π^k).  Both give the same
    integral; the symmetric form samples more efficiently (the stick-breaking map bends the
    posterior near pairs of similar angle), so it is the default, and the sorted form is for
    models with many pairs, where summing over k! labellings is too slow.
    """

    def __init__(self, p: int, sign: int, prior: Prior, sorted_angles: bool = False):
        self.p, self.sign, self.prior = p, sign, prior
        self.k = p // 2
        self.d = 2 * self.k + (1 if sign != 0 else 0)
        self.sorted = sorted_angles and self.k > 1
        self.span = prior.rho_max - prior.rho_min
        self.perms = [np.arange(self.d)] if self.sorted else _perm_indices(self.k, self.d)
        self.log_labellings = 0.0 if self.sorted else math.lgamma(self.k + 1)

    def theta(self, u: FloatArray) -> FloatArray:
        w = u[:, 0 : 2 * self.k : 2]
        if not self.sorted:
            return np.pi * _sig(w)
        th = np.empty_like(w)
        prev: FloatArray = np.zeros(len(u))
        for i in range(self.k):
            prev = prev + (np.pi - prev) * _sig(w[:, i])
            th[:, i] = prev
        return th

    def coefficients(self, u: FloatArray) -> FloatArray:
        """Prediction-error filters [1, a_1 … a_p] for parameter rows u, shape (S, d)."""
        s = u.shape[0]
        th = self.theta(u)
        a = np.ones((s, 1))
        for i in range(self.k):
            r = self.prior.rho_min + self.span * _sig(u[:, 2 * i + 1])
            f1, f2 = -2.0 * r * np.cos(th[:, i]), r * r
            w = a.shape[1]
            new = np.zeros((s, w + 2))
            new[:, :w] += a
            new[:, 1 : w + 1] += a * f1[:, None]
            new[:, 2 : w + 2] += a * f2[:, None]
            a = new
        if self.sign != 0:
            rho = self.sign * (self.prior.rho_min + self.span * _sig(u[:, 2 * self.k]))
            w = a.shape[1]
            new = np.zeros((s, w + 1))
            new[:, :w] += a
            new[:, 1:] -= a * rho[:, None]
            a = new
        return a

    def log_prior(self, u: FloatArray) -> FloatArray:
        lp = _log_logistic(u[:, 1 : 2 * self.k : 2]).sum(1)
        if self.sign != 0:
            lp = lp + _log_logistic(u[:, 2 * self.k])
        w = u[:, 0 : 2 * self.k : 2]
        if not self.sorted:
            return np.asarray(lp + _log_logistic(w).sum(1))
        lp = lp + math.lgamma(self.k + 1) - self.k * math.log(np.pi)
        prev: FloatArray = np.zeros(len(u))
        for i in range(self.k):
            lp = lp + np.log(np.pi - prev) + _log_logistic(w[:, i])
            prev = prev + (np.pi - prev) * _sig(w[:, i])
        return np.asarray(lp)

    def canonical(self, u: FloatArray) -> FloatArray:
        return u if self.sorted else _canonical(u, self.k)

    def from_poles(self, pairs: list[tuple[float, float]], real: float | None) -> FloatArray:
        """u for pole pairs (θ, r) (any order) and the real pole's value (None if sign = 0)."""
        eps = 2e-3

        def logit(v: float) -> float:
            v = min(max(v, eps), 1 - eps)
            return math.log(v / (1 - v))

        u: list[float] = []
        prev = 0.0
        for th, r in sorted(pairs)[: self.k]:
            if self.sorted:
                f = min(max((th - prev) / (np.pi - prev), eps), 1 - eps)
                u.append(logit(f))
                prev = prev + (np.pi - prev) * f
            else:
                u.append(logit(th / np.pi))
            u.append(logit((r - self.prior.rho_min) / self.span))
        if self.sign != 0:
            u.append(
                logit((abs(real if real is not None else 0.5) - self.prior.rho_min) / self.span)
            )
        return np.asarray(u, dtype=np.float64)

    def to_poles(self, u: FloatArray) -> tuple[list[tuple[float, float]], float | None]:
        th = self.theta(u[None])[0]
        r = self.prior.rho_min + self.span * _sig(u[1 : 2 * self.k : 2])
        pairs = [(float(t), float(q)) for t, q in zip(th, r, strict=True)]
        real = None
        if self.sign != 0:
            real = self.sign * float(
                self.prior.rho_min + self.span * _sig(u[2 * self.k : 2 * self.k + 1])[0]
            )
        return pairs, real


def coefficients(u: FloatArray, k: int, sign: int, prior: Prior) -> FloatArray:
    """Filters for rows u of the symmetric parameterisation of order 2k + [sign ≠ 0]."""
    return Param(2 * k + (1 if sign != 0 else 0), sign, prior).coefficients(u)


def autocorrelation_and_noise(a: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Autocorrelation ρ(0…p) (ρ(0) = 1) and the innovation variance that gives unit variance,
    for each filter row (same linear system as :func:`nearly_deterministic.ar.ar_autocovariance`).
    Rows where the solve breaks down get σ² = NaN."""
    s, p1 = a.shape
    m = np.zeros((s, p1, p1))
    for k in range(p1):
        for j in range(p1):
            m[:, k, abs(k - j)] += a[:, j]
    rhs = np.zeros((s, p1, 1))
    rhs[:, 0, 0] = 1.0
    r = np.linalg.solve(m, rhs)[..., 0]
    r0 = r[:, 0]
    ok = np.isfinite(r0) & (r0 > 0)
    safe = np.where(ok, r0, 1.0)
    return r / safe[:, None], np.where(ok, 1.0 / safe, np.nan)


def log_likelihood(
    x: FloatArray, a: FloatArray, rho: FloatArray | None = None, s2: FloatArray | None = None
) -> FloatArray:
    """Exact log density of the stationary, unit-variance AR series x(0…n−1) under each filter."""
    if rho is None or s2 is None:
        rho, s2 = autocorrelation_and_noise(a)
    s, p1 = a.shape
    p, n = p1 - 1, x.size
    ll = np.zeros(s)
    # x(0…p−1): Levinson on ρ gives the order-t predictor of x(t) and its error variance
    coef = np.ones((s, 1))
    err = np.ones(s)
    for t in range(min(p, n)):
        if t > 0:
            acc = (coef * rho[:, t:0:-1]).sum(1)  # Σ_{j<t} coef_j ρ(t − j)
            kappa = -acc / err
            prev = coef
            coef = np.zeros((s, t + 1))
            coef[:, :t] = prev
            coef[:, 1:] += kappa[:, None] * prev[:, ::-1]
            err = err * (1.0 - kappa**2)
            mean = -(coef[:, 1:] @ x[t - 1 :: -1])
        else:
            mean = np.zeros(s)
        var = np.maximum(err, 1e-300)
        ll += -0.5 * (np.log(2 * np.pi * var) + (x[t] - mean) ** 2 / var)
    ok = np.isfinite(s2) & (s2 > 0)
    if n > p:
        lags = np.stack([x[p - j : n - j] for j in range(p + 1)], 1)  # (n − p, p + 1)
        res = lags @ a.T  # (n − p, S)
        v = np.where(ok, s2, 1.0)
        ll += -0.5 * ((n - p) * np.log(2 * np.pi * v) + (res**2).sum(0) / v)
    return np.where(ok & np.isfinite(ll), ll, -np.inf)


# ----------------------------------------------------------------------------- proposals


def _burg_poles(x: FloatArray, param: Param) -> tuple[list[tuple[float, float]], float | None]:
    """Burg's order-p poles as k pairs (θ, r) and, for odd p, a real pole of the model's sign."""
    p, k, sign = param.p, param.k, param.sign
    roots = np.roots(burg(x[None, :], p)[0]) if x.size > 1 else np.zeros(p)
    pairs = [(float(np.angle(z)), float(abs(z))) for z in roots if z.imag > 1e-9]
    real = sorted((float(z.real) for z in roots if abs(z.imag) <= 1e-9), key=abs, reverse=True)
    real_pole = sign * 0.5
    if sign != 0:
        same = [v for v in real if v * sign > 0]
        if same:
            real_pole = same[0]
            real.remove(real_pole)
        elif real:
            real_pole = sign * abs(real.pop(0))
    while len(pairs) < k and len(real) >= 2:
        r1, r2 = real.pop(0), real.pop(0)
        th = 0.05 if (r1 > 0 and r2 > 0) else (np.pi - 0.05 if (r1 < 0 and r2 < 0) else np.pi / 2)
        pairs.append((th, math.sqrt(abs(r1 * r2))))
    while len(pairs) < k:
        pairs.append((np.pi / 2, 0.5))
    return sorted(pairs[:k]), (real_pole if sign != 0 else None)


def _perm_indices(k: int, d: int) -> list[NDArray[np.intp]]:
    perms = itertools.permutations(range(k)) if k > 1 else [tuple(range(k))]
    rest = list(range(2 * k, d))
    return [
        np.array([2 * i + c for i in perm for c in (0, 1)] + rest, dtype=np.intp) for perm in perms
    ]


def _canonical(u: FloatArray, k: int) -> FloatArray:
    """Relabel the pole pairs in each row so that their angles increase."""
    if k < 2:
        return u
    blocks = u[:, : 2 * k].reshape(-1, k, 2)
    order = np.argsort(blocks[:, :, 0], axis=1)
    out = u.copy()
    out[:, : 2 * k] = np.take_along_axis(blocks, order[:, :, None], axis=1).reshape(-1, 2 * k)
    return out


def _t_logpdf(u: FloatArray, mu: FloatArray, chol: FloatArray, df: float) -> FloatArray:
    d = u.shape[1]
    z = solve_triangular(chol, (u - mu).T, lower=True)
    m = (z**2).sum(0)
    const = gammaln((df + d) / 2) - gammaln(df / 2) - 0.5 * d * math.log(df * math.pi)
    return np.asarray(const - np.log(np.diag(chol)).sum() - 0.5 * (df + d) * np.log1p(m / df))


class _Proposal:
    """(1 − λ)·Σ_c w_c·[multivariate t, symmetrised over pair labellings unless the angles are
    sorted] + λ·[independent standard logistic coordinates]."""

    def __init__(
        self,
        comps: list[tuple[FloatArray, FloatArray, float]],
        param: Param,
        lam: float,
        df: float,
    ):
        self.mus = [c[0] for c in comps]
        self.chols: list[FloatArray] = [
            np.asarray(np.linalg.cholesky(c[1]), dtype=np.float64) for c in comps
        ]
        w = np.array([c[2] for c in comps], dtype=np.float64)
        self.w = w / w.sum()
        self.lam, self.df = lam, df
        self.k = param.k if not param.sorted else 0  # pairs to relabel when sampling
        self.d = self.mus[0].size
        self.perms = param.perms

    def sample(self, rng: np.random.Generator, n: int) -> FloatArray:
        d, k = self.d, self.k
        n_prior = int(rng.binomial(n, self.lam))
        counts = rng.multinomial(n - n_prior, self.w)
        parts = []
        for mu, chol, m in zip(self.mus, self.chols, counts, strict=True):
            if m == 0:
                continue
            z = rng.standard_normal((m, d)) @ chol.T
            u = mu + z * np.sqrt(self.df / rng.chisquare(self.df, size=m))[:, None]
            if k > 1:
                blocks = u[:, : 2 * k].reshape(m, k, 2)
                perm = np.argsort(rng.random((m, k)), axis=1)
                u[:, : 2 * k] = np.take_along_axis(blocks, perm[:, :, None], axis=1).reshape(
                    m, 2 * k
                )
            parts.append(u)
        parts.append(rng.logistic(size=(n_prior, d)))
        return np.concatenate(parts)

    def logpdf(self, u: FloatArray) -> FloatArray:
        terms = []
        for mu, chol, w in zip(self.mus, self.chols, self.w, strict=True):
            lv = np.stack([_t_logpdf(u[:, idx], mu, chol, self.df) for idx in self.perms], 1)
            terms.append(math.log(w) + logsumexp(lv, axis=1) - math.log(len(self.perms)))
        log_sym = logsumexp(np.stack(terms, 1), axis=1)
        log_broad = _log_logistic(u).sum(1)
        return np.asarray(
            np.logaddexp(math.log1p(-self.lam) + log_sym, math.log(self.lam) + log_broad)
        )


def _clip_cov(neg_hess: FloatArray) -> FloatArray:
    """Covariance from a (possibly indefinite) negative Hessian, variances capped at the prior's."""
    lam, vec = np.linalg.eigh(0.5 * (neg_hess + neg_hess.T))
    lam = np.clip(lam, 1.0 / LOGISTIC_VAR, 1e10)
    return np.asarray((vec / lam) @ vec.T)


def _fd_points(u0: FloatArray, h: float) -> FloatArray:
    d = u0.size
    eye = np.eye(d) * h
    pts = [u0]
    for i in range(d):
        pts += [u0 + eye[i], u0 - eye[i]]
    for i in range(d):
        for j in range(i + 1, d):
            pts += [
                u0 + eye[i] + eye[j],
                u0 + eye[i] - eye[j],
                u0 - eye[i] + eye[j],
                u0 - eye[i] - eye[j],
            ]
    return np.stack(pts)


def _grad_hess(vals: FloatArray, d: int, h: float) -> tuple[FloatArray, FloatArray]:
    f0 = vals[0]
    fp, fm = vals[1 : 1 + 2 * d : 2], vals[2 : 2 + 2 * d : 2]
    g = (fp - fm) / (2 * h)
    hess = np.diag((fp + fm - 2 * f0) / h**2)
    idx = 1 + 2 * d
    for i in range(d):
        for j in range(i + 1, d):
            fpp, fpm, fmp, fmm = vals[idx : idx + 4]
            idx += 4
            hess[i, j] = hess[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    return g, hess


# ----------------------------------------------------------------------------- inference


def _log_post(x: FloatArray, u: FloatArray, param: Param) -> FloatArray:
    return log_likelihood(x, param.coefficients(u)) + param.log_prior(u)


@dataclass
class Mode:
    u: FloatArray
    cov: FloatArray
    lp: float  # log prior + log likelihood at u
    param: Param

    @property
    def log_mass(self) -> float:
        """Laplace estimate of the log evidence carried by this mode (one labelling)."""
        _sign, logdet = np.linalg.slogdet(2 * np.pi * self.cov)
        return float(self.lp + 0.5 * logdet)


def newton(x: FloatArray, u0: FloatArray, param: Param, sampler: Sampler) -> Mode:
    """Damped Newton ascent of the log posterior from u0, with a finite-difference Hessian."""
    d = u0.size
    u = u0.copy()
    h = sampler.fd_step
    alphas = np.array([1.0, 0.5, 0.25, 0.1, 0.0])
    cov = np.eye(d)
    lp = -np.inf
    for it in range(sampler.newton_steps + 1):
        vals = _log_post(x, _fd_points(u, h), param)
        lp = float(vals[0])
        if not np.isfinite(vals).all():
            break
        g, hess = _grad_hess(vals, d, h)
        cov = _clip_cov(-hess)
        if it == sampler.newton_steps:
            break
        step = cov @ g
        big = np.abs(step).max()
        if big > 3.0:
            step *= 3.0 / big
        cand = u + alphas[:, None] * step
        lv = _log_post(x, cand, param)
        best = int(np.argmax(np.where(np.isfinite(lv), lv, -np.inf)))
        if alphas[best] == 0.0 or lv[best] - lp < 1e-6:
            # converged (or no ascent possible): keep the Hessian computed at u
            break
        u = cand[best]
    return Mode(u, cov, lp, param)


_WEAK_R = 0.25  # an extra pole of this radius barely changes the fit
_WEAK_ANGLES = (np.pi / 6, np.pi / 2, 5 * np.pi / 6)


def _inits(
    x: FloatArray, param: Param, lower: dict[tuple[int, int], list[Mode]]
) -> list[FloatArray]:
    """Starting points: Burg's fit, and the modes of lower orders with a weak pole added."""
    p, sign = param.p, param.sign
    out = [param.from_poles(*_burg_poles(x, param))]
    if sign != 0:  # k pairs + real pole
        for m in lower.get((p - 1, 0), []):  # k pairs → add a weak real pole
            pairs, _ = m.param.to_poles(m.u)
            out.append(param.from_poles(pairs, sign * _WEAK_R))
        for m in lower.get((p - 2, sign), []):  # k − 1 pairs + real pole → add a weak pair
            pairs, real = m.param.to_poles(m.u)
            for th in _WEAK_ANGLES:
                out.append(param.from_poles([*pairs, (th, _WEAK_R)], real))
    else:  # k pairs
        for m in lower.get((p - 2, 0), []):
            pairs, _ = m.param.to_poles(m.u)
            for th in _WEAK_ANGLES:
                out.append(param.from_poles([*pairs, (th, _WEAK_R)], None))
        for s in (1, -1):
            for m in lower.get((p - 1, s), []):  # real pole → a pair hugging the real axis
                pairs, real = m.param.to_poles(m.u)
                assert real is not None
                th = 0.15 if real > 0 else np.pi - 0.15
                out.append(param.from_poles([*pairs, (th, abs(real))], None))
    return out


def find_modes(
    x: FloatArray,
    param: Param,
    sampler: Sampler,
    lower: dict[tuple[int, int], list[Mode]],
    keep: int = 3,
    window: float = 12.0,
) -> list[Mode]:
    """Distinct local modes (up to relabelling) within `window` nats of the best one."""
    found = [newton(x, u0, param, sampler) for u0 in _inits(x, param, lower)]
    found = [m for m in found if np.isfinite(m.lp)]
    found.sort(key=lambda m: -m.lp)
    modes: list[Mode] = []
    for m in found:
        if m.lp < found[0].lp - window:
            break
        uc = param.canonical(m.u[None])[0]
        if all(np.abs(uc - param.canonical(q.u[None])[0]).max() > 0.05 for q in modes):
            modes.append(m)
        if len(modes) == keep:
            break
    return modes


def sub_posterior(
    x: FloatArray,
    param: Param,
    modes: list[Mode],
    rng: np.random.Generator,
    sampler: Sampler | None = None,
    floor: float = 1e-3,
) -> SubPosterior:
    """Evidence and posterior moments of one (order, real-pole sign) model by pooled adaptive
    importance sampling, starting from a mixture over the given modes."""
    sampler = sampler or Sampler()
    infl = sampler.inflate**2
    lm = np.array([m.log_mass for m in modes])
    w_modes = np.maximum(np.exp(lm - lm.max()), 0.05)
    comps = [(m.u, m.cov * infl, float(w)) for m, w in zip(modes, w_modes, strict=True)]
    past = x[::-1][: param.p]
    props: list[_Proposal] = []
    us: list[FloatArray] = []
    lps: list[FloatArray] = []
    feats: list[FloatArray] = []
    sizes: list[int] = []
    log_w: FloatArray = np.zeros(0)
    t = -1
    while True:
        t += 1
        if t < len(sampler.stages):
            ns = sampler.stages[t]
        else:
            w_ = np.exp(log_w - log_w.max())
            ess_now = w_.sum() ** 2 / (w_**2).sum()
            if sampler.min_ess <= 0 or ess_now >= sampler.min_ess or t >= sampler.max_stages:
                break
            ns = sampler.stages[-1]
        if t > 0 and sampler.min_ess > 0:
            # mode discovery: a sample far heavier than its proposal density marks posterior
            # mass that no component covers; climb from it and add the mode it reaches
            w_ = np.exp(log_w - log_w.max())
            if w_.sum() ** 2 / (w_**2).sum() < sampler.min_ess:
                top = np.concatenate(us)[int(np.argmax(log_w))]
                m_new = newton(x, top, param, sampler)
                known = [param.canonical(c[0][None])[0] for c in comps]
                uc_new = param.canonical(m_new.u[None])[0]
                if np.isfinite(m_new.lp) and all(np.abs(uc_new - k).max() > 0.05 for k in known):
                    comps.append((m_new.u, m_new.cov * infl, max(c[2] for c in comps)))
        stage_comps = list(comps)
        if t > 0:
            w = np.exp(log_w - log_w.max())
            w /= w.sum()
            ess = 1.0 / (w**2).sum()
            uc = param.canonical(np.concatenate(us))
            mu = w @ uc
            if ess >= 2 * mu.size + 2:
                c = (uc - mu).T @ ((uc - mu) * w[:, None])
                cov = _clip_cov(np.linalg.inv(c + 1e-9 * np.eye(mu.size))) * infl
                stage_comps.append((mu, cov, float(sum(x_[2] for x_ in comps))))
        props.append(_Proposal(stage_comps, param, sampler.defensive, sampler.df))
        u = props[-1].sample(rng, ns)
        a = param.coefficients(u)
        rho, s2 = autocorrelation_and_noise(a)
        lp = log_likelihood(x, a, rho, s2) + param.log_prior(u)
        pred = -(a[:, 1:] @ past)
        s2c = np.where(np.isfinite(s2) & (s2 > 0), s2, 1.0)
        g, gf = 1.0 / s2c, 1.0 / np.maximum(s2c, floor)
        feats.append(np.stack([pred, g * pred, g, gf * pred, gf], 1))
        us.append(u)
        lps.append(lp)
        sizes.append(ns)
        uall = np.concatenate(us)
        n_tot = sum(sizes)
        log_q = logsumexp(
            np.stack(
                [math.log(m / n_tot) + q.logpdf(uall) for q, m in zip(props, sizes, strict=True)]
            ),
            axis=0,
        )
        log_w = np.concatenate(lps) - log_q
        log_w = np.where(np.isfinite(log_w), log_w, -np.inf)
    if not np.isfinite(log_w).any():
        return SubPosterior(-np.inf, dict.fromkeys(MOMENTS, 0.0), 0.0)
    mx = log_w.max()
    w = np.exp(log_w - mx)
    log_z = float(mx + math.log(w.mean()))
    wn = w / w.sum()
    mom = wn @ np.concatenate(feats)
    return SubPosterior(
        log_z, dict(zip(MOMENTS, map(float, mom), strict=True)), float(1.0 / (wn**2).sum())
    )


def bayes_predict(
    x: FloatArray,
    prior: Prior,
    rng: np.random.Generator,
    sampler: Sampler | None = None,
    floor: float = 1e-3,
    skip: float = 25.0,
    sorted_angles: bool = False,
) -> Prediction:
    """Posterior-predictive x(n) given the context x(0…n−1), for three losses (see module doc).

    Models whose Laplace evidence is more than `skip` nats below the best one carry less than
    e^−25 of the posterior mass; they keep their Laplace estimate and are not sampled."""
    sampler = sampler or Sampler()
    orders = range(prior.p_min, prior.p_max + 1)
    log_prior_order = -math.log(len(orders))
    keys = [(p, s) for p in orders for s in ((1, -1) if p % 2 else (0,))]
    params = {key: Param(key[0], key[1], prior, sorted_angles) for key in keys}
    modes: dict[tuple[int, int], list[Mode]] = {}
    laplace_ev: dict[tuple[int, int], float] = {}
    for p, s in keys:
        par = params[(p, s)]
        modes[(p, s)] = find_modes(x, par, sampler, modes)
        lm = [m.log_mass for m in modes[(p, s)]]
        laplace_ev[(p, s)] = (
            log_prior_order
            + (math.log(0.5) if s else 0.0)
            + par.log_labellings
            + float(logsumexp(lm))
            if lm
            else -np.inf
        )
    best = max(laplace_ev.values())
    entries: list[tuple[int, float, SubPosterior]] = []
    for p, s in keys:
        if not modes[(p, s)]:
            continue
        lw0 = log_prior_order + (math.log(0.5) if s else 0.0)
        if laplace_ev[(p, s)] < best - skip:
            m = modes[(p, s)][0]
            a = params[(p, s)].coefficients(m.u[None])
            _, s2 = autocorrelation_and_noise(a)
            pr = float(-(a[0, 1:] @ x[::-1][:p]))
            g, gf = 1.0 / s2[0], 1.0 / max(s2[0], floor)
            mom = dict(zip(MOMENTS, (pr, g * pr, g, gf * pr, gf), strict=True))
            entries.append(
                (p, laplace_ev[(p, s)], SubPosterior(laplace_ev[(p, s)] - lw0, mom, np.inf))
            )
            continue
        sub = sub_posterior(x, params[(p, s)], modes[(p, s)], rng, sampler, floor)
        entries.append((p, lw0 + sub.log_z, sub))
    lw = np.array([e[1] for e in entries])
    log_ev = float(logsumexp(lw))
    post = np.exp(lw - log_ev)
    mo = {
        key: float(sum(w * e[2].moments[key] for w, e in zip(post, entries, strict=True)))
        for key in MOMENTS
    }
    preds = {"mse": mo["pred"], "eta": mo["g_pred"] / mo["g"], "etaf": mo["gf_pred"] / mo["gf"]}
    order_post = np.zeros(len(orders))
    for w, (p, _, _) in zip(post, entries, strict=True):
        order_post[p - prior.p_min] += w
    ess = [e[2].ess for w, e in zip(post, entries, strict=True) if w >= 0.01]
    return Prediction(preds, order_post, log_ev, float(min(ess)) if ess else 0.0)
