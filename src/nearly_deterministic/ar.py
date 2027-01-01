"""Synthetic stationary AR(p) processes with controllable order and pole radius.

A task is an AR(p) process

    x(n) = -Σ_{k=1}^{p} a(k) x(n-k) + v(n),      v(n) ~ N(0, σ_v²) i.i.d.,

with coefficients in the Hayes convention (see :mod:`nearly_deterministic.levinson`).
Each sequence in a batch draws its own order and poles, which is exactly the
*in-context* setting: a predictor must infer the dynamics from the prefix alone.

Coefficients are sampled through their poles, so the pole radius ρ — the knob
that sets spectral peakiness and conditioning — is controlled directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import lfilter

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

__all__ = [
    "ARBatch",
    "ARConfig",
    "ar_autocovariance",
    "batch_autocovariance",
    "sample_ar_batch",
    "sample_ar_coefficients",
    "sample_tail_batch",
]


@dataclass(frozen=True)
class ARConfig:
    """Distribution over AR(p) tasks.

    Attributes
    ----------
    p_min, p_max:
        Orders are drawn uniformly from ``{p_min, ..., p_max}``.
    rho_min, rho_max:
        Pole radii are drawn uniformly from ``[rho_min, rho_max]``; ``rho_max < 1``
        guarantees stationarity.
    noise_var:
        Innovation variance σ_v² *before* normalisation.
    normalize:
        ``"variance"`` rescales each task's innovation so that the stationary
        process has unit variance (then σ_v² = 1 / r_raw(0) differs per task);
        ``"none"`` keeps ``noise_var`` for every task.  Unit variance keeps the
        input scale fixed for neural predictors, while η remains comparable
        because it is normalised by each task's own σ_v².
    """

    p_min: int = 1
    p_max: int = 8
    rho_min: float = 0.2
    rho_max: float = 0.95
    noise_var: float = 1.0
    normalize: Literal["variance", "none"] = "variance"

    def __post_init__(self) -> None:
        if not 1 <= self.p_min <= self.p_max:
            raise ValueError("require 1 <= p_min <= p_max")
        if not 0.0 <= self.rho_min <= self.rho_max < 1.0:
            raise ValueError("require 0 <= rho_min <= rho_max < 1")
        if self.noise_var <= 0:
            raise ValueError("noise_var must be positive")


@dataclass(frozen=True)
class ARBatch:
    """A batch of independent AR sequences together with their ground truth.

    Attributes
    ----------
    x:
        Observations, shape ``(B, T)``.
    v:
        Innovations that generated ``x``, shape ``(B, T)``; ``v[:, n]`` is the
        oracle one-step prediction error at time ``n``.
    a:
        True prediction-error filters zero-padded to ``p_max + 1``, shape ``(B, p_max + 1)``.
    order:
        True orders, shape ``(B,)``.
    noise_var:
        True innovation variances σ_v², shape ``(B,)``; equal to the minimum
        achievable one-step MSE ε_p.
    poles:
        Poles of 1/A(z) zero-padded to ``p_max`` (padding is ``0``), shape ``(B, p_max)``.
    """

    x: FloatArray
    v: FloatArray
    a: FloatArray
    order: IntArray
    noise_var: FloatArray
    poles: NDArray[np.complex128]

    @property
    def batch_size(self) -> int:
        return int(self.x.shape[0])

    @property
    def length(self) -> int:
        return int(self.x.shape[1])


def sample_ar_coefficients(
    rng: np.random.Generator, order: int, rho_min: float, rho_max: float
) -> tuple[FloatArray, NDArray[np.complex128]]:
    """Draw one stable real AR(``order``) filter via its poles.

    Poles come in complex-conjugate pairs with radius ~ U[ρ_min, ρ_max] and angle
    ~ U(0, π); for odd orders one extra real pole with |pole| ~ U[ρ_min, ρ_max]
    and random sign.  Returns ``(a, poles)`` with ``a = [1, a(1..p)]``.
    """
    poles: list[complex] = []
    for _ in range(order // 2):
        radius = rng.uniform(rho_min, rho_max)
        theta = rng.uniform(0.0, np.pi)
        z = radius * np.exp(1j * theta)
        poles.extend([z, np.conj(z)])
    if order % 2 == 1:
        radius = rng.uniform(rho_min, rho_max)
        poles.append(complex(radius * rng.choice([-1.0, 1.0])))
    p_arr = np.asarray(poles, dtype=np.complex128)
    a = np.real(np.poly(p_arr)) if order > 0 else np.ones(1)
    return a.astype(np.float64), p_arr


def ar_autocovariance(a: ArrayLike, noise_var: float, max_lag: int) -> FloatArray:
    """Exact autocovariance r(0..max_lag) of a stationary AR process.

    Solves the (linear in r) Yule-Walker system for r(0..p) and then extends
    with the recursion r(k) = -Σ_j a(j) r(k-j) for k > p.
    """
    a = np.asarray(a, dtype=np.float64)
    p = a.size - 1
    # Equations k = 0..p:  Σ_{j=0}^{p} a(j) r(|k-j|) = σ² δ(k)
    M = np.zeros((p + 1, p + 1))
    for k in range(p + 1):
        for j in range(p + 1):
            M[k, abs(k - j)] += a[j]
    rhs = np.zeros(p + 1)
    rhs[0] = noise_var
    r_head = np.linalg.solve(M, rhs)
    r = np.zeros(max(max_lag, p) + 1)
    r[: p + 1] = r_head
    for k in range(p + 1, r.size):  # k - p - 1 >= 0, so the slice is r(k-1), ..., r(k-p)
        r[k] = -np.dot(a[1:], r[k - 1 : k - p - 1 : -1])
    return r[: max_lag + 1]


def batch_autocovariance(batch: ARBatch, max_lag: int) -> FloatArray:
    """Exact autocovariances r(0..max_lag) of every task, shape ``(B, max_lag + 1)``."""
    return np.stack(
        [
            ar_autocovariance(batch.a[b, : batch.order[b] + 1], float(batch.noise_var[b]), max_lag)
            for b in range(batch.batch_size)
        ]
    )


def _burn_in(rho_max: float, tol: float = 1e-8) -> int:
    """Samples needed for the slowest mode's transient to decay below ``tol``."""
    if rho_max <= 0.0:
        return 0
    return int(np.ceil(np.log(tol) / np.log(rho_max)))


def sample_ar_batch(
    config: ARConfig,
    batch_size: int,
    length: int,
    rng: np.random.Generator | int | Sequence[int] | None = None,
) -> ARBatch:
    """Simulate ``batch_size`` independent stationary AR sequences of ``length`` samples.

    Each sequence draws its own order and poles from ``config``.  A burn-in long
    enough for the slowest admissible pole (|ρ|^burn < 1e-8) is discarded so the
    returned samples are stationary to numerical precision.
    """
    rng = np.random.default_rng(rng)
    P = config.p_max
    burn = _burn_in(config.rho_max)

    x = np.empty((batch_size, length))
    v = np.empty((batch_size, length))
    a_pad = np.zeros((batch_size, P + 1))
    poles_pad = np.zeros((batch_size, P), dtype=np.complex128)
    orders = rng.integers(config.p_min, config.p_max + 1, size=batch_size)
    noise_var = np.empty(batch_size)

    for b in range(batch_size):
        p = int(orders[b])
        while True:
            a, poles = sample_ar_coefficients(rng, p, config.rho_min, config.rho_max)
            if config.normalize == "variance":
                r0_unit = ar_autocovariance(a, 1.0, 0)[0]
                s2 = 1.0 / r0_unit
            else:
                s2 = config.noise_var
            # For high orders with poles near the unit circle the Yule-Walker solve for r(0) can
            # lose all precision and return r(0) ≤ 0 (about once in 10^5 tasks at p ≤ 12). Draw
            # that task again; every other task, and so every earlier data stream, is unchanged.
            if np.isfinite(s2) and s2 > 0:
                break
        w = rng.standard_normal(burn + length) * np.sqrt(s2)
        y = lfilter([1.0], a, w)
        x[b] = y[burn:]
        v[b] = w[burn:]
        a_pad[b, : p + 1] = a
        poles_pad[b, :p] = poles
        noise_var[b] = s2

    return ARBatch(
        x=x, v=v, a=a_pad, order=orders.astype(np.int64), noise_var=noise_var, poles=poles_pad
    )


def _screen_tasks(
    config: ARConfig, n: int, rng: np.random.Generator
) -> tuple[IntArray, FloatArray, NDArray[np.complex128], FloatArray]:
    """Draw ``n`` tasks of the prior without simulating them: orders, filters, poles, σ² at unit
    signal variance.  Vectorised version of ``sample_ar_coefficients`` (same distribution, other
    random stream); σ² = Π(1 − κ_j²) from the Levinson step-down recursion."""
    P = config.p_max
    orders = rng.integers(config.p_min, P + 1, size=n)
    pairs = P // 2
    rad = rng.uniform(config.rho_min, config.rho_max, size=(n, pairs))
    ang = rng.uniform(0.0, np.pi, size=(n, pairs))
    real = rng.uniform(config.rho_min, config.rho_max, size=n) * rng.choice([-1.0, 1.0], size=n)
    a = np.zeros((n, P + 1))
    a[:, 0] = 1.0
    poles = np.zeros((n, P), dtype=np.complex128)
    for i in range(pairs):
        on = orders // 2 > i
        c1 = np.where(on, -2.0 * rad[:, i] * np.cos(ang[:, i]), 0.0)
        c2 = np.where(on, rad[:, i] ** 2, 0.0)
        new = a.copy()
        new[:, 1:] += c1[:, None] * a[:, :-1]
        new[:, 2:] += c2[:, None] * a[:, :-2]
        a = new
        z = rad[:, i] * np.exp(1j * ang[:, i])
        poles[:, 2 * i] = np.where(on, z, 0.0)
        poles[:, 2 * i + 1] = np.where(on, np.conj(z), 0.0)
    odd = orders % 2 == 1
    new = a.copy()
    new[:, 1:] -= np.where(odd, real, 0.0)[:, None] * a[:, :-1]
    a = new
    rows = np.flatnonzero(odd)
    poles[rows, orders[rows] - 1] = real[rows]
    s2 = np.ones(n)
    cur = a[:, 1:].copy()
    with np.errstate(all="ignore"):
        for m in range(P, 0, -1):
            k = cur[:, m - 1].copy()
            s2 *= 1.0 - k**2
            if m > 1:
                cur = (cur[:, : m - 1] - k[:, None] * cur[:, m - 2 :: -1]) / (1.0 - k**2)[:, None]
    return orders.astype(np.int64), a, poles, s2


def sample_tail_batch(
    config: ARConfig,
    batch_size: int,
    length: int,
    s2_max: float,
    rng: np.random.Generator | int | Sequence[int] | None = None,
) -> ARBatch:
    """Like :func:`sample_ar_batch`, conditioned on innovation variance below ``s2_max`` (unit
    signal variance): the nearly deterministic tasks of the prior, 1.7 % of it for ``1e-3``."""
    if config.normalize != "variance":
        raise ValueError("sample_tail_batch needs unit-variance normalisation")
    rng = np.random.default_rng(rng)
    parts: list[tuple[IntArray, FloatArray, NDArray[np.complex128], FloatArray]] = []
    have = 0
    for _ in range(10_000):
        orders, a, poles, s2 = _screen_tasks(config, 2048, rng)
        ok = np.isfinite(s2) & (s2 > 1e-12) & (s2 < s2_max)
        parts.append((orders[ok], a[ok], poles[ok], s2[ok]))
        have += int(ok.sum())
        if have >= batch_size:
            break
    else:
        raise RuntimeError(f"no tasks with innovation variance below {s2_max}")
    orders, a, poles, s2 = (np.concatenate(z)[:batch_size] for z in zip(*parts, strict=True))
    burn = _burn_in(config.rho_max)
    w = rng.standard_normal((batch_size, burn + length)) * np.sqrt(s2)[:, None]
    y = np.stack([lfilter([1.0], a[b, : orders[b] + 1], w[b]) for b in range(batch_size)])
    return ARBatch(x=y[:, burn:], v=w[:, burn:], a=a, order=orders, noise_var=s2, poles=poles)
