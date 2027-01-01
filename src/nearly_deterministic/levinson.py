"""Levinson-Durbin recursion and lattice (reflection-coefficient) utilities.

Sign convention (Hayes, *Statistical Digital Signal Processing and Modeling*, 1996)
--------------------------------------------------------------------------------
An all-pole model of order ``p`` is described by the coefficient vector

    a = [1, a(1), ..., a(p)],     A(z) = 1 + Σ_{k=1}^{p} a(k) z^{-k},

so the one-step linear predictor is ``x̂(n) = -Σ_k a(k) x(n-k)``.  The order
update with reflection coefficient Γ_{j+1} is

    a_{j+1}(i) = a_j(i) + Γ_{j+1} a_j(j+1-i),        ε_{j+1} = ε_j (1 - Γ_{j+1}²).

All functions are vectorised over arbitrary leading (batch) dimensions; the
lag/order axis is always the last one.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

__all__ = [
    "LevinsonResult",
    "is_minimum_phase",
    "levinson_durbin",
    "step_down",
    "step_up",
]


class LevinsonResult(NamedTuple):
    """Output of :func:`levinson_durbin`.

    Attributes
    ----------
    a:
        Prediction-error filter of the final order, shape ``(..., p + 1)`` with
        ``a[..., 0] == 1``.
    reflection:
        Reflection coefficients Γ_1..Γ_p, shape ``(..., p)``.
    error:
        Minimum mean-square prediction errors ε_0..ε_p, shape ``(..., p + 1)``.
        ``ε_0 = r(0)`` and the sequence is non-increasing.
    a_all:
        Filters of every intermediate order, shape ``(..., p + 1, p + 1)``;
        row ``j`` holds the order-``j`` filter zero-padded to length ``p + 1``.
        Only populated when ``return_all=True``.
    """

    a: FloatArray
    reflection: FloatArray
    error: FloatArray
    a_all: FloatArray | None


def levinson_durbin(r: ArrayLike, order: int, *, return_all: bool = False) -> LevinsonResult:
    """Solve the Yule-Walker (autocorrelation normal) equations by Levinson-Durbin.

    Parameters
    ----------
    r:
        Autocorrelation sequence ``r(0), ..., r(L)`` with ``L >= order``; shape
        ``(..., L + 1)``.
    order:
        Model order ``p >= 0``.
    return_all:
        Also return the filters of all intermediate orders 0..p.

    Notes
    -----
    Cost is O(p²) per sequence versus O(p³) for a generic solver.  If a
    prediction error ε_j reaches zero (a perfectly predictable / degenerate
    sequence) the remaining reflection coefficients are set to zero, which keeps
    the recursion finite and the filter unchanged.
    """
    r = np.asarray(r, dtype=np.float64)
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    if r.shape[-1] < order + 1:
        raise ValueError(f"need at least order+1={order + 1} lags, got {r.shape[-1]}")

    batch = r.shape[:-1]
    a = np.zeros((*batch, order + 1))
    a[..., 0] = 1.0
    gamma = np.zeros((*batch, order))
    err = np.zeros((*batch, order + 1))
    err[..., 0] = r[..., 0]
    a_all = np.zeros((*batch, order + 1, order + 1)) if return_all else None
    if a_all is not None:
        a_all[..., 0, 0] = 1.0

    eps = r[..., 0].copy()
    for j in range(order):
        # γ_j = r(j+1) + Σ_{i=1}^{j} a_j(i) r(j+1-i)  =  Σ_{i=0}^{j} a_j(i) r(j+1-i)
        acc = np.einsum("...i,...i->...", a[..., : j + 1], r[..., j + 1 : 0 : -1])
        safe = eps > 0
        g = np.where(safe, -acc / np.where(safe, eps, 1.0), 0.0)
        a[..., : j + 2] = a[..., : j + 2] + g[..., None] * a[..., j + 1 :: -1][..., : j + 2]
        eps = eps * (1.0 - g**2)
        gamma[..., j] = g
        err[..., j + 1] = eps
        if a_all is not None:
            a_all[..., j + 1, :] = a

    return LevinsonResult(a=a, reflection=gamma, error=err, a_all=a_all)


def step_up(reflection: ArrayLike) -> FloatArray:
    """Reflection coefficients Γ_1..Γ_p → prediction-error filter ``[1, a(1..p)]``."""
    g = np.asarray(reflection, dtype=np.float64)
    p = g.shape[-1]
    a = np.zeros((*g.shape[:-1], p + 1))
    a[..., 0] = 1.0
    for j in range(p):
        a[..., : j + 2] = a[..., : j + 2] + g[..., j, None] * a[..., j + 1 :: -1][..., : j + 2]
    return a


def step_down(a: ArrayLike) -> FloatArray:
    """Prediction-error filter ``[1, a(1..p)]`` → reflection coefficients Γ_1..Γ_p.

    Inverse of :func:`step_up`.  Raises ``ValueError`` if some |Γ_j| == 1, in which
    case the inverse recursion is undefined (a root lies on the unit circle).
    """
    a = np.array(a, dtype=np.float64)  # copy: modified in place below
    if not np.allclose(a[..., 0], 1.0):
        raise ValueError("a[..., 0] must be 1 (monic prediction-error filter)")
    p = a.shape[-1] - 1
    g = np.zeros((*a.shape[:-1], p))
    for j in range(p, 0, -1):
        gj = a[..., j].copy()
        g[..., j - 1] = gj
        denom = 1.0 - gj**2
        if np.any(np.isclose(denom, 0.0)):
            raise ValueError("|Γ| = 1 encountered: filter has a root on the unit circle")
        # a_{j-1}(i) = (a_j(i) - Γ_j a_j(j-i)) / (1 - Γ_j²),  i = 0..j-1
        prev = (a[..., :j] - gj[..., None] * a[..., j:0:-1]) / denom[..., None]
        a[..., :j] = prev
        a[..., j] = 0.0
    return g


def is_minimum_phase(a: ArrayLike, *, tol: float = 0.0) -> NDArray[np.bool_]:
    """Schur-Cohn stability test: all roots of A(z) strictly inside the unit circle.

    Equivalent to |Γ_j| < 1 for every reflection coefficient obtained by
    :func:`step_down`.  ``tol`` tightens the test to |Γ_j| < 1 - tol.
    """
    a = np.asarray(a, dtype=np.float64)
    try:
        g = step_down(a)
    except ValueError:
        # At least one |Γ| hit 1 exactly: fall back to an explicit root check.
        flat = a.reshape(-1, a.shape[-1])
        ok = np.array([np.all(np.abs(np.roots(row)) < 1.0 - tol) for row in flat])
        return ok.reshape(a.shape[:-1])
    stable: NDArray[np.bool_] = np.asarray(np.all(np.abs(g) < 1.0 - tol, axis=-1), dtype=bool)
    return stable
