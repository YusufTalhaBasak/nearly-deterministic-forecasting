"""Burg's method with the order chosen by MDL on every context of the confirmation rounds.

The classical alternative to the filtered foundation model: many-step forecasts from the raw
context, orders up to 8 on synthetic tasks and up to 24 on recordings and ordinary data, contexts of
ordinary data centred.  Output: ``results/burg_mdl_confirm.npz``.

    PYTHONPATH=src python scripts/burg_on_confirm.py --windows real_windows.npz --series DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from foundation_confirm import SERIES, SYNTHETIC, make_sets
from foundation_horizon import run_forward
from nearly_deterministic.estimators import burg_iterates


def burg_mdl(x: np.ndarray, highest: int) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (first one 1) and order chosen by minimum description length."""
    fits = burg_iterates(x, highest)
    b, n = x.shape
    rows = n - highest
    power = np.empty((highest + 1, b))
    for k in range(highest + 1):
        e = np.zeros((b, rows))
        for j in range(k + 1):
            e += fits[k][:, j : j + 1] * x[:, highest - j : n - j]
        power[k] = (e**2).mean(1)
    penalty = np.arange(highest + 1)[:, None] * np.log(rows)
    order = np.argmin(rows * np.log(np.maximum(power, 1e-300)) + penalty, axis=0)
    return np.asarray(fits[order, np.arange(b)]), order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--series", type=Path, required=True)
    args = ap.parse_args()
    out: dict[str, np.ndarray] = {}
    for r, f in ((1, "confirm"), (2, "confirm2")):
        d = np.load(f"experiments/foundation/{f}.npz")
        for s, (x, horizon) in make_sets(args.windows, args.series, None, r == 2)[0].items():
            x = d.get(f"{s}__x", x)
            mean = x.mean(1, keepdims=True) if s in (*SERIES, "nab") else 0.0
            a, order = burg_mdl(x - mean, 8 if s in SYNTHETIC else 24)
            forecast = run_forward(a, x - mean, np.zeros((len(x), horizon))) + mean
            out[f"{s}{r}"], out[f"{s}{r}__order"] = forecast.astype(np.float32), order
            print(s, r, "median order", np.median(order), flush=True)
    np.savez("results/burg_mdl_confirm.npz", **out)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
