"""Does pre-whitening still help foundation models when they forecast many steps ahead?

``foundation_prewhiten.py`` tests one step.  Here the same four models forecast a whole horizon,
from the raw context (k = 0) and from the unit-size residual of a Burg filter of order k = 1, 2, 3.
The forecast of the residual is turned back by running the filter forward over it,

    x(n + h) = c_1 x(n + h - 1) + ... + c_k x(n + h - k) + s e(n + h),

with forecasts in place of future samples; the filter alone is the same recursion with e = 0.

* ``tail``: 500 new AR tasks with sigma^2 < 1e-3; ``prior``: 500 from the prior.  With poles of
  radius up to 0.95 these are hard to predict beyond some ten steps, so there is also
* ``resonant``: 500 AR tasks of orders 4-8 with pole radii in [0.97, 0.999], which stay predictable
  for longer.  All three: context 256, horizon 64.  The target is the exact conditional mean h
  steps ahead; the excess error is measured in units of V_h, the variance that no method can
  predict at that horizon.
* speech and EEG: the windows of ``real_windows.py``, context 192, horizon 64.
* ``ett``: the usual test months of ETTh1, ETTh2, ETTm1 and ETTm2, 7 channels, 20 windows each,
  context 512, horizon 96, in units of the training months' standard deviation.  Contexts are
  centred before filtering.  This is ordinary forecasting data: does the filter harm there?

Rules fixed before any result was seen.  At horizon h pre-whitening *repairs* a model on ``tail`` or
``resonant`` if, with the same k, its share of tasks with excess error > V_h is below both its own
at k = 0 and the filter's, with paired bootstrap 95 % intervals that exclude zero.  It is *harmless*
on ``ett`` if the interval of the ratio of mean squared errors (k > 0 over k = 0, all steps, the 28
channels resampled) stays below 1.05.  Every k and horizon is reported.

    python scripts/foundation_horizon.py --windows real_windows.npz --ett ETT-small \\
        --out experiments/foundation/horizon.npz
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter

from foundation_prewhiten import KS, MODELS, REAL, load_forecaster, sanity, select_windows
from nearly_deterministic.ar import sample_ar_batch, sample_tail_batch
from nearly_deterministic.estimators import burg
from nearly_deterministic.training import RunConfig

N_AR, H_AR = 256, 64
N_REAL = 192
N_ETT, H_ETT = 512, 96
ETT_MONTH = {"ETTh1": 720, "ETTh2": 720, "ETTm1": 2880, "ETTm2": 2880}  # samples in 30 days
SHOW = (1, 2, 4, 8, 16, 32, 64)


def run_forward(a: np.ndarray, x: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Continue x by x(t) = -a_1 x(t-1) - ... - a_k x(t-k) + e(t); a[:, 0] = 1."""
    k, horizon = a.shape[1] - 1, e.shape[1]
    y = np.concatenate([x[:, x.shape[1] - k :], np.zeros((len(x), horizon))], 1)
    for h in range(horizon):
        past = y[:, h : h + k][:, ::-1]
        y[:, k + h] = e[:, h] - (a[:, 1:] * past).sum(1)
    return y[:, k:]


def whiten_context(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Burg-k coefficients, unit-size residual of the context, its scale."""
    a, n = burg(x, k), x.shape[1]
    e = np.asarray(sum(a[:, j : j + 1] * x[:, k - j : n - j] for j in range(k + 1)))
    s = np.sqrt((e**2).mean(1))
    return a, e / s[:, None], s


def horizon_variance(a: np.ndarray, s2: np.ndarray, horizon: int) -> np.ndarray:
    """V_h: variance of the h-step error of the exact predictor, h = 1 .. horizon."""
    pulse = np.zeros(horizon)
    pulse[0] = 1.0
    psi = np.stack([lfilter([1.0], ai, pulse) for ai in a])
    return np.asarray(np.cumsum(psi**2, 1) * s2[:, None])


def ett_windows(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """20 evenly spaced test windows per channel, standardised by the first 12 months."""
    xs, group = [], []
    for f, (name, month) in enumerate(ETT_MONTH.items()):
        z = np.genfromtxt(folder / f"{name}.csv", delimiter=",", skip_header=1)[:, 1:]
        assert z.shape[1] == 7
        assert np.isfinite(z).all()
        z = (z - z[: 12 * month].mean(0)) / z[: 12 * month].std(0)
        first, last = 16 * month, 20 * month - H_ETT  # the forecast starts here
        for t in np.linspace(first, last, 20).astype(int):
            xs.append(z[t - N_ETT : t + H_ETT].T)
            group.append(7 * f + np.arange(7))
    return np.concatenate(xs), np.concatenate(group)


def make_sets(
    windows: Path, ett: Path, limit: int | None
) -> tuple[dict[str, tuple[np.ndarray, int]], dict[str, np.ndarray]]:
    """(context, horizon) by set name, and the arrays that the analysis needs."""
    data = RunConfig.from_json("configs/gpt_eta_L6_long.json").data
    resonant = dataclasses.replace(data, p_min=4, p_max=8, rho_min=0.97, rho_max=0.999)
    sets: dict[str, tuple[np.ndarray, int]] = {}
    out: dict[str, np.ndarray] = {}
    for name, b in (
        ("tail", sample_tail_batch(data, 500, N_AR, 1e-3, rng=[2026, 12, 24, 1])),
        ("prior", sample_ar_batch(data, 500, N_AR, rng=[2026, 12, 24, 2])),
        ("resonant", sample_ar_batch(resonant, 500, N_AR, rng=[2026, 12, 24, 3])),
    ):
        x, a = np.asarray(b.x)[:limit], np.asarray(b.a)[:limit]
        s2 = np.asarray(b.noise_var)[:limit]
        sets[name] = (x, H_AR)
        out |= {f"{name}__x": x, f"{name}__a": a, f"{name}__s2": s2}
        out[f"{name}__target"] = run_forward(a, x, np.zeros((len(x), H_AR)))
        out[f"{name}__v"] = horizon_variance(a, s2, H_AR)
    w = np.load(windows)
    for name in REAL:
        i = select_windows(w[f"{name}__group"])[:limit]
        x = w[f"{name}__x"][i]
        sets[name] = (x[:, :N_REAL], H_AR)
        out |= {f"{name}__index": i, f"{name}__group": w[f"{name}__group"][i]}
        out[f"{name}__target"] = x[:, N_REAL : N_REAL + H_AR]
    x, group = ett_windows(ett)
    x, group = x[:limit], group[:limit]
    sets["ett"] = (x[:, :N_ETT], H_ETT)
    out |= {"ett__group": group, "ett__target": x[:, N_ETT:]}
    return sets, out


def forecast_sets(
    sets: dict[str, tuple[np.ndarray, int]],
    out: dict[str, np.ndarray],
    path: Path,
    models: list[str],
    batch: int,
    ks: tuple[int, ...] = KS,
    centred: tuple[str, ...] = ("ett",),
) -> dict[str, np.ndarray]:
    """Raw and filtered forecasts of every set, saved after each set; resumes from ``path``."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("highest")
    if path.exists():
        old = dict(np.load(path))
        same = all(
            k in old and old[k].shape == v.shape and np.allclose(old[k], v, atol=1e-9)
            for k, v in out.items()
        )
        assert same, f"{path} holds other data: move it away first"
        out = old
    centre = {s: x.mean(1, keepdims=True) if s in centred else 0.0 for s, (x, _) in sets.items()}
    for s, (x, h) in sets.items():
        for k in ks[1:]:
            a, _, _ = whiten_context(x - centre[s], k)
            f = run_forward(a, x - centre[s], np.zeros((len(x), h))) + centre[s]
            out[f"{s}__filter{k}"] = f.astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        tmp = path.with_name(path.stem + ".partial.npz")
        np.savez(tmp, **out)  # type: ignore[arg-type]
        tmp.replace(path)

    for lab in models:
        todo = [(s, k) for s in sets for k in ks if f"{s}__{lab}__k{k}" not in out]
        if not todo:
            print(f"{lab}: already done", flush=True)
            continue
        print(f"\n=== {lab} ({MODELS[lab]})", flush=True)
        forecast = load_forecaster(lab, device, batch)
        check = sanity(forecast)
        print("  sanity:", {k: f"{v:.2g}" for k, v in check.items()}, flush=True)
        assert check["sinusoid_nmse"] < 0.05, "fails on a slow sinusoid: the model is misused"
        assert check["batch_dependence"] < 1e-3, "forecasts depend on the rest of the batch"
        t0 = time.time()
        for s, k in todo:
            x, h = sets[s]
            x = x - centre[s]
            if k == 0:
                f = forecast(x, h)
            else:
                a, e, scale = whiten_context(x, k)
                f = run_forward(a, x, scale[:, None] * forecast(e, h))
            assert np.isfinite(f).all(), f"{lab}, {s}, k = {k}: non-finite forecasts"
            out[f"{s}__{lab}__k{k}"] = (f + centre[s]).astype(np.float32)
            if k == ks[-1]:
                save()
                print(f"  {s}: done ({time.time() - t0:.0f} s)", flush=True)
        del forecast
        if device == "cuda":
            torch.cuda.empty_cache()
    out["versions"] = np.array(
        [
            f"{p} {importlib.metadata.version(p)}"
            for p in ("chronos-forecasting", "timesfm", "torch")
        ]
    )
    save()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--ett", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="tasks per set, for a quick test")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sets, out = make_sets(args.windows, args.ett, args.limit)
    out = forecast_sets(sets, out, args.out, args.models, args.batch)
    print(f"\nwrote {args.out}")
    for s in ("tail", "resonant"):
        print(f"\n{s}: share of tasks with excess error > V_h (%), h =", *SHOW)
        for lab in ("filter", *args.models):
            for k in KS:
                key = f"{s}__filter{k}" if lab == "filter" else f"{s}__{lab}__k{k}"
                if key in out:
                    bad = (out[key] - out[f"{s}__target"]) ** 2 > out[f"{s}__v"]
                    row = " ".join(f"{100 * bad[:, h - 1].mean():5.1f}" for h in SHOW)
                    print(f"  {lab:12s} k={k}: {row}")
    print("\nmean squared error over the horizon, k = 0, 1, 2, 3")
    for s in (*REAL, "ett"):
        for lab in args.models:
            mse = [((out[f"{s}__{lab}__k{k}"] - out[f"{s}__target"]) ** 2).mean() for k in KS]
            print(f"  {s:16s} {lab:12s}", " ".join(f"{v:.4f}" for v in mse))


if __name__ == "__main__":
    main()
