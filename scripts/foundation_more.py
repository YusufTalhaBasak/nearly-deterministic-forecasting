"""Three more public models on the tasks of the confirmation, and the quantiles of all seven.

The paper tested four models of two developers.  Here the same contexts go to three others:

* ``tirex``    NX-AI/TiRex, 35 M parameters: an xLSTM, that is, no transformer.  Whether it fails
               too decides how far the word "transformers" reaches;
* ``toto-2``   Datadog/Toto-2.0-313m, a decoder-only transformer;
* ``moirai-2`` Salesforce/moirai-2.0-R-small, a decoder-only transformer.

(Sundial, a fourth candidate, only returns random samples.  The error of an average of samples would
add to the error that is measured here.)

Fixed before any forecast of these models:

* Method, data and rules are those of the second round of ``foundation_confirm.py``: k = 3, gate
  0.3, guard 5.  Nothing is chosen again.  Rule 2 names all three models.  Rule 5 is judged at
  16 kHz.  Every case is printed.
* With the hard tasks and the tasks from the prior of the first round, the one-step numbers of the
  paper (failures on 2000 hard tasks, relative error against noise share, resolution, total error
  over the best possible one) are computed as for the other models.
* Quantiles, first step only, all seven models: the filter maps a quantile q of the residual to
  c_1 x(n) + ... + c_k x(n + 1 - k) + s q, exactly.  On synthetic tasks the next value is normal
  with known mean and variance, so the expected pinball loss of a quantile forecast is known in
  closed form.  Reported: its mean over the nine levels relative to that of the true quantiles, the
  coverage of the interval from 0.1 to 0.9 and its width relative to the true one; on speech the
  pinball loss relative to the unfiltered model and the empirical coverage.  No rule is attached.

    python scripts/foundation_more.py --prepare --windows real_windows.npz --series DIR \\
        --contexts contexts.npz
    # in the environment of each model:
    python scripts/foundation_raw.py --model tirex --contexts contexts.npz --out raw_tirex.npz
    python scripts/foundation_more.py --contexts contexts.npz --raw DIR   # the report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

from foundation_confirm import SERIES, SPEECH, keep_stored, make_sets, report
from foundation_horizon import MODELS, run_forward, whiten_context
from foundation_raw import LEVELS
from paper_numbers import FORECASTS, NEW, binned, resolution
from speech_context_only import replace_speech

KS = (0, 2, 3)
ROUNDS = {
    1: Path("experiments/foundation/confirm.npz"),
    2: Path("experiments/foundation/confirm2.npz"),
}
FIRST = ("tail", "prior")  # what is used of the first round
CENTRED = (*SERIES, "nab")
H_SYNTHETIC = 64
Z = norm.ppf(LEVELS)


def contexts_of(x: np.ndarray, centred: bool) -> dict[int, tuple[np.ndarray, ...]]:
    """Input of the model, and what is needed to undo the filter, by filter order."""
    mean = x.mean(1, keepdims=True) if centred else np.zeros((len(x), 1))
    out: dict[int, tuple[np.ndarray, ...]] = {0: (x - mean, mean)}
    for k in KS[1:]:
        a, e, s = whiten_context(x - mean, k)
        out[k] = (e, mean, a, x - mean, s)
    return out


def undo(k: int, c: tuple[np.ndarray, ...], f: np.ndarray) -> np.ndarray:
    """Forecast of the series from the forecast (windows x horizon) of the model's input."""
    if k == 0:
        return f + c[1]
    _, mean, a, x, s = c
    return run_forward(a, x, s[:, None] * f) + mean


def undo_quantiles(k: int, c: tuple[np.ndarray, ...], q: np.ndarray) -> np.ndarray:
    """The same for the quantiles (windows x 9) of the first step."""
    return np.stack([undo(k, c, q[:, j : j + 1])[:, 0] for j in range(q.shape[1])], 1)


def prepare(windows: Path, series: Path, path: Path) -> None:
    sets, out = make_sets(windows, series, None, second=True)
    keep_stored(sets, out, ROUNDS[2])
    first = np.load(ROUNDS[1])
    data = {f"2_{s}": (x, h, s in CENTRED) for s, (x, h) in sets.items()}
    data |= {f"1_{s}": (first[f"{s}__x"], H_SYNTHETIC, False) for s in FIRST}
    arrays: dict[str, np.ndarray] = {}
    for name, (x, h, centred) in data.items():
        for k, c in contexts_of(x, centred).items():
            arrays[f"{name}__k{k}"] = c[0].astype(np.float32)
            arrays[f"{name}__k{k}__h"] = np.array(h)
        if centred or name[2:] in SPEECH:  # the synthetic contexts are in the stored rounds
            arrays[f"raw_{name}__h"] = x
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]
    print(f"{path}: {path.stat().st_size / 1e6:.0f} MB, {len(arrays)} arrays")


def collect(contexts: Path, raw: Path) -> dict[int, dict[str, np.ndarray]]:
    """The stored rounds with the forecasts of the new models and the quantiles of all."""
    saved = np.load(contexts)
    rounds = {r: dict(np.load(p)) for r, p in ROUNDS.items()}
    files = {m: raw / f"raw_{m}.npz" for m in (*NEW, *MODELS)}
    for m, file in files.items():
        if not file.exists():
            print(f"{m}: no forecasts yet")
            continue
        z = np.load(file)
        worst = 0.0
        for name in sorted({k.split("__")[0] for k in z.files if "__" in k}):
            r, s = int(name[0]), name[2:]
            d = rounds[r]
            x = saved[f"raw_{name}__h"] if f"raw_{name}__h" in saved else d[f"{s}__x"]
            for k, c in contexts_of(x, s in CENTRED).items():
                key = f"{name}__k{k}"
                if key not in z:
                    continue
                f = undo(k, c, z[key].astype(np.float64))
                if m in NEW:
                    d[f"{s}__{m}__k{k}"] = f.astype(np.float32)
                else:  # the median must be the point forecast of the earlier runs
                    e = np.abs(f[:, 0] - d[f"{s}__{m}__k{k}"][:, 0])
                    worst = max(worst, float(np.quantile(e, 0.99)))
                d[f"{s}__{m}__q{k}"] = undo_quantiles(k, c, z[f"{key}__q"].astype(np.float64))
        print(f"{m}: {', '.join(z['versions'])}", end="")
        print("" if m in NEW else f"; 99 % within {worst:.1e} of the earlier forecasts")
    return rounds


def one_step(rounds: dict[int, dict[str, np.ndarray]], m: str) -> dict[str, Any]:
    """The one-step numbers of the paper for one model."""
    tasks = [(r, s) for r in ROUNDS for s in FIRST]
    v = np.concatenate([rounds[r][f"{s}__v"][:, 0] for r, s in tasks])
    mu = np.concatenate([rounds[r][f"{s}__target"][:, 0] for r, s in tasks])
    x = np.concatenate([rounds[r][f"{s}__x"] for r, s in tasks])
    power = (x**2).mean(1)
    hard = np.concatenate([np.full(len(rounds[r][f"{s}__x"]), s == "tail") for r, s in tasks])
    out: dict[str, Any] = {}
    for k in KS:
        f = np.concatenate([rounds[r][f"{s}__{m}__k{k}"][:, 0] for r, s in tasks])
        e = (f - mu) ** 2
        scale2 = power if k == 0 else whiten_context(x, k)[2] ** 2
        out[f"failures k={k}"] = float(100 * (e > v)[hard].mean())
        out[f"total over best k={k}"] = float(np.median(1 + e[hard] / v[hard]))
        share, relative = v / scale2, e / scale2
        centre, quartiles = binned(share, relative, 10.0 ** np.arange(-7, 0.51, 0.5))
        out[f"curve k={k}"] = {"share": centre, "quartiles": quartiles}
        if k == 0:
            out["resolution"] = resolution(share, relative)
            i = (share > 1e-6) & (share < 1)
            slope = np.polyfit(np.log(share[i]), np.log(relative[i] + 1e-14), 1)[0]
            out["slope"] = float(slope)
    return out


def quantiles(rounds: dict[int, dict[str, np.ndarray]], m: str) -> dict[str, Any]:
    """Expected pinball loss against the true quantiles, coverage and width, first step."""
    out: dict[str, Any] = {}
    for s in FIRST:
        rows = [(d, d[f"{s}__v"][:, 0] ** 0.5, d[f"{s}__target"][:, 0]) for d in rounds.values()]
        for k in KS:
            z = np.concatenate(
                [(d[f"{s}__{m}__q{k}"] - mu[:, None]) / sd[:, None] for d, sd, mu in rows]
            )
            z = np.sort(z, 1)
            loss = (norm.pdf(z) + z * (norm.cdf(z) - np.array(LEVELS))).mean(1)
            out[f"{s} k={k}"] = {
                "loss over best": float(np.median(loss) / norm.pdf(Z).mean()),
                "coverage of 0.8": float((norm.cdf(z[:, -1]) - norm.cdf(z[:, 0])).mean()),
                "width over true": float(np.median((z[:, -1] - z[:, 0]) / (Z[-1] - Z[0]))),
            }
    d = rounds[2]
    for s in SPEECH:
        if f"{s}__{m}__q0" not in d:
            continue
        y, g = d[f"{s}__target"][:, 0], d[f"{s}__group"]
        is_open = d[f"{s}__open"][:, :1]
        raw = np.sort(d[f"{s}__{m}__q0"], 1)
        for lab, q in (("unfiltered", raw), ("method", np.where(is_open, d[f"{s}__{m}__q3"], raw))):
            q = np.sort(q, 1)
            u = y[:, None] - q
            loss = np.maximum(np.array(LEVELS) * u, (np.array(LEVELS) - 1) * u).mean(1)
            row = {"coverage of 0.8": float(((y > q[:, 0]) & (y < q[:, -1])).mean())}
            if lab == "unfiltered":
                base = loss
            else:
                groups = [np.flatnonzero(g == j) for j in np.unique(g)]
                sums = np.array([[loss[i].sum(), base[i].sum()] for i in groups])
                draws = np.random.default_rng(0).integers(0, len(groups), (4000, len(groups)))
                ratio = sums[draws].sum(1)
                lo, hi = np.percentile(ratio[:, 0] / ratio[:, 1], [2.5, 97.5])
                row["mean loss over unfiltered"] = [float(loss.sum() / base.sum()), lo, hi]
            out[f"{s} {lab}"] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--windows", type=Path)
    ap.add_argument("--series", type=Path)
    ap.add_argument("--contexts", type=Path, required=True)
    ap.add_argument("--raw", type=Path, default=Path("experiments/foundation_more"))
    ap.add_argument("--out", type=Path, default=Path("results/foundation_more.json"))
    args = ap.parse_args()
    if args.prepare:
        prepare(args.windows, args.series, args.contexts)
        return
    rounds = collect(args.contexts, args.raw)
    done = tuple(m for m in NEW if f"nab__{m}__k3" in rounds[2])
    new = {
        f"{r}_{key}": f
        for r, d in rounds.items()
        for key, f in d.items()
        if any(f"__{m}__k" in key for m in NEW)
    }
    np.savez(FORECASTS, **new)  # type: ignore[arg-type]
    out: dict[str, Any] = {}
    if done:
        out["second round"] = report(rounds[2], args.out.with_name("foundation_more_rules"), done)
    replace_speech(rounds)
    for m in (*NEW, *MODELS):
        if all(f"{s}__{m}__k3" in rounds[r] for r in ROUNDS for s in FIRST):
            out[f"one step {m}"] = one_step(rounds, m)
        if all(f"{s}__{m}__q3" in rounds[r] for r in ROUNDS for s in FIRST):
            out[f"quantiles {m}"] = quantiles(rounds, m)
    for key, value in out.items():
        if key != "second round":
            print(key, json.dumps({a: b for a, b in value.items() if "curve" not in a}, indent=1))
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
