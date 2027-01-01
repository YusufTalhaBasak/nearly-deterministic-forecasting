"""A gate that follows from the diagnosis: filter only where the model itself is too coarse.

The locked method uses the filtered forecast of step i where W_i < 0.3.  W_i is the error variance
that Burg-8 expects i steps ahead, divided by the power of the context, that is, the noise share of
that step.  The threshold asks whether the series is predictable, not whether the model needs help.
On the physical signals (``physical_report.py``) this raised the error of later steps.

By the diagnosis a model needs help where the noise share lies below its resolution, the noise share
at which half of its one-step forecasts on AR tasks fail.  So here the threshold is the resolution
of the model, as stored in ``configs/physical_lock.json``.  The guard stays.  Nothing is tuned.

Status.  The idea came from the results on the physical signals, where the thresholds 1, 3 and 10
times the resolution, 0.03, 0.01 and "first step only" were looked at.  Fixed at 1 time the
resolution and written down here, in this form, before it was computed on any other data of the
project.  The other data are those of the second round (hard tasks, prior, oscillations, five
ordinary data sets, speech) and the hard tasks of the first.  What the diagnosis leads us to expect:

* ordinary data: less harm than with the locked gate, over all steps and over the first four;
* hard tasks: more failures are left than with the locked gate in precise models, because tasks
  between the resolution and 1e-3 stay unfiltered and up to half of them fail; no difference in
  coarse models;
* speech at 16 kHz: smaller gains than with the locked gate, for the same reason.

    PYTHONPATH=src:scripts python scripts/resolution_gate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import physical_report
from foundation_confirm import SERIES, SPEECH, SYNTHETIC, guard
from foundation_horizon import horizon_variance, whiten_context
from paper_numbers import FORECASTS
from physical_report import LOCK, MODELS, Groups, typical
from speech_context_only import replace_speech

STEPS = (1, 2, 4, 8, 16, 32, 64)
ORDINARY = (*SERIES, "nab")
DATA = Path("experiments/foundation")
GATES = ("locked", "resolution")


def noise_share(x: np.ndarray, horizon: int) -> np.ndarray:
    """W_i of every step, from Burg-8."""
    a, _, scale = whiten_context(x, 8)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = horizon_variance(a, scale**2, horizon) / (x**2).mean(1)[:, None]
    exact = whiten_context(x, 3)[2] < 1e-9
    return np.where(exact[:, None], np.inf, np.nan_to_num(w, nan=np.inf))


def ratio(a: np.ndarray, b: np.ndarray, g: Groups) -> list[float]:
    """Ratio of the mean errors a and b (one per window), with its interval."""
    return g.interval(lambda i: float(a[i].mean() / b[i].mean()))


def physical(resolution: dict[str, float]) -> dict[str, Any]:
    sets = physical_report.load(Path("experiments/physical"))
    physical_report.add_forecasts(sets, Path("experiments/physical/raw"))
    out: dict[str, Any] = {}
    for s, d in sets.items():
        w, g, ok = noise_share(d["x"], 64), Groups(d["group"]), guard(d["x"])
        for m in MODELS:
            e = {k: (d[f"{m} k{k}"] - d["y"]) ** 2 for k in (0, 3)}
            for lab, is_open in (("locked", d["open"]), ("resolution", ok & (w < resolution[m]))):
                f = np.where(is_open, e[3], e[0])
                out[f"{s} {m} {lab}"] = {
                    "gain, step 1": typical(f[:, 0], e[0][:, 0], g),
                    "gain, steps 2-4": typical(f[:, 1:4].mean(1), e[0][:, 1:4].mean(1), g),
                    "mean squared error, all steps": ratio(f.mean(1), e[0].mean(1), g),
                    "mean squared error, steps 1-4": ratio(
                        f[:, :4].mean(1), e[0][:, :4].mean(1), g
                    ),
                    "open": is_open[:, [0, 3, 15, 63]].mean(0).tolist(),
                }
                if lab == "locked":  # does the model add anything to the filter?
                    alone = (d["filter"] - d["y"])[:, 0] ** 2
                    out[f"{s} {m} over the filter alone"] = typical(f[:, 0], alone, g)
            late = (d["burg"] - d["y"])[:, 16:] ** 2
            out[f"{s} {m} over Burg, steps 17-64"] = float(e[0][:, 16:].mean() / late.mean())
    return out


def second_round() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    d = dict(np.load(DATA / "confirm2.npz"))
    first = dict(np.load(DATA / "confirm.npz"))
    for key, f in np.load(FORECASTS).items():
        (d if key[0] == "2" else first)[key[2:]] = f
    return first, d


def other_data(resolution: dict[str, float]) -> dict[str, Any]:
    first, d = second_round()
    replace_speech({1: first, 2: d})
    contexts = np.load("experiments/foundation_more/contexts.npz")
    out: dict[str, Any] = {}
    for s in (*ORDINARY, *SPEECH):
        x = (d[f"{s}__x"] if s in SPEECH else contexts[f"raw_2_{s}__h"]).astype(np.float64)
        x = x - x.mean(1, keepdims=True) if s in ORDINARY else x
        y, g = d[f"{s}__target"], Groups(d[f"{s}__group"])
        w, ok = noise_share(x, y.shape[1]), guard(x)
        assert ((ok & (w < 0.3)) == d[f"{s}__open"]).mean() > 0.9999, s
        for m in MODELS:
            e = {k: (d[f"{s}__{m}__k{k}"] - y) ** 2 for k in (0, 3)}
            for lab, is_open in (
                ("locked", d[f"{s}__open"]),
                ("resolution", ok & (w < resolution[m])),
            ):
                f = np.where(is_open, e[3], e[0])
                out[f"{s} {m} {lab}"] = {
                    "gain, step 1": typical(f[:, 0], e[0][:, 0], g),
                    "mean squared error, step 1": ratio(f[:, 0], e[0][:, 0], g),
                    "mean squared error, all steps": ratio(f.mean(1), e[0].mean(1), g),
                    "mean squared error, steps 1-4": ratio(
                        f[:, :4].mean(1), e[0][:, :4].mean(1), g
                    ),
                    "open": float(is_open.mean()),
                }
    for s in SYNTHETIC:
        rounds = [first, d] if s == "tail" else [d]
        x = np.concatenate([r[f"{s}__x"] for r in rounds])
        y, v = (np.concatenate([r[f"{s}__{k}"] for r in rounds]) for k in ("target", "v"))
        w, ok = noise_share(x, 64), guard(x)
        g = Groups(np.arange(len(x)))
        for m in MODELS:
            e0, e3 = (
                (np.concatenate([r[f"{s}__{m}__k{k}"] for r in rounds]) - y) ** 2 for k in (0, 3)
            )
            row: dict[str, Any] = {}
            for lab, f in (
                ("unfiltered", e0),
                ("locked", np.where(ok & (w < 0.3), e3, e0)),
                ("resolution", np.where(ok & (w < resolution[m]), e3, e0)),
            ):
                fails = 100.0 * (f > v)
                row[f"failures {lab}"] = [float(fails[:, h - 1].mean()) for h in STEPS]
                row[f"total over best {lab}"] = [
                    float(np.median(1 + f[:, h - 1] / v[:, h - 1])) for h in STEPS
                ]
                if lab != "unfiltered":
                    change = fails - 100.0 * (e0 > v)
                    row[f"change {lab}"] = [
                        g.interval(lambda i, c=change[:, h - 1]: float(c[i].mean()))  # type: ignore[misc]
                        for h in STEPS
                    ]
            out[f"{s} {m}"] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/resolution_gate.json"))
    args = ap.parse_args()
    resolution = json.loads(LOCK.read_text())["resolution"]
    out = {"physical": physical(resolution), "other": other_data(resolution)}
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
