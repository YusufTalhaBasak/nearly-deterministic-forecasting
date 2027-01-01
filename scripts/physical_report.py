"""Does the diagnosis hold on recorded and simulated physical signals?  Lock, forecasts, report.

Everything so far was measured on AR processes, on speech and, as a check for harm, on ordinary
data.  Here the same seven public models forecast signals that change slowly compared with their
sampling: pulse, breathing and electrocardiogram of patients, water levels, ground motion, and
simulated nonlinear systems (``physical_data.py`` has the sources, the windows and the quality
rule).  The method is that of the second confirmation round, unchanged: Burg-3 filter, gate
W_h < 0.3 from Burg-8, guard at 5 over the last 8 residuals.

Data.  Context 512 and horizon 64, each signal at its own sampling (*fast*) and with every fourth
sample (*slow*).  Contexts are centred and divided by their standard deviation, targets alike.

What the diagnosis predicts.  A model fails where the noise share of its input lies below its
resolution, which was measured on AR processes only.  The noise share of a window is estimated from
the context alone by Burg's method (order up to 24, minimum description length).  A *predicted pair*
is a signal at one rate and a model whose resolution is above the median noise share of that signal.
The list of predicted pairs, the noise shares and the sha256 of the data are written to
``configs/physical_lock.json`` and committed before any forecast of a public model is computed.

Rules, fixed before any forecast.  Intervals are 95 % bootstrap intervals over patients, stations or
systems.
 1. Failure: in every predicted pair the typical squared error of the unfiltered model at the first
    step is above that of Burg's method (interval of the median ratio above 1).
 2. Repair, first step: in every predicted pair the interval of the median ratio of squared errors,
    method over unfiltered model, lies below 1.
 3. Repair, steps 2 to 4: the same for the mean squared error of these steps.
 4. No harm: for every signal, rate and model, predicted or not, the interval of the ratio of mean
    squared errors over all 64 steps stays below 1.05.
 5. Demand: for every signal with a predicted pair the gain at the first step, averaged over the
    models, is larger at the fast rate than at the slow one, which demands less (paired by window).
    The restriction was added when the data were locked, before any forecast: the noise share of
    the electrocardiogram lies above every resolution at both rates, so the diagnosis predicts no
    gain there that could shrink.  Its result is reported.
 6. Order: over all signals, rates and models the gain at the first step rises with the ratio of
    resolution to noise share (interval of Spearman's rank correlation above 0).  It counts only
    together with rule 2, because an order of negligible gains would mean nothing.
With this many cases some miss by chance.  Rules 1 to 5 count as met if at least nine of ten cases
hold.  Every case is printed, met or not, and goes into the paper.

Reported beside the rules, deciding nothing: the method against Burg's method, the filter without
the gate, steps 5 to 64, the quantile loss of the first step.

    python scripts/physical_report.py --lock --data experiments/physical    # before the forecasts
    python scripts/foundation_raw.py --model NAME --contexts contexts.npz --out raw_NAME.npz
    python scripts/physical_report.py --data experiments/physical --raw experiments/physical/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from burg_on_confirm import burg_mdl
from foundation_confirm import K, gate, guard
from foundation_horizon import run_forward, whiten_context
from foundation_more import undo, undo_quantiles
from foundation_raw import LEVELS
from physical_data import RATES, SETS, H, contexts

LOCK = Path("configs/physical_lock.json")
MODELS = (
    "chronos-bolt", "chronos-2", "moirai-2", "tirex", "timesfm-2.5", "chronos-3", "toto-2",
)  # fmt: skip
BLOCKS = {"1": (0, 1), "2-4": (1, 4), "5-16": (4, 16), "17-64": (16, 64)}
DRAWS, TINY = 2000, 1e-14
Sets = dict[str, dict[str, np.ndarray]]


def load(folder: Path) -> Sets:
    """Normalised context and target, group, gate and the classical forecast, by signal and rate."""
    out: Sets = {}
    for file in ("recorded.npz", "chaos.npz"):
        z = np.load(folder / file)
        for s in SETS:
            if f"{s}__x" not in z.files:
                continue
            w = z[f"{s}__x"].astype(np.float64)
            for rate in RATES:
                x, y = contexts(w, rate)
                mean, size = x.mean(1, keepdims=True), x.std(1, keepdims=True)
                x, y = (x - mean) / size, (y - mean) / size
                a, _ = burg_mdl(x, 24)
                order = a.shape[1] - 1
                e = sum(
                    a[:, j : j + 1] * x[:, order - j : x.shape[1] - j] for j in range(order + 1)
                )
                filter_, _, scale = whiten_context(x, K)
                out[f"{s}_{rate}"] = {
                    "x": x,
                    "y": y,
                    "group": z[f"{s}__group"],
                    "open": gate(x, H) & guard(x),
                    "share": (np.asarray(e) ** 2).mean(1),  # the context has unit power
                    "share after filter": (np.asarray(e) ** 2).mean(1) / scale**2,
                    "burg": run_forward(a, x, np.zeros((len(x), H))),
                    "filter": run_forward(filter_, x, np.zeros((len(x), H))),
                }
    return out


def digest(sets: Sets) -> str:
    h = hashlib.sha256()
    for name in sorted(sets):
        for key in ("x", "y"):  # rounded: the last bits depend on the processor
            h.update(np.round(sets[name][key], 6).astype(np.float32).tobytes())
    return h.hexdigest()


def lock(sets: Sets, folder: Path) -> None:
    curves = json.loads(Path("results/paper_numbers.json").read_text())["curves"]
    resolution = {m: curves[f"{m} resolution"] for m in MODELS}
    signals: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    for name, d in sets.items():
        share = float(np.median(d["share"]))
        signals[name] = {
            "windows": len(d["x"]),
            "groups": len(np.unique(d["group"])),
            "noise share": share,
            "quartiles": np.percentile(d["share"], [25, 75]).tolist(),
            "after the filter": float(np.median(d["share after filter"])),
            "gate open at step 1, 4, 16, 64": d["open"][:, [0, 3, 15, 63]]
            .mean(0)
            .round(3)
            .tolist(),
            "predicted to fail": [m for m in MODELS if resolution[m] > share],
        }
        _, e, _ = whiten_context(d["x"], K)
        arrays[f"{name}__k0"], arrays[f"{name}__k{K}"] = (
            d["x"].astype(np.float32), e.astype(np.float32),
        )  # fmt: skip
        arrays[f"{name}__k0__h"] = arrays[f"{name}__k{K}__h"] = np.array(H)
    np.savez_compressed(folder / "contexts.npz", **arrays)  # type: ignore[arg-type]
    body = (folder / "contexts.npz").read_bytes()
    pairs = sum(len(v["predicted to fail"]) for v in signals.values())
    LOCK.write_text(
        json.dumps(
            {
                "sha256 of the windows": digest(sets),
                "sha256 of contexts.npz": hashlib.sha256(body).hexdigest(),
                "resolution": resolution,
                "predicted pairs": f"{pairs} of {len(signals) * len(MODELS)}",
                "signals": signals,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{pairs} predicted pairs of {len(signals) * len(MODELS)}")
    for name, v in signals.items():
        print(
            f"  {name:12s} {v['windows']:4d} windows {v['groups']:3d} groups  noise share "
            f"{v['noise share']:.1e} -> {v['after the filter']:.1e}  gate open "
            f"{v['gate open at step 1, 4, 16, 64']}  predicted: {len(v['predicted to fail'])} of 7"
        )


def add_forecasts(sets: Sets, raw: Path) -> list[str]:
    """Forecasts of every model that has them for all signals, in the units of the targets."""
    have = []
    for m in MODELS:
        if not (raw / f"raw_{m}.npz").exists():
            print(f"{m}: no forecasts yet")
            continue
        z = np.load(raw / f"raw_{m}.npz")
        if any(f"{s}__k{k}" not in z.files for s in sets for k in (0, K)):
            print(f"{m}: incomplete")
            continue
        for s, d in sets.items():
            a, e, scale = whiten_context(d["x"], K)
            nothing = np.zeros((len(d["x"]), 1))
            for k, c in ((0, (d["x"], nothing)), (K, (e, nothing, a, d["x"], scale))):
                d[f"{m} k{k}"] = undo(k, c, z[f"{s}__k{k}"].astype(np.float64))
                d[f"{m} q{k}"] = undo_quantiles(k, c, z[f"{s}__k{k}__q"].astype(np.float64))
            d[f"{m} method"] = np.where(d["open"], d[f"{m} k{K}"], d[f"{m} k0"])
        have.append(m)
    return have


class Groups:
    """Bootstrap over patients, stations or systems."""

    def __init__(self, group: np.ndarray) -> None:
        self.rows = [np.flatnonzero(group == g) for g in np.unique(group)]
        draws = np.random.default_rng(0).integers(0, len(self.rows), (DRAWS, len(self.rows)))
        self.windows = [np.concatenate([self.rows[j] for j in i]) for i in draws]
        self.everything = np.concatenate(self.rows)

    def interval(self, statistic: Callable[[np.ndarray], float]) -> list[float]:
        """The statistic of all windows, and its 95 % interval."""
        values = [statistic(i) for i in self.windows]
        return [statistic(self.everything), *np.percentile(values, [2.5, 97.5]).tolist()]


def typical(a: np.ndarray, b: np.ndarray, groups: Groups) -> list[float]:
    """Median ratio of the errors a and b (one per window)."""
    z = np.log((a + TINY) / (b + TINY))
    return [float(np.exp(v)) for v in groups.interval(lambda i: float(np.median(z[i])))]


def pinball(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    u = y[:, None] - np.sort(q, 1)
    return np.asarray(np.maximum(np.array(LEVELS) * u, (np.array(LEVELS) - 1) * u).mean(1))


def report(sets: Sets, models: list[str], locked: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"models": models}
    cases: dict[int, dict[str, bool]] = {r: {} for r in range(1, 7)}
    gains: dict[str, dict[str, np.ndarray]] = {}  # log ratio at the first step by window
    for s, d in sets.items():
        g = Groups(d["group"])
        se = {k: (d[k] - d["y"]) ** 2 for k in ("burg", "filter")}
        out[f"{s} filter alone vs Burg"] = typical(se["filter"][:, 0], se["burg"][:, 0], g)
        gains[s] = {}
        for m in models:
            raw, method, always = ((d[f"{m} {k}"] - d["y"]) ** 2 for k in ("k0", "method", f"k{K}"))
            pair = f"{s} {m}"
            row: dict[str, Any] = {
                "predicted": m in locked["signals"][s]["predicted to fail"],
                "unfiltered vs Burg": typical(raw[:, 0], se["burg"][:, 0], g),
                "method vs Burg": typical(method[:, 0], se["burg"][:, 0], g),
                "typical relative error": [float(np.median(v[:, 0])) for v in (raw, method)],
            }
            for lab, (a, b) in BLOCKS.items():
                row[f"gain, steps {lab}"] = typical(method[:, a:b].mean(1), raw[:, a:b].mean(1), g)
                row[f"no gate, steps {lab}"] = float(
                    np.exp(np.median(np.log((always[:, a:b].mean(1) + TINY)
                                            / (raw[:, a:b].mean(1) + TINY))))
                )  # fmt: skip
            e1, e0 = method.mean(1), raw.mean(1)
            row["mean squared error, all steps"] = g.interval(
                lambda i, e1=e1, e0=e0: float(e1[i].mean() / e0[i].mean())  # type: ignore[misc]
            )
            q0, q3 = d[f"{m} q0"], d[f"{m} q{K}"]
            p0 = pinball(d["y"][:, 0], q0)
            p1 = np.where(d["open"][:, 0], pinball(d["y"][:, 0], q3), p0)
            row["quantile loss, step 1"] = typical(p1, p0, g)
            out[pair] = row
            gains[s][m] = np.log((method[:, 0] + TINY) / (raw[:, 0] + TINY))
            if row["predicted"]:
                cases[1][pair] = row["unfiltered vs Burg"][1] > 1
                cases[2][pair] = row["gain, steps 1"][2] < 1
                cases[3][pair] = row["gain, steps 2-4"][2] < 1
            cases[4][pair] = row["mean squared error, all steps"][2] < 1.05

    for s in sorted({n.rsplit("_", 1)[0] for n in sets}):  # the same windows at both rates
        fast, slow = (np.mean([gains[f"{s}_{r}"][m] for m in models], 0) for r in RATES)
        g = Groups(sets[f"{s}_fast"]["group"])
        difference = fast - slow
        v = g.interval(lambda i, z=difference: float(np.median(z[i])))  # type: ignore[misc]
        out[f"{s} fast vs slow"] = [float(np.exp(x)) for x in v]
        if any(locked["signals"][f"{s}_{r}"]["predicted to fail"] for r in RATES):
            cases[5][s] = v[2] < 0

    groups = {s: Groups(d["group"]) for s, d in sets.items()}
    share = {s: np.log(d["share"] + TINY) for s, d in sets.items()}

    def order(b: int | None) -> float:
        demand, gain = [], []
        for s, g in groups.items():
            i = g.everything if b is None else g.windows[b]
            for m in models:
                demand.append(np.log(locked["resolution"][m]) - np.median(share[s][i]))
                gain.append(-np.median(gains[s][m][i]))
        return float(spearmanr(demand, gain)[0])

    v = [
        order(None),
        *np.percentile([order(b) for b in range(min(500, DRAWS))], [2.5, 97.5]).tolist(),
    ]
    out["rank correlation of demand and gain"] = v
    # added after the tests: the noise share without the resolution, and the resolution alone
    # within each set, where the noise share is the same for all models
    typical_gain = {s: [-float(np.median(gains[s][m])) for m in models] for s in sets}
    quiet = [-float(np.median(share[s])) for s in sets for _ in models]
    out["rank correlation without the resolution"] = float(
        spearmanr(quiet, [x for s in sets for x in typical_gain[s]])[0]
    )
    coarse = [locked["resolution"][m] for m in models]
    out["resolution and gain within a set"] = {
        s: float(spearmanr(coarse, x)[0]) if np.ptp(x) > 1e-9 else None
        for s, x in typical_gain.items()
    }
    cases[6]["all pairs"] = v[1] > 0

    names = ("failure", "repair, step 1", "repair, steps 2-4", "no harm", "demand", "order")
    print("\nrule                 cases held")
    for (r, c), name in zip(cases.items(), names, strict=True):
        held = sum(c.values())
        met = held >= 0.9 * len(c) if r < 6 else held == len(c) and out["rule 2"]["met"]
        out[f"rule {r}"] = {"held": held, "cases": len(c), "met": bool(met)}
        out[f"rule {r} missed"] = [k for k, ok in c.items() if not ok]
        print(f"  {r}. {name:18s} {held:2d} of {len(c):2d}  {'MET' if met else 'NOT MET'}  "
              f"missed: {', '.join(out[f'rule {r} missed']) or '-'}")  # fmt: skip
    return out


def show(out: dict[str, Any], sets: Sets, models: list[str]) -> None:
    def cell(v: list[float]) -> str:
        return f"{v[0]:.3g} [{v[1]:.3g}, {v[2]:.3g}]"

    print("\n* predicted | unfiltered vs Burg | gain step 1 | steps 2-4 | steps 5-16 | "
          "mean squared error, 64 steps | method vs Burg")  # fmt: skip
    for s in sets:
        print(s)
        for m in models:
            r = out[f"{s} {m}"]
            keys = ("unfiltered vs Burg", "gain, steps 1", "gain, steps 2-4", "gain, steps 5-16",
                    "mean squared error, all steps", "method vs Burg")  # fmt: skip
            print(
                f"  {'*' if r['predicted'] else ' '} {m:13s}", " | ".join(cell(r[k]) for k in keys)
            )
    print("\nfast vs slow:", {k: cell(v) for k, v in out.items() if k.endswith("fast vs slow")})
    print("rank correlation:", cell(out["rank correlation of demand and gain"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("experiments/physical"))
    ap.add_argument("--lock", action="store_true", help="fix data and predictions")
    ap.add_argument("--raw", type=Path, default=Path("experiments/physical/raw"))
    ap.add_argument("--out", type=Path, default=Path("results/physical.json"))
    args = ap.parse_args()
    sets = load(args.data)
    if args.lock:
        lock(sets, args.data)
        return
    locked = json.loads(LOCK.read_text())
    if digest(sets) != locked["sha256 of the windows"]:
        raise ValueError("the windows differ from the locked ones")
    models = add_forecasts(sets, args.raw)
    out = report(sets, models, locked)
    show(out, sets, models)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
