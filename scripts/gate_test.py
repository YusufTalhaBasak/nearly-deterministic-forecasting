"""Test of the gate at the resolution of the model on data that were not used before.

``resolution_gate.py`` replaced the threshold 0.3 of the gate by the resolution of the model: the
filtered forecast is used at step i only where the noise share W_i, estimated by Burg-8, lies below
the noise share at which half of the forecasts of that model fail on AR tasks.  The idea came from
the results on physical signals.  It did no harm there nor on the older data, but it was found by
looking, so those data cannot confirm it.  This script fixes the test before the new data
(``gate_data.py``) are downloaded.

Fixed.  Burg-3 filter, W from Burg-8, guard at 5 over the last 8 residuals, all as before.  The
thresholds are the seven resolutions in ``configs/physical_lock.json``, measured on AR tasks of
earlier rounds.  Nothing is estimated from the new data.

Lock.  The first run downloads the data, writes the inputs of the models and ``lock.json``
(checksums, and for every model where its gate is open), and pushes both before any forecast.

Rules.  *Real sets*: six physical signals at two rates and five ordinary data sets, 17 sets, so 119
pairs of set and model.  Intervals are 95 % bootstrap intervals over subjects, stations, systems or
series (over the times of forecast in the two sets with fewer than 20 series).
 1. No harm: the interval of the ratio of mean squared errors over all steps, method over unfiltered
    model, stays below 1.05.  Met if at least 19 of 20 pairs hold.
 2. No harm at the start: the same for the first four steps.  Met if at least 9 of 10 pairs hold.
 3. Help where it is used: over the windows in which the gate is open at the first step, the
    interval of the median ratio of squared errors at that step lies below 1.  Judged in the pairs
    with such windows from at least 20 units (list in the lock).  Met if at least 9 of 10 hold.
 4. AR tasks: on hard tasks, prior and slow oscillations the failures rise by less than 1 point at
    every horizon (1, 2, 4, ..., 64; upper end of the interval).  All 21 pairs have to hold.
 5. Repair: on the hard tasks the failures at the first step fall.  All 7 models have to hold.
 6. The test can fail: the old gate at 0.3 misses rule 1 in more pairs than the new one, and in at
    least 5.  Otherwise these data would not tell a harmful gate from a harmless one.
On the older data 119, 112 and 62 of 65 pairs held rules 1 to 3.  Every case is reported.

    python scripts/gate_test.py --lock                    # inputs and lock, before any forecast
    python scripts/foundation_raw.py --model NAME --contexts contexts.npz --out raw_NAME.npz
    python scripts/gate_test.py                           # report
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from foundation_confirm import TAU, K, guard
from foundation_horizon import whiten_context
from foundation_more import undo
from gate_data import CONTEXT, ORDINARY, PHYSICAL, SYNTHETIC
from physical_data import RATES, contexts
from physical_report import LOCK as RESOLUTIONS
from physical_report import MODELS, Groups, Sets, digest, typical
from resolution_gate import STEPS, noise_share, ratio

FOLDER = Path("experiments/gate")
MADE_SHA = "b8b6f6eec292e285a8c7d9a8078956075cbee81a591f5f029f166529a4b107a1"
UNITS = 20  # for rule 3
REAL = (*(f"{s}_{r}" for s in PHYSICAL for r in RATES), *ORDINARY)


def load(folder: Path) -> Sets:
    """Context, target and unit of every window, noise share by step, guard."""
    body = (folder / "made.npz").read_bytes()
    if hashlib.sha256(body).hexdigest() != MADE_SHA:
        raise ValueError("made.npz is not the stored one")
    made, fresh = np.load(folder / "made.npz"), np.load(folder / "fresh.npz")
    out: Sets = {}
    for s in PHYSICAL:
        z = made if s == "chaos" else fresh
        for rate in RATES:
            x, y = contexts(z[f"{s}__x"].astype(np.float64), rate)
            mean, size = x.mean(1, keepdims=True), x.std(1, keepdims=True)
            out[f"{s}_{rate}"] = {
                "x": (x - mean) / size, "y": (y - mean) / size, "group": z[f"{s}__group"],
            }  # fmt: skip
    for s in ORDINARY:
        w = fresh[f"{s}__x"].astype(np.float64)
        w = w - w[:, :CONTEXT].mean(1, keepdims=True)
        out[s] = {"x": w[:, :CONTEXT], "y": w[:, CONTEXT:], "group": fresh[f"{s}__group"]}
    for s in SYNTHETIC:
        x = made[f"{s}__x"]
        out[s] = {"x": x, "y": made[f"{s}__target"], "v": made[f"{s}__v"],
                  "group": np.arange(len(x))}  # fmt: skip
    for d in out.values():
        d["share"], d["guard"] = noise_share(d["x"], d["y"].shape[1]), guard(d["x"])
    return out


def resolutions() -> dict[str, float]:
    r: dict[str, float] = json.loads(RESOLUTIONS.read_text())["resolution"]
    return r


def lock(sets: Sets, folder: Path) -> None:
    rho, arrays, summary = resolutions(), {}, {}
    for name, d in sets.items():
        assert np.isfinite(d["x"]).all() and np.isfinite(d["y"]).all(), name
        first = {m: (d["guard"] & (d["share"] < rho[m]))[:, 0] for m in MODELS}
        units = {m: len(np.unique(d["group"][o])) for m, o in first.items()}
        summary[name] = {
            "windows": len(d["x"]),
            "units": len(np.unique(d["group"])),
            "noise share": float(np.median(d["share"][:, 0])),
            "open at the first step, gate at 0.3": float(
                (d["guard"] & (d["share"] < TAU))[:, 0].mean()
            ),
            "open at the first step": {m: float(o.mean()) for m, o in first.items()},
            "judged by rule 3": [m for m in MODELS if units[m] >= UNITS and name in REAL],
        }
        _, e, _ = whiten_context(d["x"], K)
        for k, x in ((0, d["x"]), (K, e)):
            arrays[f"{name}__k{k}"] = x.astype(np.float32)
            arrays[f"{name}__k{k}__h"] = np.array(d["y"].shape[1])
    np.savez_compressed(folder / "contexts.npz", **arrays)
    body = (folder / "contexts.npz").read_bytes()
    pairs = sum(len(v["judged by rule 3"]) for v in summary.values())
    (folder / "lock.json").write_text(
        json.dumps(
            {
                "sha256 of the windows": digest(sets),
                "sha256 of contexts.npz": hashlib.sha256(body).hexdigest(),
                "resolution": rho,
                "pairs judged by rule 3": pairs,
                "sets": summary,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{'set':14s} windows units  noise share  open at step 1: 0.3 | {', '.join(MODELS)}")
    for name, v in summary.items():
        shares = " ".join(f"{o:.2f}" for o in v["open at the first step"].values())
        print(f"{name:14s} {v['windows']:6d} {v['units']:6d}  {v['noise share']:.1e}  "
              f"{v['open at the first step, gate at 0.3']:.2f} | {shares}")  # fmt: skip
    print(f"locked; rule 3 will judge {pairs} pairs")


def forecasts(sets: Sets, raw: Path) -> list[str]:
    """Forecasts without (k0) and with the filter (k3), in the units of the targets."""
    have = []
    for m in MODELS:
        path = raw / f"raw_{m}.npz"
        z = np.load(path) if path.exists() else None
        if z is None or any(f"{s}__k{k}" not in z.files for s in sets for k in (0, K)):
            print(f"{m}: no forecasts, or not all")
            continue
        for s, d in sets.items():
            a, e, scale = whiten_context(d["x"], K)
            nothing = np.zeros((len(d["x"]), 1))
            for k, c in ((0, (d["x"], nothing)), (K, (e, nothing, a, d["x"], scale))):
                d[f"{m} k{k}"] = undo(k, c, z[f"{s}__k{k}"].astype(np.float64))
        have.append(m)
    return have


def report(sets: Sets, models: list[str], locked: dict[str, Any]) -> dict[str, Any]:
    rho, out = locked["resolution"], {"models": models}
    cases: dict[int, dict[str, bool]] = {r: {} for r in range(1, 6)}
    old: dict[str, bool] = {}
    for s, d in sets.items():
        g = Groups(d["group"])
        for m in models:
            pair, e0, e3 = f"{s} {m}", *((d[f"{m} k{k}"] - d["y"]) ** 2 for k in (0, K))
            gates = {"0.3": TAU, "resolution": rho[m]}
            use = {lab: d["guard"] & (d["share"] < t) for lab, t in gates.items()}
            error = {lab: np.where(o, e3, e0) for lab, o in use.items()}
            row: dict[str, Any] = {}
            if s in REAL:
                for lab, e in error.items():
                    row[f"all steps, {lab}"] = ratio(e.mean(1), e0.mean(1), g)
                    row[f"steps 1-4, {lab}"] = ratio(e[:, :4].mean(1), e0[:, :4].mean(1), g)
                    row[f"typical, step 1, {lab}"] = typical(e[:, 0], e0[:, 0], g)
                row["never open"] = not bool(use["resolution"].any())  # counted afterwards
                cases[1][pair] = row["all steps, resolution"][2] < 1.05
                cases[2][pair] = row["steps 1-4, resolution"][2] < 1.05
                old[pair] = row["all steps, 0.3"][2] < 1.05
                o = use["resolution"][:, 0]
                if m in locked["sets"][s]["judged by rule 3"]:
                    row["typical, step 1, where open"] = typical(
                        e3[o, 0], e0[o, 0], Groups(d["group"][o])
                    )
                    cases[3][pair] = row["typical, step 1, where open"][2] < 1
            else:
                h = np.array(STEPS) - 1
                raw = 100.0 * (e0 > d["v"])[:, h]
                row["failures, unfiltered"] = raw.mean(0).tolist()
                for lab, e in error.items():
                    f = 100.0 * (e > d["v"])[:, h]
                    row[f"failures, {lab}"] = f.mean(0).tolist()
                    row[f"change, {lab}"] = [
                        g.interval(lambda i, c=f[:, j] - raw[:, j]: float(c[i].mean()))  # type: ignore[misc]
                        for j in range(len(h))
                    ]
                change = row["change, resolution"]
                cases[4][pair] = all(v[2] < 1 for v in change)
                if s == "tail":
                    cases[5][pair] = change[0][2] < 0
            out[pair] = row
    names = ("no harm, all steps", "no harm, steps 1-4", "help where open", "AR tasks", "repair")
    share = {1: 0.95, 2: 0.9, 3: 0.9, 4: 1.0, 5: 1.0}
    print("\nrule                     cases held")
    for (r, c), name in zip(cases.items(), names, strict=True):
        held, missed = sum(c.values()), [k for k, ok in c.items() if not ok]
        met = len(models) == len(MODELS) and held >= share[r] * len(c) > 0
        out[f"rule {r}"] = {"held": held, "cases": len(c), "met": bool(met), "missed": missed}
        print(f"  {r}. {name:20s} {held:3d} of {len(c):3d}  {'MET' if met else 'NOT MET'}  "
              f"missed: {', '.join(missed) or '-'}")  # fmt: skip
    harmed = [k for k, ok in old.items() if not ok]
    met = len(harmed) >= max(5, len(out["rule 1"]["missed"]) + 1)
    out["rule 6"] = {"missed by the gate at 0.3": harmed, "met": met}
    print(f"  6. {'the test can fail':20s} gate at 0.3 misses {len(harmed)}  "
          f"{'MET' if met else 'NOT MET'}")  # fmt: skip
    return out


def show(out: dict[str, Any], sets: Sets) -> None:
    def cell(v: list[float]) -> str:
        return f"{v[0]:.3g} [{v[1]:.3g}, {v[2]:.3g}]"

    print("\nmean squared error, all steps: gate at 0.3 | at the resolution || steps 1-4: the same "
          "|| typical, step 1, where open")  # fmt: skip
    for s in REAL:
        for m in out["models"]:
            r = out[f"{s} {m}"]
            v = [
                cell(r[f"{b}, {g}"])
                for b in ("all steps", "steps 1-4")
                for g in ("0.3", "resolution")
            ]
            last = r.get("typical, step 1, where open")
            print(f"{s:14s}{m:13s}", " | ".join(v), "||", cell(last) if last else "-")
    print(
        "\nAR tasks, failures (%) at h =", *STEPS, ": unfiltered | gate at 0.3 | at the resolution"
    )
    for s in SYNTHETIC:
        for m in out["models"]:
            r = out[f"{s} {m}"]
            v = [" ".join(f"{x:5.1f}" for x in r[f"failures, {g}"])
                 for g in ("unfiltered", "0.3", "resolution")]  # fmt: skip
            print(f"{s:10s}{m:13s}", " | ".join(v))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=FOLDER, help="fresh.npz, made.npz, lock.json")
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--raw", type=Path, default=FOLDER / "raw")
    ap.add_argument("--out", type=Path, default=Path("results/gate_test.json"))
    args = ap.parse_args()
    sets = load(args.data)
    if args.lock:
        lock(sets, args.data)
        return
    locked = json.loads((args.data / "lock.json").read_text())
    if digest(sets) != locked["sha256 of the windows"] or locked["resolution"] != resolutions():
        raise ValueError("these are not the locked data")
    out = report(sets, forecasts(sets, args.raw), locked)
    show(out, sets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
