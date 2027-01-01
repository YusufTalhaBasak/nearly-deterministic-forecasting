"""Does a larger model fail less on nearly deterministic series?  Three families of public models.

Toto 2.0 (five sizes, 4 M to 2.5 B parameters), Chronos-3 (five, 25 M to 1.5 B) and Chronos-Bolt
(four, 9 M to 205 M), each on the 2 000 hard tasks and the 2 000 tasks from the prior of the two
confirmation rounds, one to 64 steps ahead, unfiltered and with k = 2 and 3 coefficients.  The base
sizes are those of the paper and are not run again.

What is reported was fixed before the run:

1. failures on hard tasks one step ahead, unfiltered and with k = 3, for every size;
2. the resolution (noise share below which the typical forecast fails) for every size, and for every
   family the slope of log10 resolution on log10 parameters, with a 95 % interval over tasks;
3. how many times more parameters halve the failures of the largest model, if the trend of the
   family between its smallest and its largest size went on.

Size *solves* the problem if the largest model of a family fails on less than 5 % of the hard tasks
without a filter.  Size *helps* if the interval of the slope lies below zero.  Both outcomes go into
the paper.

    # forecasts, in the environment of each model:
    python scripts/foundation_raw.py --model toto-2-4m --contexts contexts.npz \\
        --out raw_toto-2-4m.npz --sets 1_tail 1_prior 2_tail 2_prior
    # the report:
    python scripts/scaling_report.py --raw experiments/scaling --base experiments/foundation_more
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from foundation_more import FIRST, KS, ROUNDS, contexts_of, one_step, undo
from paper_numbers import resolution

FAMILIES = {  # sizes in million parameters, as published
    "Toto 2.0": {
        "toto-2-4m": 4.0, "toto-2-22m": 22.0, "toto-2": 313.0, "toto-2-1b": 1000.0,
        "toto-2-2.5b": 2500.0,
    },
    "Chronos-3": {
        "chronos-3-tiny": 25.0, "chronos-3-mini": 46.0, "chronos-3-small": 156.0,
        "chronos-3": 473.0, "chronos-3-large": 1500.0,
    },
    "Chronos-Bolt": {
        "chronos-bolt-tiny": 9.0, "chronos-bolt-mini": 21.0, "chronos-bolt-small": 48.0,
        "chronos-bolt": 205.0,
    },
}  # fmt: skip
DRAWS = 1000


def add_forecasts(rounds: dict[int, dict[str, np.ndarray]], m: str, raw: Path) -> float | None:
    """Put the forecasts of one model next to the tasks; returns its counted size in millions."""
    z = np.load(raw)
    for r, d in rounds.items():
        for s in FIRST:
            for k, c in contexts_of(d[f"{s}__x"], False).items():
                f = undo(k, c, z[f"{r}_{s}__k{k}"].astype(np.float64))
                d[f"{s}__{m}__k{k}"] = f.astype(np.float32)
    return float(z["parameters"]) / 1e6 if "parameters" in z.files else None


def errors(rounds: dict[int, dict[str, np.ndarray]], m: str) -> tuple[np.ndarray, np.ndarray]:
    """Noise share and relative error of the unfiltered model on all tasks."""
    share, error = [], []
    for d in rounds.values():
        for s in FIRST:
            power = (d[f"{s}__x"] ** 2).mean(1)
            e = (d[f"{s}__{m}__k0"][:, 0] - d[f"{s}__target"][:, 0]) ** 2
            share.append(d[f"{s}__v"][:, 0] / power)
            error.append(e / power)
    return np.concatenate(share), np.concatenate(error)


def slope_of(size: np.ndarray, res: np.ndarray) -> float:
    return float(np.polyfit(np.log10(size), np.log10(np.maximum(res, 1e-8)), 1)[0])


def family(rounds: dict[int, dict[str, np.ndarray]], sizes: dict[str, float]) -> dict[str, Any]:
    have = [m for m in sizes if f"tail__{m}__k0" in rounds[1]]
    out: dict[str, Any] = {"models": {}}
    for m in have:
        n = one_step(rounds, m)
        keep = [f"failures k={k}" for k in KS] + [f"total over best k={k}" for k in KS]
        out["models"][m] = {"parameters (M)": sizes[m], "resolution": n["resolution"]}
        out["models"][m] |= {k: n[k] for k in keep}
    if len(have) < 2:
        return out
    size = np.array([sizes[m] for m in have])
    pairs = [errors(rounds, m) for m in have]
    res = np.array([out["models"][m]["resolution"] for m in have])
    rng = np.random.default_rng(0)
    slopes = []
    for _ in range(DRAWS):  # the same tasks for all sizes
        i = rng.integers(0, len(pairs[0][0]), len(pairs[0][0]))
        slopes.append(slope_of(size, np.array([resolution(x[i], e[i]) for x, e in pairs])))
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    out["slope of the resolution"] = [slope_of(size, res), float(lo), float(hi)]
    first, last = (out["models"][have[i]]["failures k=0"] for i in (0, -1))
    trend = np.log2(last / first) / np.log10(size[-1] / size[0])  # halvings per decade, negative
    out["size factor that halves the failures"] = float(10 ** (-1 / trend)) if trend < 0 else None
    out["size helps"] = bool(hi < 0)
    out["size solves it"] = bool(last < 5)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("experiments/scaling"))
    ap.add_argument("--base", type=Path, default=Path("experiments/foundation_more"))
    ap.add_argument("--out", type=Path, default=Path("results/scaling.json"))
    args = ap.parse_args()
    rounds = {r: dict(np.load(p)) for r, p in ROUNDS.items()}
    out: dict[str, Any] = {}
    for name, sizes in FAMILIES.items():
        for m in sizes:
            files = [p / f"raw_{m}.npz" for p in (args.raw, args.base)]
            file = next((f for f in files if f.exists()), None)
            if file is None:
                print(f"{m}: no forecasts yet")
                continue
            counted = add_forecasts(rounds, m, file)
            if counted is not None and not 0.7 < counted / sizes[m] < 1.4:
                raise ValueError(f"{m}: {counted:.0f} M parameters, expected {sizes[m]:.0f} M")
        out[name] = family(rounds, sizes)
        print(
            f"\n{name}\n  model                 M params  failures k=0, 2, 3 (%)   resolution  cost"
        )
        for m, v in out[name]["models"].items():
            fails = "  ".join(f"{v[f'failures k={k}']:5.1f}" for k in KS)
            print(f"  {m:20s} {v['parameters (M)']:9.0f}  {fails}         "
                  f"{v['resolution']:.1e}  {v['total over best k=0']:.2f}")  # fmt: skip
        for k, value in out[name].items():
            if k != "models":
                print(f"  {k}: {value}")
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
