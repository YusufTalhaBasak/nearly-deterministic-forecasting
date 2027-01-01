"""Speech again, with windows standardised by their context alone.

The speech windows of both rounds were standardised by the mean and standard deviation of 256
samples: the context (192) and the 64 samples after it.  This uses the future.  Here the same
windows are standardised by the 192 samples of the context.  Everything else stays as it was:
Burg-3, the gate at 0.3 and at the resolution, the guard, the seven models, the measure (median
ratio of squared errors at the first step, 95 % interval over speakers) and the windows of each
model (both rounds for the first four, the second round for the three added later).

Fixed before these forecasts: the numbers replace the earlier ones in the paper, whatever they are,
and rule 5 (interval below 1 at 16 kHz) is judged again for each model and reported.

    python scripts/speech_context_only.py contexts     # writes experiments/speech/contexts.npz
    python scripts/speech_context_only.py report       # reads experiments/speech/raw/raw_*.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from burg_on_confirm import burg_mdl
from foundation_confirm import SPEECH, gate, guard
from foundation_horizon import N_REAL, horizon_variance, run_forward, whiten_context
from foundation_prewhiten import select_windows

HOME = Path("experiments/speech")
WINDOWS = Path("experiments/real_windows/real_windows.npz")
FIRST = ("chronos-bolt", "chronos-2", "timesfm-2.5", "chronos-3")
MODELS = ("toto-2", "chronos-3", "timesfm-2.5", "tirex", "moirai-2", "chronos-2", "chronos-bolt")
H, K, DRAWS = 64, 3, 2000


def windows(name: str, second: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Context and target in units of the context, and the speaker of each window."""
    w = np.load(WINDOWS)
    group = w[f"{name}__group"]
    rest = np.setdiff1d(np.arange(len(group)), select_windows(group))
    i = rest[select_windows(group[rest])]
    i = np.setdiff1d(rest, i) if second else i
    x = w[f"{name}__x"][i].astype(float)
    c = x[:, :N_REAL]
    x = (x - c.mean(1, keepdims=True)) / c.std(1, keepdims=True)
    return x[:, :N_REAL], x[:, N_REAL : N_REAL + H], group[i]


def contexts() -> None:
    out: dict[str, Any] = {}
    for name in SPEECH:
        for r in (1, 2):
            x = windows(name, r == 2)[0]
            for k, c in (("k0", x), ("k3", whiten_context(x, K)[1])):
                out[f"{r}_{name}__{k}"], out[f"{r}_{name}__{k}__h"] = c.astype(np.float32), H
    HOME.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(HOME / "contexts.npz", **out)
    print({k: v.shape for k, v in out.items() if not k.endswith("__h")})


def interval(ratio: np.ndarray, group: np.ndarray) -> list[float]:
    """Median of the ratios with a 95 % interval over speakers."""
    rng = np.random.default_rng(0)
    parts = [ratio[group == g] for g in np.unique(group)]
    draws = [
        np.median(np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))]))
        for _ in range(DRAWS)
    ]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(np.median(ratio)), float(lo), float(hi)]


def stored(name: str, r: int) -> dict[str, np.ndarray]:
    """The arrays of one speech set in the form of the stored rounds, from the new forecasts.

    The models added after the second round have the windows of the second round only."""
    x, target, group = windows(name, r == 2)
    a, _, s = whiten_context(x, K)
    b, _ = burg_mdl(x, 24)
    nothing = np.zeros((len(x), H))
    out = {
        "x": x, "target": target, "group": group, "open": gate(x, H) & guard(x),
        "burg": run_forward(b, x, nothing), "filter3": run_forward(a, x, nothing),
    }  # fmt: skip
    for m in MODELS if r == 2 else FIRST:
        z = np.load(HOME / "raw" / f"raw_{m}.npz")
        key = f"{r}_{name}__k"
        out[f"{m}__k0"] = z[f"{key}0"].astype(float)
        out[f"{m}__k3"] = run_forward(a, x, s[:, None] * z[f"{key}3"].astype(float))
        out[f"{m}__q0"] = z[f"{key}0__q"].astype(float)
        q = z[f"{key}3__q"].astype(float)
        out[f"{m}__q3"] = np.stack(
            [run_forward(a, x, s[:, None] * q[:, j : j + 1])[:, 0] for j in range(q.shape[1])], 1
        )
    return {f"{name}__{k}": v for k, v in out.items()}


def replace_speech(rounds: dict[int, dict[str, np.ndarray]]) -> None:
    """Put the new speech data in the place of the old, in the rounds as they are in memory."""
    for r, d in rounds.items():
        for name in SPEECH:
            for k in [k for k in d if k.startswith(name)]:
                del d[k]
            d.update(stored(name, r))


def rule_5() -> dict[str, dict[str, bool]]:
    """Rule 5 for the cases of each round: is the interval of the first step below 1?"""
    out: dict[str, dict[str, bool]] = {"first": {}, "second": {}, "added": {}}
    for r, name in ((1, "speech_r8000"), (1, "speech_r16000"), (2, "speech_r16000")):
        d = stored(name, r)
        t = d[f"{name}__target"][:, 0]
        for m in MODELS if r == 2 else FIRST:
            raw = d[f"{name}__{m}__k0"][:, 0]
            f = np.where(d[f"{name}__open"][:, 0], d[f"{name}__{m}__k3"][:, 0], raw)
            v = interval(((f - t) ** 2 + 1e-12) / ((raw - t) ** 2 + 1e-12), d[f"{name}__group"])
            part = "first" if r == 1 else "second" if m in FIRST else "added"
            out[part][f"{name} {m}"] = v[2] < 1
            print(f"rule 5, {part:6s} {name} {m:13s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.4f}]")
    return out


def report() -> None:
    lock = json.loads(Path("configs/gate_lock.json").read_text())["resolution"]
    out: dict[str, Any] = {}
    for name in SPEECH:
        for m in MODELS:
            raw = np.load(HOME / "raw" / f"raw_{m}.npz")
            cols: dict[str, list[np.ndarray]] = {k: [] for k in ("e0", "0.3", "resolution", "g")}
            for r in (1, 2) if m in FIRST else (2,):
                x, t, group = windows(name, r == 2)
                a, _, s = whiten_context(x, K)
                f0 = raw[f"{r}_{name}__k0"].astype(float)
                f3 = run_forward(a, x, s[:, None] * raw[f"{r}_{name}__k3"].astype(float))
                a8, _, s8 = whiten_context(x, 8)
                w = horizon_variance(a8, s8**2, H) / (x**2).mean(1)[:, None]
                cols["g"].append(group)
                cols["e0"].append((f0 - t) ** 2)
                cols["0.3"].append((np.where(gate(x, H) & guard(x), f3, f0) - t) ** 2)
                cols["resolution"].append((np.where((w < lock[m]) & guard(x), f3, f0) - t) ** 2)
            c = {k: np.concatenate(v) for k, v in cols.items()}
            for g in ("0.3", "resolution"):
                ratio = (c[g][:, 0] + 1e-14) / (c["e0"][:, 0] + 1e-14)
                out[f"{name} {m} {g}"] = {
                    "windows": len(ratio),
                    "typical, step 1": interval(ratio, c["g"]),
                    "mean squared error, step 1": float(c[g][:, 0].mean() / c["e0"][:, 0].mean()),
                    "typical, steps 2-4": float(
                        np.median(c[g][:, 1:4].mean(1) / c["e0"][:, 1:4].mean(1))
                    ),
                }
                v = out[f"{name} {m} {g}"]["typical, step 1"]
                print(f"{name} {m:13s} gate {g:10s} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]")
    out["rule 5"] = rule_5()
    Path("results/speech_context_only.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"contexts": contexts, "report": report}[sys.argv[1]]()
