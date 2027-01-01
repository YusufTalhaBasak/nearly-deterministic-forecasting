"""Apply the pre-stated rules of ``foundation_horizon.py`` to its results.

* tail, prior, resonant: share of tasks whose excess error h steps ahead is above V_h, for the raw
  model, the pre-whitened model and the filter alone, with paired bootstrap intervals (tasks);
* ett: ratio of mean squared errors, all steps, with the 28 channels resampled;
* speech and EEG: median per-window ratio of squared errors in blocks of the horizon, speakers or
  subjects resampled.

Not among the pre-stated rules, and added after the results above were seen (``gated``): the filter
is used only where a Burg-8 fit of the context calls the future predictable.  "context" applies the
gate of an earlier experiment (one-step variance below 3e-3 of the signal's, a threshold set
earlier on other tasks) to the whole forecast.  "step" uses the filtered forecast h steps ahead only
where the fitted model's h-step variance is below 0.3 of the signal's; 0.3 was picked on these data.

    PYTHONPATH=src python scripts/foundation_horizon_report.py \\
        --windows experiments/real_windows/real_windows.npz --ett ETT-small
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foundation_horizon import horizon_variance, make_sets, whiten_context

MODELS = ("chronos-bolt", "chronos-2", "timesfm-2.5", "chronos-3")
REAL = ("speech_r8000", "speech_r16000", "eeg_eyes_open", "eeg_eyes_closed")
STEPS = (1, 2, 4, 8, 16, 32, 64)
KS = (1, 2, 3)


def synthetic(d: Any, s: str, rng: np.random.Generator) -> dict[str, Any]:
    t, v = d[f"{s}__target"], d[f"{s}__v"]
    h = np.array(STEPS) - 1
    draws = rng.integers(0, len(t), (4000, len(t)))

    def eps(key: str) -> np.ndarray:
        return np.asarray(((d[f"{s}__{key}"] - t) ** 2 / v)[:, h])

    out: dict[str, Any] = {"median V_h": np.median(v[:, h], 0).tolist()}
    out |= {f"filter{k}": {"fail": (eps(f"filter{k}") > 1).mean(0).tolist()} for k in KS}
    for m in MODELS:
        raw = eps(f"{m}__k0") > 1
        out[f"{m} k0"] = {"fail": raw.mean(0).tolist()}
        for k in KS:
            bad = eps(f"{m}__k{k}") > 1
            row: dict[str, Any] = {"fail": bad.mean(0).tolist()}
            for ref, b in (("vs raw", raw), ("vs filter", eps(f"filter{k}") > 1)):
                z = bad.astype(float) - b
                row[ref] = np.percentile(z[draws].mean(1), [2.5, 97.5], axis=0).T.tolist()
            row["repairs"] = [
                a[1] < 0 and b[1] < 0 for a, b in zip(row["vs raw"], row["vs filter"], strict=True)
            ]
            row["harms"] = [a[0] > 0 for a in row["vs raw"]]
            out[f"{m} k{k}"] = row
    return out


def ett(d: Any, rng: np.random.Generator) -> dict[str, Any]:
    t, g = d["ett__target"], d["ett__group"]
    channels = np.unique(g)
    draws = rng.integers(0, len(channels), (4000, len(channels)))

    def by_channel(key: str) -> np.ndarray:
        se = ((d[f"ett__{key}"] - t) ** 2).mean(1)
        return np.array([se[g == c].mean() for c in channels])

    out: dict[str, Any] = {f"filter{k}": {"mse": by_channel(f"filter{k}").mean()} for k in KS}
    for m in MODELS:
        raw = by_channel(f"{m}__k0")
        out[f"{m} k0"] = {"mse": raw.mean()}
        for k in KS:
            z = by_channel(f"{m}__k{k}")
            bs = z[draws].mean(1) / raw[draws].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out[f"{m} k{k}"] = {
                "mse": z.mean(),
                "ratio": [z.mean() / raw.mean(), lo, hi],
                "median channel ratio": np.median(z / raw),
                "harmless": bool(hi < 1.05),
            }
    return out


def real(d: Any, s: str, rng: np.random.Generator) -> dict[str, Any]:
    t, g = d[f"{s}__target"], d[f"{s}__group"]
    groups = [np.flatnonzero(g == j) for j in np.unique(g)]
    draws = rng.integers(0, len(groups), (2000, len(groups)))
    blocks = ((0, 1), (1, 4), (4, 16), (16, 64))

    def se(key: str) -> np.ndarray:
        e = (d[f"{s}__{key}"] - t) ** 2
        return np.stack([e[:, a:b].mean(1) for a, b in blocks], 1) + 1e-12

    out: dict[str, Any] = {"blocks of steps": blocks}
    for m in MODELS:
        raw = se(f"{m}__k0")
        for k in KS:
            row = {}
            for ref, b in (("over raw", raw), ("over filter", se(f"filter{k}"))):
                z = np.log(se(f"{m}__k{k}") / b)
                bs = [np.median(z[np.concatenate([groups[j] for j in i])], 0) for i in draws]
                lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
                row[ref] = np.exp(np.stack([np.median(z, 0), lo, hi], 1)).tolist()
            out[f"{m} k{k}"] = row
    return out


def gated(d: Any, windows: Path, folder: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The results with the raw forecast wherever the gate is shut, and how often it is open."""
    sets, same = make_sets(windows, folder, None)
    out: dict[str, Any] = {"context": dict(d), "step": dict(d)}
    share: dict[str, Any] = {}
    for s, (x, horizon) in sets.items():
        if f"{s}__x" in d:  # a few resonant tasks depend on the processor's rounding
            x = d[f"{s}__x"]
        else:
            assert np.allclose(same[f"{s}__target"], d[f"{s}__target"])
        x = x - x.mean(1, keepdims=True) if s == "ett" else x
        a, _, scale = whiten_context(x, 8)
        rel = horizon_variance(a, scale**2, horizon) / (x**2).mean(1)[:, None]
        is_open = {"context": np.repeat(rel[:, :1] < 3e-3, horizon, 1), "step": rel < 0.3}
        share[s] = {g: o.mean(0)[np.array(STEPS) - 1].tolist() for g, o in is_open.items()}
        for gate, o in is_open.items():
            for m in MODELS:
                for k in KS:
                    key = f"{s}__{m}__k{k}"
                    out[gate][key] = np.where(o, d[key], d[f"{s}__{m}__k0"])
    return out, share


def show(out: dict[str, Any]) -> None:
    for s in ("tail", "resonant", "prior"):
        print(f"\n{s}: excess error > V_h (%) at h =", *STEPS, "  * repairs, ! harms")
        print("  median V_h      ", *(f"{v:7.3f} " for v in out[s]["median V_h"]))
        for name, row in out[s].items():
            if name != "median V_h":
                fix = row.get("repairs", [False] * len(STEPS))
                hurt = row.get("harms", [False] * len(STEPS))
                marks = ["*" if a else "!" if b else " " for a, b in zip(fix, hurt, strict=True)]
                cells = (f"{100 * f:7.1f}{c}" for f, c in zip(row["fail"], marks, strict=True))
                print(f"  {name:16s}", *cells)
    print("\nett")
    for name, row in out["ett"].items():
        cells = (f"{a} {np.array2string(np.asarray(b), precision=3)}" for a, b in row.items())
        print(f"  {name:16s}", "  ".join(cells))
    for s in REAL:
        print(f"\n{s}: median ratio [95 %] for steps 1, 2-4, 5-16, 17-64")
        for name, row in out[s].items():
            for ref, val in row.items() if isinstance(row, dict) else ():
                cells = (f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in val)
                print(f"  {name:16s}{ref:12s}", "  ".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--ett", type=Path, required=True)
    args = ap.parse_args()
    d = dict(np.load("experiments/foundation/horizon.npz"))
    versions, share = gated(d, args.windows, args.ett)
    full: dict[str, Any] = {"gate open": share}
    for name, v in {"always": d, **versions}.items():
        rng = np.random.default_rng(0)
        out: dict[str, Any] = {s: synthetic(v, s, rng) for s in ("tail", "resonant", "prior")}
        out["ett"] = ett(v, rng)
        out |= {s: real(v, s, rng) for s in REAL}
        full[name] = out
        print(f"\n######## filter used: {name}")
        show(out)
    print("\nshare of windows with the gate open at h =", *STEPS)
    for s, row in share.items():
        print(f"  {s:16s}", {g: np.round(o, 3).tolist() for g, o in row.items()})
    Path("results/foundation_horizon_report.json").write_text(json.dumps(full, indent=1))


if __name__ == "__main__":
    main()
