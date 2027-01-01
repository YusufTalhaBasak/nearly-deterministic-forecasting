"""Where does the error on nearly deterministic series come from?

1. Parts.  As in ``spectral_gain.py`` the one-step predictions of a model at 192 positions are
   regressed on the last 8 samples.  The error splits into the part along directions of the lag
   covariance with eigenvalue below a cutoff, the part along the other directions, and the part that
   no fixed filter describes.  Reported: the share of each in the squared error, and the share of
   tasks whose mean squared error exceeds the noise variance after one part is removed.  Shares are
   averaged over tasks.  The public models see a sliding window of 256 samples that ends right
   before the predicted sample (the last one predicted is x[LENGTH - 1], as in
   ``foundation_prewhiten.py``), our networks a growing prefix of 64 to 255 samples.
2. Size.  Filtering the context leaves the noise as it is and shrinks the input.  Reported: median
   input power and median squared error for k = 0 .. 3 on the 500 hard tasks.

Computed after the results of ``foundation_prewhiten.py`` were known.

    PYTHONPATH=src python scripts/foundation_error_parts.py
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from foundation_horizon import MODELS, whiten_context
from foundation_prewhiten import LENGTH
from nearly_deterministic.ar import ar_autocovariance
from nearly_deterministic.training import load_model

P, POSITIONS = 8, 192
BANDS = (1e-4, 1e-2)
PARTS = ("below 1e-4", "1e-4 to 1e-2", "above 1e-2", "no fixed filter")


def split(f: np.ndarray, x: np.ndarray, a: np.ndarray, s2: np.ndarray, end: int) -> dict[str, Any]:
    """Parts of the error of predictions f of x[end - 192 : end], for each cutoff."""
    n = len(x)
    r = np.stack([ar_autocovariance(a[i], float(s2[i]), P) for i in range(n)])
    lam, q = np.linalg.eigh(r[:, np.abs(np.subtract.outer(np.arange(P), np.arange(P)))])
    pos = np.arange(end - POSITIONS, end)
    z = np.stack([x[:, pos - 1 - k] for k in range(P)], -1)
    best = np.einsum("ntk,nk->nt", z, -a[:, 1 : P + 1])
    score = np.einsum("ntk,nki->nti", z, q)

    def fails(e: np.ndarray) -> float:
        return float(((e**2).mean(1) > s2).mean())

    w = np.stack([np.linalg.lstsq(z[i], f[i], rcond=None)[0] for i in range(n)])
    rest = f - np.einsum("ntk,nk->nt", z, w)
    dc = np.einsum("nki,nk->ni", q, w + a[:, 1 : P + 1])
    e = f - best
    row: dict[str, Any] = {"failures": fails(e)}
    for cut in (1e-4, 1e-3, 1e-2):
        weak = np.einsum("nti,ni->nt", score, dc * (lam < cut))
        strong = np.einsum("nti,ni->nt", score, dc * (lam >= cut))
        part = np.stack([(v**2).mean(1) for v in (weak, strong, rest)])
        row[f"below {cut:g}"] = {
            "share": float((part[0] / part.sum(0)).mean()),
            "failures if removed": fails(e - weak),
        }
    edges = (0.0, *BANDS, np.inf)
    along = [
        np.einsum("nti,ni->nt", score, dc * ((lam >= lo) & (lam < hi)))
        for lo, hi in itertools.pairwise(edges)
    ]
    part = np.stack([(v**2).mean(1) for v in (*along, rest)])
    row["mean shares"] = dict(zip(PARTS, (part / part.sum(0)).mean(1).tolist(), strict=True))
    return row


def parts(d: dict[str, np.ndarray], models: Path) -> dict[str, Any]:
    n = len(d["gain__chronos-2"])
    x, a, s2 = d["tail__x"][:n], d["tail__a"][:n], d["tail__s2"][:n]
    out: dict[str, Any] = {"tasks": n}
    for m in MODELS:
        out[m] = split(d[f"gain__{m}"], x, a, s2, LENGTH)
    seeds = []
    for i in range(3):
        model, _ = load_model(models / f"gpt_eta_L6d512_s{i}")
        with torch.no_grad():
            f = [
                model.float().eval()(torch.tensor(x[j : j + 50, :256], dtype=torch.float32)).numpy()
                for j in range(0, n, 50)
            ]
        # the output at position t - 1 predicts sample t
        seeds.append(split(np.concatenate(f)[:, 63:255].astype(np.float64), x, a, s2, 256))
        out[f"ours s{i}"] = seeds[-1]
    out["ours"] = {
        "mean shares": {k: float(np.mean([s["mean shares"][k] for s in seeds])) for k in PARTS},
        "failures": float(np.mean([s["failures"] for s in seeds])),
        **{
            cut: {
                k: float(np.mean([s[cut][k] for s in seeds]))
                for k in ("share", "failures if removed")
            }
            for cut in ("below 0.0001", "below 0.001", "below 0.01")
        },
    }
    return out


def size(d: dict[str, np.ndarray]) -> dict[str, Any]:
    x, t, s2 = d["tail__x"][:, LENGTH - 256 : LENGTH], d["tail__target"], d["tail__s2"]
    power = [(x**2).mean(1), *(whiten_context(x, k)[2] ** 2 for k in (1, 2, 3))]
    out: dict[str, Any] = {
        "median noise": float(np.median(s2)),
        "median input power, k = 0..3": [float(np.median(p)) for p in power],
    }
    for m in MODELS:
        e = [float(np.median((d[f"tail_n256__{m}__k{k}"] - t) ** 2)) for k in range(4)]
        out[m] = {"median squared error, k = 0..3": e, "falls by": e[0] / e[3]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", type=Path, default=Path("runs"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    d = dict(np.load("experiments/foundation/foundation.npz"))
    out = {"parts": parts(d, args.models), "size": size(d)}
    Path("results/foundation_error_parts.json").write_text(json.dumps(out, indent=1))
    for m, row in out["parts"].items():
        if isinstance(row, dict):
            print(m, json.dumps(row))


if __name__ == "__main__":
    main()
