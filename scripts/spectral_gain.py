"""Which directions of the lag covariance does a trained network use?

For each fresh task the network's one-step predictions at positions 64..255 are regressed on the
last 8 samples; the resulting filter is projected on the eigenvectors u_i of the true 8 x 8 lag
covariance and divided by the true filter's projection.  A gain of 1 means that the direction is
used as it should be, 0 that it is ignored.  Reported: the median gain by eigenvalue band
(components with |w_i| > 0.1) for each network and for Burg-8 fitted on the same prefixes, and a
two-way table by eigenvalue and by the component's true strength w_i^2 lambda_i / sigma^2, which
tells an absolute threshold from neglect of components that hardly matter.

    PYTHONPATH=src python scripts/spectral_gain.py
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nearly_deterministic.ar import batch_autocovariance, sample_ar_batch, sample_tail_batch
from nearly_deterministic.estimators import burg, predict_next
from nearly_deterministic.training import RunConfig, load_model, predict_all

RUNS = {
    "60k s0": "gpt_eta_L6d512_s0",
    "60k s1": "gpt_eta_L6d512_s1",
    "60k s2": "gpt_eta_L6d512_s2",
    "120k s0": "gpt_eta_L6d512x120k_s0",
    "log-eta fp32 s0": "gpt_logeta_L6d512fp32_s0",
    "width 128 s0": "gpt_eta_L6d128_s0",
    "width 256 s0": "gpt_eta_L6long_s0",
    "error feedback s0": "gpt_eta_L6d512refine_s0",
}
P, T0, T1 = 8, 64, 256
BANDS = [float(z) for z in 10.0 ** np.arange(-8, 2)]
STRENGTH = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", type=int, default=300)
    ap.add_argument("--models", type=Path, default=Path("runs"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    data = RunConfig.from_json("configs/gpt_eta_L6_long.json").data
    tail = sample_tail_batch(data, args.tasks, 257, 1e-3, rng=[2026, 12, 31])
    b = sample_ar_batch(data, 4000, 257, rng=[2026, 12, 32])
    r_b = batch_autocovariance(b, P)
    sets = [(tail.x, tail.noise_var, batch_autocovariance(tail, P))]
    for lo, hi in ((1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 2.0)):
        i = np.flatnonzero((b.noise_var >= lo) & (b.noise_var < hi))[: args.tasks]
        sets.append((b.x[i], b.noise_var[i], r_b[i]))
    x = np.concatenate([s[0] for s in sets])
    s2 = np.concatenate([s[1] for s in sets])
    r = np.concatenate([s[2] for s in sets])
    is_tail = np.arange(len(x)) < args.tasks
    cov = r[:, np.abs(np.subtract.outer(np.arange(P), np.arange(P)))]
    w = np.linalg.solve(cov + 1e-14 * np.eye(P), r[:, 1 : P + 1, None])[..., 0]
    lam, q = np.linalg.eigh(cov)
    c = np.einsum("nij,ni->nj", q, w)
    lags = np.stack([x[:, T0 - 1 - k : T1 - 1 - k] for k in range(P)], -1)

    def gain(f: np.ndarray) -> np.ndarray:
        wn = np.stack([np.linalg.lstsq(lags[i], f[i], rcond=None)[0] for i in range(len(f))])
        return np.asarray(np.einsum("nij,ni->nj", q[: len(f)], wn) / c[: len(f)])

    def by_band(g: np.ndarray) -> list[float]:
        t = args.tasks
        keep = np.abs(c[:t]) > 0.1
        return [
            float(np.median(g[:t][(lam[:t] >= lo) & (lam[:t] < hi) & keep]))
            for lo, hi in itertools.pairwise(BANDS)
        ]

    xt = x[is_tail]
    f_burg = np.stack([predict_next(xt[:, :n], burg(xt[:, :n], P)) for n in range(T0, T1)], 1)
    out: dict[str, Any] = {"bands": BANDS, "tail": {"Burg-8": by_band(gain(f_burg))}}
    pooled = []
    for label, run in RUNS.items():
        model, _ = load_model(args.models / run)
        f = predict_all(model.float(), x[:, : T1 - 1 + 1], torch.device("cpu"), chunk=60)
        g = gain(f[:, T0 - 1 : T1 - 1])
        out["tail"][label] = by_band(g)
        if label.startswith("60k"):
            pooled.append(g)
        print(label, np.round(out["tail"][label], 2), flush=True)
    g3 = np.stack(pooled)
    strength = c**2 * lam / s2[:, None]
    table = []
    for lo, hi in itertools.pairwise(BANDS):
        row: list[float | None] = []
        for a, z in itertools.pairwise(STRENGTH):
            m = (lam >= lo) & (lam < hi) & (strength >= a) & (strength < z)
            row.append(float(np.median(g3[:, m])) if m.sum() >= 10 else None)
        table.append(row)
    out["strength_bands"], out["gain_by_eigenvalue_and_strength"] = STRENGTH, table
    Path("results/spectral_gain.json").write_text(json.dumps(out, indent=1))
    print("Burg-8", np.round(out["tail"]["Burg-8"], 2))


if __name__ == "__main__":
    main()
