"""The nearly deterministic tail on a ten times larger sample, and is it a loss artefact?

The usual test set holds only 54 tasks with sigma^2 < 1e-3, exactly the tasks whose weight the
training loss caps (1 / max(sigma^2, 1e-3)). This script draws fresh tasks from the same prior
until it has ``--tasks`` of them and scores the width-512 models: the main eta loss (three seeds,
bf16), twice the steps, and the scale-free log-eta loss in fp32, which has neither the cap nor
bf16 rounding. It reports, at n = 64, 128 and 256, the exact excess error eps, the share of tasks
with eps > 1 (Wilson 95 % interval) and the median distance to the true conditional mean.

Output: ``results/tail_large.json``.

    PYTHONPATH=src python scripts/tail_large.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from nearly_deterministic.ar import sample_ar_batch
from nearly_deterministic.estimators import predict_next
from nearly_deterministic.training import RunConfig, load_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nearly_deterministic.estimators import burg_order_selected

RUNS = {
    "eta loss, 60k (s0)": "gpt_eta_L6d512_s0",
    "eta loss, 60k (s1)": "gpt_eta_L6d512_s1",
    "eta loss, 60k (s2)": "gpt_eta_L6d512_s2",
    "eta loss, 120k (s0)": "gpt_eta_L6d512x120k_s0",
    "log-eta loss, fp32, 60k (s0)": "gpt_logeta_L6d512fp32_s0",
    "tail x15 in training, eta (s0)": "gpt_eta_L6d512tail_s0",
    "tail x15 in training, log-eta (s0)": "gpt_logeta_L6d512tail_s0",
    "error feedback (s0)": "gpt_eta_L6d512refine_s0",
    "error feedback (s1)": "gpt_eta_L6d512refine_s1",
    "error feedback (s2)": "gpt_eta_L6d512refine_s2",
    "feedback control (s0)": "gpt_eta_L6d512refinectrl_s0",
    "feedback control (s1)": "gpt_eta_L6d512refinectrl_s1",
    "feedback control (s2)": "gpt_eta_L6d512refinectrl_s2",
}
NS = (64, 128, 256)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(mid - half), float(mid + half)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", type=int, default=540)
    ap.add_argument("--models", type=Path, default=Path("runs"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    data = RunConfig.from_json("configs/gpt_eta_L6_long.json").data
    xs, vs, s2s, tot, i = [], [], [], 0, 0
    while sum(map(len, s2s)) < args.tasks:
        b = sample_ar_batch(data, 5000, 257, rng=np.random.default_rng([2026, 12, 22, i]))
        keep = np.asarray(b.noise_var) < 1e-3
        xs.append(np.asarray(b.x)[keep])
        vs.append(np.asarray(b.v)[keep])
        s2s.append(np.asarray(b.noise_var)[keep])
        tot, i = tot + 5000, i + 1
    x, v, s2 = (np.concatenate(z)[: args.tasks] for z in (xs, vs, s2s))
    print(f"{len(x)} tasks with sigma^2 < 1e-3 out of {tot}")
    out: dict[str, dict] = {"tasks": len(x), "drawn": tot, "models": {}}
    preds: dict[str, np.ndarray] = {}
    bm = np.full((len(x), 256), np.nan)
    for n in NS:
        bm[:, n - 1] = predict_next(x[:, :n], burg_order_selected(x[:, :n], "mdl")[0])
    preds["Burg + MDL"] = bm
    for label, run in RUNS.items():
        model, _ = load_model(args.models / run)
        model = model.float().eval()
        f, first = [], []
        with torch.no_grad():
            for j in range(0, len(x), 60):
                f.append(model(torch.tensor(x[j : j + 60, :256], dtype=torch.float32)).numpy())
                if model.first_pass is not None:
                    first.append(model.first_pass.numpy())
        preds[label] = np.concatenate(f).astype(np.float64)
        if first:
            preds[label + ", first half only"] = np.concatenate(first).astype(np.float64)
    per_task = {}
    for label, fa in preds.items():
        eps, res = [], {}
        for n in NS:
            d = np.abs(fa[:, n - 1] - (x[:, n] - v[:, n]))
            eps.append(d**2 / s2)
            res[str(n)] = {
                "median_distance": float(np.median(d)),
                "median_eps": float(np.median(eps[-1])),
            }
        e = np.mean(eps, 0)
        per_task[label] = np.stack(eps)
        k = int((e > 1).sum())
        res["avg"] = {
            "median_eps": float(np.median(e)),
            "fail": k / len(e),
            "ci": wilson(k, len(e)),
        }
        out["models"][label] = res
        print(label, json.dumps(res), flush=True)
    Path("results/tail_large.json").write_text(json.dumps(out, indent=1))
    np.savez("results/tail_large_pertask.npz", s2=s2, x=x, v=v, **per_task)


if __name__ == "__main__":
    main()
