"""Error feedback against its control and the main models: seeds, noise bands, bootstrap intervals.

Reads results/tail_large_pertask.npz (``tail_large.py``), preds_test.npz and bayes_pertask.npz.
The interval of a difference in failure share resamples the 540 tasks and, where a model has
several, its seeds. Output: ``results/feedback_report.json``.

    python scripts/feedback_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAIN = [f"eta loss, 60k (s{i})" for i in range(3)]
FEEDBACK = [f"error feedback (s{i})" for i in range(3)]
CONTROL = [f"feedback control (s{i})" for i in range(3)]
FAMILIES = {
    "main": [f"L6d512_s{i}" for i in range(3)],
    "feedback": [f"L6d512refine_s{i}" for i in range(3)],
    "control": [f"L6d512refinectrl_s{i}" for i in range(3)],
}


def main() -> None:
    z = np.load("results/tail_large_pertask.npz")
    s2 = z["s2"]
    eps = {k: z[k].mean(0) for k in z.files if k not in ("s2", "x", "v")}
    bands = {"<1e-4": s2 < 1e-4, "1e-4-3e-4": (s2 >= 1e-4) & (s2 < 3e-4), "3e-4-1e-3": s2 >= 3e-4}
    out: dict[str, dict] = {"tail": {}, "difference in failure share": {}, "median D 256": {}}
    for k, e in eps.items():
        out["tail"][k] = {
            "fail": float((e > 1).mean()),
            "median_eps": float(np.median(e)),
            **{b: float((e[m] > 1).mean()) for b, m in bands.items()},
        }
    rng = np.random.default_rng(0)
    n = len(s2)
    main_f = np.stack([eps[k] > 1 for k in MAIN])
    feed_f = np.stack([eps[k] > 1 for k in FEEDBACK])
    ctrl_f = np.stack([eps[k] > 1 for k in CONTROL])
    boot = []
    for _ in range(10_000):
        i = rng.integers(0, n, n)
        m = main_f[rng.integers(0, 3, 3)][:, i].mean()
        f = feed_f[rng.integers(0, 3, 3)][:, i].mean()
        c = ctrl_f[rng.integers(0, 3, 3)][:, i].mean()
        boot.append((f - m, f - c, c - m))
    for name, col in zip(
        ("feedback - main", "feedback - control", "control - main"), np.array(boot).T, strict=True
    ):
        out["difference in failure share"][name] = [
            float(q) for q in np.percentile(col, [50, 2.5, 97.5])
        ]
    p, b = np.load("results/preds_test.npz"), np.load("results/bayes_pertask.npz")
    runs = [r for rs in FAMILIES.values() for r in rs]
    dist = {r: (p[f"pred_{r}_n256"] - b["pred_eta_n256"]) ** 2 / b["s2"] for r in runs}
    med = np.empty((3000, len(runs)))
    for j in range(len(med)):  # one draw of the tasks for all runs
        i = rng.integers(0, 3000, 3000)
        med[j] = [np.median(dist[r][i]) for r in runs]
    for r, d in dist.items():
        out["median D 256"][r] = float(np.median(d))
    fam = {}
    for f, rs in FAMILIES.items():  # mean over three seeds, seeds resampled as well
        cols = np.array([runs.index(r) for r in rs])
        pick = cols[rng.integers(0, 3, (len(med), 3))]
        fam[f] = np.take_along_axis(med, pick, 1).mean(1)
    out["ratio of median D 256"] = {}
    for f, g in (("feedback", "main"), ("feedback", "control"), ("control", "main")):
        est = np.mean([out["median D 256"][r] for r in FAMILIES[f]]) / np.mean(
            [out["median D 256"][r] for r in FAMILIES[g]]
        )
        lo, hi = np.percentile(fam[f] / fam[g], [2.5, 97.5])
        out["ratio of median D 256"][f"{f} / {g}"] = [float(est), float(lo), float(hi)]
    print(json.dumps(out, indent=1))
    Path("results/feedback_report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
