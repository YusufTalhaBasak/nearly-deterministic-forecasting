"""How close are the GPTs and the classical estimators to the Bayes-optimal predictor?

Inputs: ``results/bayes_pertask.npz`` (``bayes_eval.py``), optionally a second Bayes run on a subset
with another seed (``--bayes2``), and ``results/preds_test.npz`` (``pertask_pred.py``), all on the
same 3 000 test tasks.

Metric.  In simulation the true conditional mean of x(n) is known, x(n) − v(n), so every
prediction f has an exact excess error ε = (x(n) − v(n) − f)² / σ².  Its mean over tasks equals
E[η] (η = MSE/σ² − 1), but without the innovation-noise term that makes the earlier per-task
control-variate estimate z = ((x(n) − f)² − v(n)²) / σ² noisy; ε is reported first and z beside it.

1. Sanity check: on each loss the Bayes predictor for that loss must beat every predictor that
   sees only the context.
2. ε (per task, averaged over n = 64, 128, 256): mean, median, failure rate (ε > 1), all tasks and
   hard tasks (p ≥ 5, ρ ≥ 0.88).
3. Distance to Bayes, D(P) = mean (f_P − f_Bayes)² / σ².  For the η-optimal Bayes predictor,
   E[ε_P] = E[ε_Bayes] + D(P) exactly (orthogonality), so D is the part a better learner could
   remove.  The Bayes predictor's own Monte Carlo error inflates both ε_Bayes and D by its
   variance; with ``--bayes2`` that variance is estimated from the two runs and reported.
4. ε and failure rate by noise-variance band.

    python scripts/bayes_report.py --out results/bayes_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from nearly_deterministic.testsets import load_tasks
from nearly_deterministic.training import RunConfig

NS = (16, 32, 64, 128, 256)
LONG = (64, 128, 256)
FAMILIES = {
    "GPT w128 (6L)": ["L6d128_s0", "L6d128_s1", "L6d128_s2"],
    "GPT w256 (6L)": ["L6long_s0", "L6long_s1", "L6long_s2"],
    "GPT w512 (6L)": ["L6d512_s0", "L6d512_s1", "L6d512_s2"],
    "GPT w512 (6L), 120k": ["L6d512x120k_s0"],
    "GPT w512 log-η fp32": ["logeta_L6d512fp32_s0"],
    "GPT w1024 (6L), lr 1.5e-4, 120k": ["L6d1024lr15x120k_s0", "L6d1024lr15x120k_s1"],
    "GPT w512 (6L), error feedback": ["L6d512refine_s0", "L6d512refine_s1", "L6d512refine_s2"],
    "GPT w512 (6L), feedback control": [f"L6d512refinectrl_s{i}" for i in range(3)],
}
CLASSICAL = {
    "Burg + MDL (≤8)": "mdl",
    "Burg + AIC (≤8)": "aic",
    "Burg-8": "burg8",
    "LS-8": "ls8",
    "Burg, true order (oracle)": "oracle",
}
BAYES = {"Bayes (η-loss, floor 1e-3)": "etaf", "Bayes (η)": "eta", "Bayes (MSE)": "mse"}
BANDS = (("σ² < 1e-3", 0.0, 1e-3), ("1e-3 ≤ σ² < 1e-2", 1e-3, 1e-2), ("σ² ≥ 1e-2", 1e-2, np.inf))


def boot_ci(d: np.ndarray, rng: np.random.Generator, reps: int = 1000) -> tuple[float, float]:
    idx = rng.integers(0, d.size, size=(reps, d.size))
    m = d[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bayes", type=Path, default=Path("results/bayes_pertask.npz"))
    ap.add_argument(
        "--bayes2", type=Path, default=None, help="second Bayes run (subset, other seed)"
    )
    ap.add_argument("--preds", type=Path, default=Path("results/preds_test.npz"))
    ap.add_argument("--config", type=Path, default=Path("configs/gpt_eta_L6_long.json"))
    ap.add_argument("--out", type=Path, default=Path("results/bayes_report.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    by = np.load(args.bayes)
    pr = np.load(args.preds)
    data = load_tasks(RunConfig.from_json(args.config).data, "test", 3000)
    x, v, s2 = data["x"], data["v"], data["s2"]
    assert np.allclose(by["s2"], s2) and np.allclose(pr["s2"], s2)
    hard = (data["order"] >= 5) & (data["rho"] >= 0.88)
    target = {n: x[:, n] - v[:, n] for n in NS}  # true conditional mean of x(n)

    preds: dict[str, dict[int, np.ndarray]] = {}
    for name, key in BAYES.items():
        preds[name] = {n: by[f"pred_{key}_n{n}"] for n in NS}
    for name, key in CLASSICAL.items():
        preds[name] = {n: pr[f"pred_{key}_n{n}"] for n in NS}
    members: dict[str, list[str]] = {}
    for fam, labels in FAMILIES.items():
        members[fam] = [lab for lab in labels if f"pred_{lab}_n256" in pr.files]
        for lab in members[fam]:
            preds[lab] = {n: pr[f"pred_{lab}_n{n}"] for n in NS}
    report: dict[str, Any] = {"tasks": len(x), "hard_tasks": int(hard.sum())}

    def eps(name: str, n: int) -> np.ndarray:
        return np.asarray((target[n] - preds[name][n]) ** 2 / s2)

    def zcv(name: str, n: int) -> np.ndarray:
        return np.asarray(((x[:, n] - preds[name][n]) ** 2 - v[:, n] ** 2) / s2)

    # 0. Monte Carlo error of the Bayes predictor, from a second run on a subset
    if args.bayes2 is not None:
        b2 = np.load(args.bayes2)
        sub = b2["idx"]
        mc: dict[str, Any] = {}
        print("0. Bayes Monte Carlo error from two seeds (per run, in units of σ²):")
        for n in NS:
            d12 = (by[f"pred_eta_n{n}"][sub] - b2[f"pred_eta_n{n}"]) ** 2 / s2[sub]
            var = d12 / 2  # each run's Monte Carlo variance, per task
            mc[str(n)] = {
                "tasks": int(sub.size),
                "var_mean_all": float(var.mean()),
                "var_mean_hard": float(var[hard[sub]].mean()) if hard[sub].any() else float("nan"),
                "abs_diff_median_sigma": float(np.median(np.sqrt(d12))),
                "abs_diff_p99_sigma": float(np.quantile(np.sqrt(d12), 0.99)),
            }
            r = mc[str(n)]
            print(
                f"   n={n:3d}: mean var {r['var_mean_all']:.5f} (hard {r['var_mean_hard']:.5f});"
                f" |f1 − f2|/σ median {r['abs_diff_median_sigma']:.4f},"
                f" 99th pct {r['abs_diff_p99_sigma']:.3f}"
            )
        report["bayes_mc_error"] = mc

    # 1. Bayes must win on its own loss (noise-free version of each loss)
    print("\n1. Optimality check: mean loss(P) − loss(Bayes for that loss) [95% CI], closest P")
    weights = {"mse": np.ones_like(s2), "eta": 1.0 / s2, "etaf": 1.0 / np.maximum(s2, 1e-3)}
    checks: dict[str, Any] = {}
    others = [p for p in preds if not p.startswith("Bayes") and "oracle" not in p]
    for loss, w in weights.items():
        bname = next(k for k, val in BAYES.items() if val == loss)
        rows = {}
        for n in NS:
            lb = w * (target[n] - preds[bname][n]) ** 2
            best: tuple[str, float, np.ndarray] | None = None
            for p in others:
                dlt = w * (target[n] - preds[p][n]) ** 2 - lb
                m = float(dlt.mean())
                if best is None or m < best[1]:
                    best = (p, m, dlt)
            assert best is not None
            ci = boot_ci(best[2], rng)
            rows[str(n)] = {"closest": best[0], "margin": best[1], "ci": ci}
            print(
                f"   {loss:4s} n={n:3d}: {best[0]:26s} {best[1]: .5f} [{ci[0]: .5f}, {ci[1]: .5f}]"
            )
        checks[loss] = rows
    report["optimality"] = checks

    # 2. table, averaged over n = 64, 128, 256
    def avg(fn: Any, name: str) -> np.ndarray:
        return np.mean([fn(name, n) for n in LONG], axis=0)

    def summ(e: np.ndarray, m: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(e[m].mean()),
            "median": float(np.median(e[m])),
            "fail_pct": float(100 * (e[m] > 1).mean()),
        }

    names = list(BAYES) + list(CLASSICAL) + [lab for fam in members.values() for lab in fam]
    allm = np.ones(len(x), bool)
    table = {
        name: {
            "eps": {"all": summ(avg(eps, name), allm), "hard": summ(avg(eps, name), hard)},
            "z": {"all": summ(avg(zcv, name), allm), "hard": summ(avg(zcv, name), hard)},
        }
        for name in names
    }
    report["table"] = table
    print("\n2. Exact excess ε averaged over n = 64–256: mean / median / failure (ε > 1)")
    print(f"   {'predictor':30s} {'all tasks':>23s} {'hard tasks':>25s}   earlier z: all, hard")

    def line(name: str) -> str:
        a, h = table[name]["eps"]["all"], table[name]["eps"]["hard"]
        za, zh = table[name]["z"]["all"], table[name]["z"]["hard"]
        return (
            f"   {name:30s} {a['mean']:7.4f} {a['median']:7.4f} {a['fail_pct']:5.1f}%"
            f"   {h['mean']:7.4f} {h['median']:7.4f} {h['fail_pct']:5.1f}%"
            f"   {za['mean']:6.4f} {za['fail_pct']:4.1f}%  {zh['mean']:6.4f} {zh['fail_pct']:4.1f}%"
        )

    for name in list(BAYES) + list(CLASSICAL):
        print(line(name))
    for labs in members.values():
        for lab in labs:
            print(line(lab))

    # 3. distance to Bayes by context length
    pb = preds["Bayes (η)"]
    dist: dict[str, Any] = {}
    print("\n3. Mean ε / distance to Bayes(η) D, by context length (all tasks)")
    print(f"   {'predictor':30s}" + "".join(f"   n={n:<3d} ε / D   " for n in NS))
    rows_out = ["Bayes (η)", *CLASSICAL, *[lab for fam in members.values() for lab in fam]]
    for name in rows_out:
        dd = {n: (preds[name][n] - pb[n]) ** 2 / s2 for n in NS}
        dist[name] = {
            str(n): {
                "eps_all": float(eps(name, n).mean()),
                "eps_hard": float(eps(name, n)[hard].mean()),
                "eps_median": float(np.median(eps(name, n))),
                "D_all": float(dd[n].mean()),
                "D_hard": float(dd[n][hard].mean()),
                "D_median": float(np.median(dd[n])),
            }
            for n in NS
        }
        cells = "".join(
            f"  {dist[name][str(n)]['eps_all']:7.4f}/{dist[name][str(n)]['D_all']:7.4f}" for n in NS
        )
        print(f"   {name:30s}{cells}")
    report["by_n"] = dist

    # 4. noise-variance bands
    print("\n4. By noise variance σ² (ε averaged over n = 64–256): median / failure %")
    bands: dict[str, Any] = {}
    sel = ["Bayes (η)", "Burg + MDL (≤8)", "Burg, true order (oracle)"]
    for fam in (
        "GPT w128 (6L)",
        "GPT w256 (6L)",
        "GPT w512 (6L)",
        "GPT w1024 (6L)",
        "GPT w1024 (6L), lr 1.5e-4",
        "GPT w1024 (6L), lr 7.5e-5",
        "GPT w1024 (6L), lr 1.5e-4, 120k",
        "GPT w512 (6L), 120k",
        "GPT w512 (6L), tail x15",
        "GPT w512 (6L), tail x15, log-eta",
        "GPT w512 (6L), error feedback",
        "GPT w512 (6L), feedback control",
    ):
        sel += members.get(fam, [])
    for bname, lo, hi in BANDS:
        m = (s2 >= lo) & (s2 < hi)
        bands[bname] = {"tasks": int(m.sum())}
        cells_b = []
        for name in sel:
            e = avg(eps, name)[m]
            bands[bname][name] = {
                "median": float(np.median(e)),
                "mean": float(e.mean()),
                "fail_pct": float(100 * (e > 1).mean()),
            }
            cells_b.append(
                f"{name.split(' (')[0][:10]} {np.median(e):.3f}/{100 * (e > 1).mean():.0f}%"
            )
        print(f"   {bname:18s} ({int(m.sum()):4d})  " + "  ".join(cells_b))
    report["sigma_bands"] = bands

    # 5. what closes the gap to Bayes: median ε relative to Bayes, and median distance, per family
    print("\n5. Median ε / Bayes median ε by n (mean over seeds [range]); median D at n=256")
    bmed = {n: float(np.median(eps("Bayes (η)", n))) for n in NS}
    fam_rows: dict[str, Any] = {}
    for fam, labs in members.items():
        if not labs:
            continue
        ratio = np.array([[np.median(eps(lab, n)) / bmed[n] for n in NS] for lab in labs])
        dmed = np.array([np.median((preds[lab][256] - pb[256]) ** 2 / s2) for lab in labs])
        fam_rows[fam] = {
            "seeds": len(labs),
            "ratio_mean": ratio.mean(0).tolist(),
            "ratio_min": ratio.min(0).tolist(),
            "ratio_max": ratio.max(0).tolist(),
            "median_D_256": dmed.tolist(),
        }
        cells = "  ".join(
            f"{ratio.mean(0)[i]:4.2f}[{ratio.min(0)[i]:.2f},{ratio.max(0)[i]:.2f}]"
            for i in range(len(NS))
        )
        print(f"   {fam:24s} ({len(labs)})  {cells}   D256 {dmed.mean():.5f}")
    for name in ("Burg + MDL (≤8)", "Burg, true order (oracle)"):
        r = [np.median(eps(name, n)) / bmed[n] for n in NS]
        print(f"   {name:24s}      " + "  ".join(f"{v:4.2f}" + " " * 11 for v in r))
    report["gap_by_family"] = fam_rows

    report["ess_min_median"] = {str(n): float(np.median(by[f"ess_n{n}"])) for n in NS}
    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
