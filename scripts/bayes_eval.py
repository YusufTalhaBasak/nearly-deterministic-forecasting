"""Bayes-optimal predictions under the training prior, on the test tasks or an order-shifted set.

For every task and context n the posterior-predictive mean of x(n) is computed for three losses:
"mse" (plain squared error), "eta" (squared error / σ², the evaluation metric) and "etaf"
(squared error / max(σ², 10⁻³), the loss the η-trained GPTs minimise).  The output holds per-task
control-variate estimates of η in the format of the other per-task caches (``z_bayes_<loss>_n<n>``),
the predictions, the posterior over orders, the smallest effective sample size among the
sub-posteriors that matter, and the log evidence.  Work is saved in parts, so a killed run resumes.

    python scripts/bayes_eval.py --out results/bayes_pertask.npz
    python scripts/bayes_eval.py --set 9-12 --tasks 1000 --contexts 64 128 256 \\
        --out results/bayes_ood_9-12.npz
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from nearly_deterministic.bayes import Prior, Sampler, bayes_predict  # noqa: E402
from nearly_deterministic.testsets import load_tasks  # noqa: E402
from nearly_deterministic.training import RunConfig  # noqa: E402

LOSSES = ("mse", "eta", "etaf")
_STATE: dict[str, Any] = {}


def _init(
    x: np.ndarray, contexts: tuple[int, ...], prior: Prior, seed: int, sampler: Sampler
) -> None:
    _STATE.update(x=x, contexts=contexts, prior=prior, seed=seed, sampler=sampler)


def _work(b: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, contexts, prior = _STATE["x"], _STATE["contexts"], _STATE["prior"]
    k = prior.p_max - prior.p_min + 1
    pred = np.zeros((len(contexts), len(LOSSES)))
    post = np.zeros((len(contexts), k))
    ess = np.zeros(len(contexts))
    logev = np.zeros(len(contexts))
    for i, n in enumerate(contexts):
        rng = np.random.default_rng([_STATE["seed"], b, n])
        r = bayes_predict(x[b, :n], prior, rng, sampler=_STATE["sampler"])
        pred[i] = [r.pred[key] for key in LOSSES]
        post[i], ess[i], logev[i] = r.order_posterior, r.ess_min, r.log_evidence
    return b, pred, post, ess, logev


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/gpt_eta_L6_long.json"))
    ap.add_argument("--set", default="test", help="'test' or an order range such as 9-12")
    ap.add_argument("--tasks", type=int, default=3000)
    ap.add_argument(
        "--only-hard",
        action="store_true",
        help="evaluate only the hard tasks (p ≥ 5, ρ ≥ 0.88) among the first --tasks",
    )
    ap.add_argument(
        "--random-extra",
        type=int,
        default=0,
        help="with --only-hard: also this many other tasks, drawn at random (seed 0)",
    )
    ap.add_argument("--contexts", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    ap.add_argument("--prior-pmax", type=int, default=None, help="default: the config's p_max")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument(
        "--min-ess",
        type=float,
        default=0.0,
        help="add sampling stages while a sub-posterior's ESS is below this (0: off)",
    )
    ap.add_argument("--flush", type=int, default=20, help="tasks per saved part")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = RunConfig.from_json(args.config)
    d = cfg.data
    prior = Prior(d.p_min, args.prior_pmax or d.p_max, d.rho_min, d.rho_max)
    data = load_tasks(cfg.data, args.set, args.tasks)
    contexts = tuple(args.contexts)
    parts_dir = args.out.parent / f"{args.out.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    done: set[int] = set()
    for f in parts_dir.glob("part_*.npz"):
        with np.load(f) as z:
            done.update(int(i) for i in z["idx"])
    wanted = np.arange(args.tasks)
    if args.only_hard:
        hard = (data["order"] >= 5) & (data["rho"] >= 0.88)
        extra = np.random.default_rng(0).choice(
            np.flatnonzero(~hard), args.random_extra, replace=False
        )
        wanted = np.union1d(np.flatnonzero(hard), extra)
    todo = [int(b) for b in wanted if b not in done]
    print(
        f"{len(done)} tasks done, {len(todo)} to go; prior {prior}; contexts {contexts}", flush=True
    )

    buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def flush() -> None:
        if not buf:
            return
        idx = np.array([r[0] for r in buf])
        np.savez(
            parts_dir / f"part_{idx.min():05d}_{len(done):05d}.npz",
            idx=idx,
            pred=np.stack([r[1] for r in buf]),
            post=np.stack([r[2] for r in buf]),
            ess=np.stack([r[3] for r in buf]),
            logev=np.stack([r[4] for r in buf]),
        )
        buf.clear()

    t0 = time.time()
    with Pool(
        args.workers,
        initializer=_init,
        initargs=(data["x"], contexts, prior, args.seed, Sampler(min_ess=args.min_ess)),
    ) as pool:
        for res in pool.imap_unordered(_work, todo, chunksize=1):
            buf.append(res)
            done.add(res[0])
            if len(buf) >= args.flush:
                flush()
                rate = (time.time() - t0) / max(1, len(done) - (len(wanted) - len(todo)))
                print(f"{len(done)}/{len(wanted)} tasks ({rate:.1f} s/task)", flush=True)
    flush()

    # merge
    parts = [np.load(f) for f in sorted(parts_dir.glob("part_*.npz"))]
    idx = np.concatenate([p["idx"] for p in parts])
    order = np.argsort(idx)
    idx = idx[order]
    assert np.array_equal(idx, wanted), "missing tasks"
    pred, post, ess, logev = (
        np.concatenate([p[k] for p in parts])[order] for k in ("pred", "post", "ess", "logev")
    )
    out: dict[str, np.ndarray] = {key: data[key][idx] for key in ("order", "rho", "s2")}
    out["idx"] = idx
    x, v, s2 = data["x"][idx], data["v"][idx], data["s2"][idx]
    for i, n in enumerate(contexts):
        for j, loss in enumerate(LOSSES):
            out[f"pred_{loss}_n{n}"] = pred[:, i, j]
            out[f"z_bayes_{loss}_n{n}"] = ((x[:, n] - pred[:, i, j]) ** 2 - v[:, n] ** 2) / s2
        out[f"post_n{n}"], out[f"ess_n{n}"], out[f"logev_n{n}"] = post[:, i], ess[:, i], logev[:, i]
    np.savez(args.out, **out)  # type: ignore[arg-type]
    print(f"wrote {args.out}")
    for n in contexts:
        z = out[f"z_bayes_eta_n{n}"]
        ess = np.median(out[f"ess_n{n}"])
        print(f"n={n}: mean η {z.mean():.4f}, median {np.median(z):.4f}, ess_min median {ess:.0f}")


if __name__ == "__main__":
    main()
