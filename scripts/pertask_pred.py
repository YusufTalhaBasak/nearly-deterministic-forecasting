"""Per-task one-step predictions of trained GPTs and classical baselines on a fixed task set.

Writes ``pred_<label>_n<n>`` and the control-variate η estimate ``z_<label>_n<n>`` for every model
and baseline, so that predictors can be compared with each other (for instance with the Bayes
predictor of ``bayes_eval.py``), not only with the truth.  Baselines: Burg of fixed order 8, Burg
with the order chosen by MDL or AIC among 0…8, least squares of
order 8, and Burg of the true order (an oracle, for reference).  Models already in the output
file are skipped, so the script can be rerun to add models.

    python scripts/pertask_pred.py --runs ~/models/gpt_eta_L6long_s0 --labels L6long_s0 \\
        --out results/preds_test.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nearly_deterministic.estimators import burg, least_squares, predict_next
from nearly_deterministic.models import GPT
from nearly_deterministic.testsets import load_tasks
from nearly_deterministic.training import RunConfig, predict_all

sys.path.insert(0, str(Path(__file__).parent))
from nearly_deterministic.estimators import burg_order_selected

CONTEXTS = (16, 32, 64, 128, 256)


def baselines(x: np.ndarray, order: np.ndarray) -> dict[str, dict[int, np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {
        k: {} for k in ("burg8", "mdl", "aic", "ls8", "oracle")
    }
    for n in CONTEXTS:
        xs = x[:, :n]
        out["burg8"][n] = predict_next(xs, burg(xs, 8))
        out["mdl"][n] = predict_next(xs, burg_order_selected(xs, "mdl")[0])
        out["aic"][n] = predict_next(xs, burg_order_selected(xs, "aic")[0])
        out["ls8"][n] = predict_next(xs, least_squares(xs, 8))
        pred = np.empty(len(x))
        for p in np.unique(order):
            m = order == p
            pred[m] = predict_next(xs[m], burg(xs[m], int(p)))
        out["oracle"][n] = pred
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="*", default=[])
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--data-config", type=Path, default=Path("configs/gpt_eta_L6_long.json"))
    ap.add_argument("--set", default="test")
    ap.add_argument("--tasks", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    assert len(args.runs) == len(args.labels)
    torch.set_num_threads(args.threads)

    data = load_tasks(RunConfig.from_json(args.data_config).data, args.set, args.tasks)
    x, v, s2 = data["x"], data["v"], data["s2"]
    out: dict[str, np.ndarray] = {}
    if args.out.exists():
        with np.load(args.out) as old:
            out = {k: old[k] for k in old.files}
        assert np.allclose(out["s2"], s2), "the output file holds other tasks"
    out.update(order=data["order"], rho=data["rho"], s2=s2)

    def store(label: str, preds: dict[int, np.ndarray]) -> None:
        for n, pred in preds.items():
            out[f"pred_{label}_n{n}"] = pred
            out[f"z_{label}_n{n}"] = ((x[:, n] - pred) ** 2 - v[:, n] ** 2) / s2

    if "pred_mdl_n256" not in out:
        for label, preds in baselines(x, data["order"]).items():
            store(label, preds)
        np.savez(args.out, **out)  # type: ignore[arg-type]
        print("baselines done", flush=True)

    for run, label in zip(args.runs, args.labels, strict=True):
        if f"pred_{label}_n256" in out:
            continue
        t0 = time.time()
        path = run / "model.pt" if (run / "model.pt").exists() else run / "model_fp16.pt"
        st = torch.load(path, map_location="cpu", weights_only=False)
        cfg = RunConfig.from_dict(st["config"])
        model = GPT(cfg.model)
        model.load_state_dict({k: val.float() for k, val in st["model"].items()})
        dev = torch.device(args.device)
        model.eval().to(dev)
        with torch.no_grad():
            pred = predict_all(model, x[:, : cfg.model.max_len], dev, chunk=250)
        store(label, {n: pred[:, n - 1] for n in CONTEXTS})
        np.savez(args.out, **out)  # type: ignore[arg-type]
        print(
            f"{label}: mean η(256) {out[f'z_{label}_n256'].mean():.4f} ({time.time() - t0:.0f} s)",
            flush=True,
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
