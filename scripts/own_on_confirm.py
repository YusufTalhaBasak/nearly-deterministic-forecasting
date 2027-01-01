"""Our own networks and classical references on the tasks of the two confirmation rounds.

``foundation_confirm.py`` holds the forecasts of the public models on 2 x 1000 hard tasks (``tail``)
and 2 x 1000 tasks from the prior.  This script adds, for the same contexts, one-step predictions of

* our main networks (width 512, three seeds) and, on ``tail``, those trained with 15 times more hard
  tasks (eta and log-eta loss, three seeds each), twice as long and with the scale-free loss (one
  seed each) and at a quarter of the width (three seeds), from the raw context (k = 0) and after a
  Burg filter with k = 2 coefficients;
* the controls without softmax and without attention (three seeds each), on both sets;
* the main networks after plain differencing, a filter that is not fitted to the context;
* Burg's method with the order chosen by MDL (orders up to 8).

Resumes from the output file.

    PYTHONPATH=src python scripts/own_on_confirm.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from foundation_horizon import run_forward, whiten_context
from nearly_deterministic.estimators import burg_order_selected, predict_next
from nearly_deterministic.training import load_model

MODELS = Path("runs")
OUT = Path("results/own_on_confirm.npz")
MAIN = {f"main_s{i}": f"gpt_eta_L6d512_s{i}" for i in range(3)}
OTHER = {
    **{f"tail15_s{i}": f"gpt_eta_L6d512tail_s{i}" for i in range(3)},
    **{f"tail15log_s{i}": f"gpt_logeta_L6d512tail_s{i}" for i in range(3)},
    "long_s0": "gpt_eta_L6d512x120k_s0",
    "log32_s0": "gpt_logeta_L6d512fp32_s0",
    **{f"w128_s{i}": f"gpt_eta_L6d128_s{i}" for i in range(3)},
    **{f"w256_s{i}": f"gpt_eta_L6long_s{i}" for i in range(3)},
}


CONTROL = {  # the main model with another way to combine the samples
    **{f"linear_s{i}": f"gpt_eta_L6d512linear_s{i}" for i in range(3)},
    **{f"lstm_s{i}": f"gpt_eta_L6d512lstm_s{i}" for i in range(3)},
}


def net_next(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    f = []
    with torch.no_grad():
        for j in range(0, len(x), 60):
            f.append(model(torch.tensor(x[j : j + 60], dtype=torch.float32)).numpy()[:, -1])
    return np.concatenate(f).astype(np.float64)


def filtered(model: torch.nn.Module, x: np.ndarray, k: int) -> np.ndarray:
    a, e, s = whiten_context(x, k)
    alone = run_forward(a, x, np.zeros((len(x), 1)))[:, 0]
    return np.asarray(alone + s * net_next(model, e))


def differenced(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    e = np.diff(x, axis=1)
    s = np.sqrt((e**2).mean(1))
    return np.asarray(x[:, -1] + s * net_next(model, e / s[:, None]))


def main() -> None:
    torch.set_num_threads(2)
    sets = {}
    for r, f in ((1, "confirm"), (2, "confirm2")):
        d = np.load(f"experiments/foundation/{f}.npz")
        sets |= {f"{s}{r}": d[f"{s}__x"] for s in ("tail", "prior")}
    out = dict(np.load(OUT)) if OUT.exists() else {}
    for s, x in sets.items():
        if f"{s}__burg_mdl" not in out:
            a = burg_order_selected(x, "mdl")[0]
            out[f"{s}__burg_mdl"] = predict_next(x, a)
    for lab, run in {**MAIN, **OTHER, **CONTROL}.items():
        model, _ = load_model(MODELS / run)
        model = model.float().eval()
        for s, x in sets.items():
            if lab in OTHER and s.startswith("prior"):
                continue
            for k in ("0", "2") + (("diff",) if lab in MAIN and s.startswith("tail") else ()):
                key = f"{s}__{lab}__k{k}"
                if key in out:
                    continue
                if k == "diff":
                    out[key] = differenced(model, x)
                else:
                    out[key] = net_next(model, x) if k == "0" else filtered(model, x, int(k))
                np.savez(OUT, **out)
                print(key, flush=True)


if __name__ == "__main__":
    main()
