"""Apply the pre-stated rules of ``foundation_prewhiten.py`` to its results.

* gain curves of the public models on the eigenvectors of the lag covariance (``spectral_gain.py``);
* failure shares on ``tail`` and ``prior`` with paired bootstrap intervals (tasks resampled) of the
  pre-whitened model against itself on the raw context and against the filter alone;
* speech and EEG: median per-window ratio of squared errors, speakers or subjects resampled.

    PYTHONPATH=src python scripts/foundation_report.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import lfilter

from nearly_deterministic.estimators import burg, predict_next

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nearly_deterministic.estimators import burg_order_selected

MODELS = ("chronos-bolt", "chronos-2", "chronos-3", "timesfm-2.5")
REAL = ("speech_r8000", "speech_r16000", "eeg_eyes_open", "eeg_eyes_closed")
P, WINDOW, POSITIONS, LENGTH = 8, 256, 192, 1024
BANDS = [float(z) for z in 10.0 ** np.arange(-8, 2)]


def autocovariance(a: np.ndarray, s2: np.ndarray, lags: int) -> np.ndarray:
    """Exact autocovariance of AR models from a long impulse response."""
    pulse = np.zeros(20000)
    pulse[0] = 1.0
    h = np.stack([lfilter([1.0], ai, pulse) for ai in a])
    return np.asarray(
        np.stack([(h[:, : h.shape[1] - k] * h[:, k:]).sum(1) for k in range(lags + 1)], 1)
        * s2[:, None]
    )


def gains(d: Any) -> dict[str, Any]:
    n = d["gain__chronos-2"].shape[0]
    x, r = d["tail__x"][:n], autocovariance(d["tail__a"][:n], d["tail__s2"][:n], P)
    cov = r[:, np.abs(np.subtract.outer(np.arange(P), np.arange(P)))]
    w = np.linalg.solve(cov + 1e-14 * np.eye(P), r[:, 1 : P + 1, None])[..., 0]
    lam, q = np.linalg.eigh(cov)
    c = np.einsum("nij,ni->nj", q, w)
    ends = np.arange(LENGTH - POSITIONS, LENGTH)
    lags = np.stack([x[:, ends - 1 - k] for k in range(P)], -1)
    f = {m: d[f"gain__{m}"] for m in MODELS}
    f["Burg-8"] = np.stack(
        [predict_next(x[:, t - WINDOW : t], burg(x[:, t - WINDOW : t], P)) for t in ends], 1
    )
    f["truth"] = np.einsum("ntk,nk->nt", lags, w)
    out: dict[str, Any] = {"bands": BANDS, "tasks": n}
    for lab, pred in f.items():
        wn = np.stack([np.linalg.lstsq(lags[i], pred[i], rcond=None)[0] for i in range(n)])
        g = np.einsum("nij,ni->nj", q, wn) / c
        keep = np.abs(c) > 0.1
        out[lab] = [
            float(np.median(g[(lam >= lo) & (lam < hi) & keep]))
            for lo, hi in itertools.pairwise(BANDS)
        ]
        weak = (lam < 1e-5) & keep
        strong = (lam >= 1e-2) & keep
        out[f"{lab} weak, strong"] = [float(np.median(g[weak])), float(np.median(g[strong]))]
    return out


def synthetic(d: Any, rng: np.random.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in ("tail_n256", "tail_n1024", "prior_n256", "prior_n1024"):
        nm, n = s.split("_n")
        t, s2, x = d[f"{nm}__target"], d[f"{nm}__s2"], d[f"{nm}__x"]
        eps = {k: (v - t) ** 2 / s2 for k, v in d.items() if k.startswith(s + "__")}
        ctx = x[:, LENGTH - int(n) : LENGTH]
        mdl = (predict_next(ctx, burg_order_selected(ctx, "mdl")[0]) - t) ** 2 / s2
        res: dict[str, Any] = {
            "Burg+MDL": {"median": float(np.median(mdl)), "fail": float((mdl > 1).mean())}
        }
        draws = rng.integers(0, len(t), (4000, len(t)))
        for m in MODELS:
            for k in range(4):
                e = eps[f"{s}__{m}__k{k}"]
                row: dict[str, Any] = {
                    "median": float(np.median(e)),
                    "fail": float((e > 1).mean()),
                }
                if k:
                    row["fail filter"] = float((eps[f"{s}__filter{k}"] > 1).mean())
                    for ref, b in (
                        ("vs raw", eps[f"{s}__{m}__k0"]),
                        ("vs filter", eps[f"{s}__filter{k}"]),
                    ):
                        z = (e > 1).astype(float) - (b > 1)
                        lo, hi = np.percentile(z[draws].mean(1), [2.5, 97.5])
                        row[ref] = [float(z.mean()), float(lo), float(hi)]
                    row["repairs"] = row["vs raw"][2] < 0 and row["vs filter"][2] < 0
                res[f"{m} k{k}"] = row
        out[s] = res
    return out


def real(d: Any, rng: np.random.Generator) -> dict[str, Any]:
    by = np.load("results/real_burg.npz")
    out: dict[str, Any] = {}
    for nm in REAL:
        t, g = d[f"{nm}__target"], d[f"{nm}__group"]
        assert np.array_equal(d[f"{nm}__index"], by[f"{nm}__index"])
        groups = [np.flatnonzero(g == j) for j in np.unique(g)]
        draws = rng.integers(0, len(groups), (2000, len(groups)))
        cap = 24 if nm.startswith("speech") else 16
        mdl = by[f"{nm}__se_mdl{cap}"][:, 2]
        out[nm] = {}
        for m in MODELS:
            raw = (d[f"{nm}__{m}__k0"] - t) ** 2
            for k in range(4):
                se = (d[f"{nm}__{m}__k{k}"] - t) ** 2
                refs = {"over raw": raw, f"over Burg+MDL{cap}": mdl}
                if k:
                    refs["over filter"] = (d[f"{nm}__filter{k}"] - t) ** 2
                row = {}
                for ref, b in refs.items():
                    z = np.log((se + 1e-12) / (b + 1e-12))
                    bs = [np.median(z[np.concatenate([groups[j] for j in i])]) for i in draws]
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    row[ref] = [float(np.exp(v)) for v in (np.median(z), lo, hi)]
                row["mean ratio over raw"] = [float(se.mean() / raw.mean())]
                out[nm][f"{m} k{k}"] = row
    return out


def main() -> None:
    d = dict(np.load("experiments/foundation/foundation.npz"))
    rng = np.random.default_rng(0)
    out = {"gain": gains(d), "synthetic": synthetic(d, rng), "real": real(d, rng)}
    Path("results/foundation_report.json").write_text(json.dumps(out, indent=1))
    for k, v in out["gain"].items():
        print(f"{k:28s}", np.round(v, 3))
    for part in ("synthetic", "real"):
        for nm, res in out[part].items():
            print(f"\n{nm}")
            for k, v in res.items():
                txt = {
                    a: b if isinstance(b, bool) else np.round(b, 3).tolist() for a, b in v.items()
                }
                print(f"  {k:16s} {txt}")


if __name__ == "__main__":
    main()
