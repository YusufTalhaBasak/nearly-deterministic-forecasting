"""Do public time-series foundation models share the blind spot, and does pre-whitening repair it?

The question of ``spectral_gain.py`` for pretrained models that were not
trained on this prior: Chronos-Bolt, Chronos-2, Chronos-3 and TimesFM 2.5, all used zero-shot.
One-step point forecasts (the median; for Gaussian series the median is the mean) of

* ``tail``: 500 AR tasks with sigma^2 < 1e-3, contexts of 256 and 1 024 samples;
* ``prior``: 1 000 tasks from the training prior of our networks, same contexts;
* the speech and EEG windows of ``real_windows.py``, context 256 (needs ``--windows``);

each on the raw context (k = 0) and on the unit-size residual of a Burg filter of order k = 1, 2, 3
fitted on that context, with the filter's own prediction added back.  The filter alone is stored
too: with k > 0 a model only counts as useful where it beats *both* itself at k = 0 and the filter.
For the gain curve, forecasts at 192 consecutive positions of 200 tail tasks from a sliding
256-sample window are stored as well.

Every forecast must depend on its own series only, so Chronos-3's cross-learning is off; all models
run in fp32.  Other settings are the packages' defaults.  Results are saved after each part, so an
interrupted run resumes.

Rules fixed before any result was seen.  A model *shares the blind spot* if its median gain (as in
``spectral_gain.py``) is near 1 on the strong directions of the lag covariance and falls below 0.8
on those with eigenvalue < 1e-5, where Burg-8 stays near 1.  Pre-whitening *repairs* it if, on
``tail`` with the same k, its failure share is below both its own at k = 0 and the filter's, with
paired bootstrap 95 % intervals that exclude zero.  Anything else is reported as no transfer.

    python scripts/foundation_prewhiten.py --out experiments/foundation/foundation.npz
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nearly_deterministic.ar import sample_ar_batch, sample_tail_batch
from nearly_deterministic.estimators import burg, predict_next
from nearly_deterministic.training import RunConfig

MODELS = {
    "chronos-bolt": "amazon/chronos-bolt-base",
    "chronos-2": "amazon/chronos-2",
    "chronos-3": "amazon/chronos-3-base",
    "timesfm-2.5": "google/timesfm-2.5-200m-pytorch",
}
LENGTH = 1024  # the target is x[LENGTH]; a context of n samples is x[LENGTH - n : LENGTH]
CONTEXTS = (256, 1024)
KS = (0, 1, 2, 3)
GAIN_TASKS, GAIN_POSITIONS, GAIN_WINDOW = 200, 192, 256
REAL = ("speech_r8000", "speech_r16000", "eeg_eyes_open", "eeg_eyes_closed")
Forecast = Callable[..., np.ndarray]  # (contexts, horizon=0); 0: one step, returned as a vector


def whiten(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Burg-k prediction of the next sample, unit-size residual of the context, its scale."""
    n = x.shape[1]
    if k == 0:
        return np.zeros(len(x)), x, np.ones(len(x))
    a = burg(x, k)
    e = np.asarray(sum(a[:, j : j + 1] * x[:, k - j : n - j] for j in range(k + 1)))
    s = np.sqrt((e**2).mean(1))
    return np.asarray(predict_next(x, a)), e / s[:, None], s


def chronos_forecaster(repo: str, device: str, batch: int) -> Forecast:
    base: Any = importlib.import_module("chronos").BaseChronosPipeline
    pipe = base.from_pretrained(repo, device_map=device, dtype=torch.float32)
    dtypes = {p.dtype for p in pipe.inner_model.parameters()}
    assert dtypes == {torch.float32}, f"{repo}: weights are {dtypes}"
    kind = type(pipe).__name__
    kw: dict[str, Any] = {} if kind == "ChronosBoltPipeline" else {"cross_learning": False}
    if kind != "ChronosBoltPipeline":
        kw["batch_size"] = batch

    def forecast(x: np.ndarray, horizon: int = 0) -> np.ndarray:
        h = max(horizon, 1)
        out = []
        for i in range(0, len(x), batch):
            rows = list(torch.tensor(x[i : i + batch], dtype=torch.float32))
            _, point = pipe.predict_quantiles(rows, prediction_length=h, **kw)
            out.append(torch.stack([p.reshape(-1)[:h] for p in point]).double().cpu().numpy())
        f = np.concatenate(out)
        assert f.shape == (len(x), h)
        return f if horizon else f[:, 0]

    print(
        f"  {kind}, {sum(p.numel() for p in pipe.inner_model.parameters()) / 1e6:.0f} M parameters"
    )
    return forecast


def timesfm_forecaster(repo: str, device: str, batch: int) -> Forecast:
    tf: Any = importlib.import_module("timesfm")
    model = tf.TimesFM_2p5_200M_torch.from_pretrained(repo, torch_compile=False)
    compiled = {"n": 0, "h": 0}

    def forecast(x: np.ndarray, horizon: int = 0) -> np.ndarray:
        h = max(horizon, 1)
        if (compiled["n"], compiled["h"]) != (
            x.shape[1],
            h,
        ):  # shorter contexts would only be padded
            model.compile(
                tf.ForecastConfig(
                    max_context=x.shape[1],
                    max_horizon=h,
                    normalize_inputs=True,
                    per_core_batch_size=batch,
                    infer_is_positive=False,
                )
            )
            compiled.update(n=x.shape[1], h=h)
        with torch.no_grad():
            point, _ = model.forecast(horizon=h, inputs=list(x.astype(np.float32)))
        f = np.asarray(point[:, :h], dtype=np.float64)
        assert f.shape == (len(x), h)
        return f if horizon else f[:, 0]

    return forecast


def load_forecaster(name: str, device: str, batch: int) -> Forecast:
    make = timesfm_forecaster if name.startswith("timesfm") else chronos_forecaster
    return make(MODELS[name], device, batch)


def sanity(forecast: Forecast) -> dict[str, float]:
    """A slow sinusoid must be easy, the scale of the input must not matter, and a forecast must
    not depend on the other series in the batch."""
    t = np.arange(GAIN_WINDOW + 1)
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * t / 24 + rng.uniform(0, 6, (32, 1))) + 0.05 * rng.standard_normal(
        (32, len(t))
    )
    f = forecast(x[:, :-1])
    alone = forecast(x[:4, :-1])
    return {
        "sinusoid_nmse": float(((f - x[:, -1]) ** 2).mean() / x.var()),
        "batch_dependence": float(np.abs(f[:4] - alone).max()),
        "scale_dependence": float(np.abs(forecast(100 * x[:, :-1]) / 100 - f).max()),
    }


def select_windows(group: np.ndarray, per_group: int = 20) -> np.ndarray:
    """The window subsample of ``real_windows.py``."""
    rng = np.random.default_rng(1)
    out = []
    for g in np.unique(group):
        i = np.flatnonzero(group == g)
        out.append(np.sort(rng.choice(i, min(per_group, len(i)), replace=False)))
    return np.concatenate(out)


def make_sets(windows: Path | None, limit: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Contexts by set name, and the arrays that the analysis needs."""
    data = RunConfig.from_json("configs/gpt_eta_L6_long.json").data
    tail = sample_tail_batch(data, 500, LENGTH + 1, 1e-3, rng=[2026, 12, 23, 1])
    prior = sample_ar_batch(data, 1000, LENGTH + 1, rng=[2026, 12, 23, 2])
    sets: dict[str, np.ndarray] = {}
    out: dict[str, np.ndarray] = {}
    for name, b in (("tail", tail), ("prior", prior)):
        x = np.asarray(b.x)[:limit]
        for n in CONTEXTS:
            sets[f"{name}_n{n}"] = x[:, LENGTH - n : LENGTH]
        out[f"{name}__x"], out[f"{name}__a"] = x, np.asarray(b.a)[:limit]
        out[f"{name}__s2"] = np.asarray(b.noise_var)[:limit]
        out[f"{name}__target"] = x[:, LENGTH] - np.asarray(b.v)[:limit, LENGTH]
    if windows is not None:
        w = np.load(windows)
        for name in REAL:
            i = select_windows(w[f"{name}__group"])[:limit]
            x = w[f"{name}__x"][i]
            sets[name] = x[:, :256]
            out[f"{name}__target"], out[f"{name}__index"] = x[:, 256], i
            out[f"{name}__group"] = w[f"{name}__group"][i]
    return sets, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--windows", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="tasks per set, for a quick test")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("highest")
    sets, out = make_sets(args.windows, args.limit)
    if args.out.exists():
        old = dict(np.load(args.out))
        same = all(
            k in old and old[k].shape == v.shape and np.allclose(old[k], v, atol=1e-9)
            for k, v in out.items()
        )
        assert same, f"{args.out} holds other data: move it away first"
        out = old
    for name, x in sets.items():
        for k in KS[1:]:
            out[f"{name}__filter{k}"] = whiten(x, k)[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        tmp = args.out.with_name(args.out.stem + ".partial.npz")
        np.savez(tmp, **out)  # type: ignore[arg-type]
        tmp.replace(args.out)

    for lab in args.models:
        gain_key = f"gain__{lab}"
        todo = [(s, k) for s in sets for k in KS if f"{s}__{lab}__k{k}" not in out]
        if not todo and gain_key in out:
            print(f"{lab}: already done", flush=True)
            continue
        print(f"\n=== {lab} ({MODELS[lab]})", flush=True)
        forecast = load_forecaster(lab, device, args.batch)
        check = sanity(forecast)
        print("  sanity:", {k: f"{v:.2g}" for k, v in check.items()}, flush=True)
        assert check["sinusoid_nmse"] < 0.05, "fails on a slow sinusoid: the model is misused"
        assert check["batch_dependence"] < 1e-3, "forecasts depend on the rest of the batch"
        out[f"sanity__{lab}"] = np.array(list(check.values()))
        t0 = time.time()
        for s, k in todo:
            base, e, scale = whiten(sets[s], k)
            out[f"{s}__{lab}__k{k}"] = base + scale * forecast(e)
            if k == KS[-1]:
                save()
                print(f"  {s}: done ({time.time() - t0:.0f} s)", flush=True)
        if gain_key not in out:
            x = out["tail__x"][:GAIN_TASKS]
            starts = np.arange(LENGTH - GAIN_POSITIONS, LENGTH) - GAIN_WINDOW
            w = np.stack([x[:, i : i + GAIN_WINDOW] for i in starts], 1)
            out[gain_key] = forecast(w.reshape(-1, GAIN_WINDOW)).reshape(len(x), -1)
            save()
            print(f"  gain windows: done ({time.time() - t0:.0f} s)", flush=True)
        del forecast
        if device == "cuda":
            torch.cuda.empty_cache()
    versions = [
        f"{p} {importlib.metadata.version(p)}" for p in ("chronos-forecasting", "timesfm", "torch")
    ]
    out["versions"] = np.array(versions)
    save()
    print(f"\nwrote {args.out} with", ", ".join(versions))
    for s in ("tail_n256", "tail_n1024", "prior_n256"):
        nm = s.split("_")[0]
        t, s2 = out[f"{nm}__target"], out[f"{nm}__s2"]
        print(f"\n{s}: median excess error / share of failures (excess > noise variance)")
        for lab in ("filter", *args.models):
            row = []
            for k in KS:
                key = f"{s}__filter{k}" if lab == "filter" else f"{s}__{lab}__k{k}"
                if key in out:
                    e = (out[key] - t) ** 2 / s2
                    row.append(f"k={k}: {np.median(e):8.3f} / {100 * (e > 1).mean():5.1f} %")
            print(f"  {lab:12s}", "   ".join(row))


if __name__ == "__main__":
    main()
