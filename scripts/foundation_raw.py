"""Raw forecasts of one public model on prepared contexts.

Needs only numpy, torch and the package of the model, because every package wants its own versions:
``foundation_more.py --prepare`` writes the contexts, this script runs in the environment of one
model, and ``foundation_more.py --collect`` undoes the filter and evaluates.

For every array ``NAME`` of contexts (windows x samples) in the input, with its horizon in
``NAME__h``, the output holds the forecast of the median, ``NAME`` (windows x horizon), and the nine
quantiles 0.1 ... 0.9 of the first step, ``NAME__q``.  The file is written after every array and an
interrupted run continues.

    python foundation_raw.py --model tirex --contexts contexts.npz --out raw_tirex.npz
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

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MODELS = {  # repository, distribution packages whose versions are recorded
    "chronos-bolt": ("amazon/chronos-bolt-base", ["chronos-forecasting"]),
    "chronos-2": ("amazon/chronos-2", ["chronos-forecasting"]),
    "chronos-3": ("amazon/chronos-3-base", ["chronos-forecasting"]),
    "timesfm-2.5": ("google/timesfm-2.5-200m-pytorch", ["timesfm"]),
    "tirex": ("NX-AI/TiRex", ["tirex-ts"]),  # xLSTM: no attention
    "toto-2": ("Datadog/Toto-2.0-313m", ["toto-2"]),
    "moirai-2": ("Salesforce/moirai-2.0-R-small", ["uni2ts"]),
    # other sizes of three families (scaling_report.py)
    "toto-2-4m": ("Datadog/Toto-2.0-4m", ["toto-2"]),
    "toto-2-22m": ("Datadog/Toto-2.0-22m", ["toto-2"]),
    "toto-2-1b": ("Datadog/Toto-2.0-1B", ["toto-2"]),
    "toto-2-2.5b": ("Datadog/Toto-2.0-2.5B", ["toto-2"]),
    "chronos-3-tiny": ("amazon/chronos-3-tiny", ["chronos-forecasting"]),
    "chronos-3-mini": ("amazon/chronos-3-mini", ["chronos-forecasting"]),
    "chronos-3-small": ("amazon/chronos-3-small", ["chronos-forecasting"]),
    "chronos-3-large": ("amazon/chronos-3-large", ["chronos-forecasting"]),
    "chronos-bolt-tiny": ("amazon/chronos-bolt-tiny", ["chronos-forecasting"]),
    "chronos-bolt-mini": ("amazon/chronos-bolt-mini", ["chronos-forecasting"]),
    "chronos-bolt-small": ("amazon/chronos-bolt-small", ["chronos-forecasting"]),
}
# (contexts of equal length, horizon) -> quantiles, windows x 9 x horizon
Quantiles = Callable[[np.ndarray, int], np.ndarray]


def chronos(model: Any, batch: int, device: str) -> Quantiles:
    kind = type(model).__name__
    kw: dict[str, Any] = {} if kind == "ChronosBoltPipeline" else {"cross_learning": False}
    if kind != "ChronosBoltPipeline":
        kw["batch_size"] = batch

    def run(x: np.ndarray, h: int) -> np.ndarray:
        rows = list(torch.tensor(x, dtype=torch.float32))
        q, _ = model.predict_quantiles(rows, prediction_length=h, quantile_levels=LEVELS, **kw)
        return np.stack([v.reshape(h, len(LEVELS)).float().cpu().numpy().T for v in q])

    return run


def timesfm(model: Any, batch: int, device: str) -> Quantiles:
    tf: Any = importlib.import_module("timesfm")
    compiled: dict[str, int] = {}

    def run(x: np.ndarray, h: int) -> np.ndarray:
        if compiled != {"n": x.shape[1], "h": h}:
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
        _, q = model.forecast(horizon=h, inputs=list(x.astype(np.float32)))
        return np.asarray(q)[:, :h, 1:10].transpose(0, 2, 1)  # entry 0 is the mean

    return run


def tirex(model: Any, batch: int, device: str) -> Quantiles:
    assert np.allclose(model.config.quantiles, LEVELS), model.config.quantiles

    def run(x: np.ndarray, h: int) -> np.ndarray:
        q, _ = model.forecast(
            context=torch.tensor(x, dtype=torch.float32), prediction_length=h, batch_size=batch
        )
        return np.asarray(q.float().cpu().numpy().transpose(0, 2, 1))

    return run


def toto(model: Any, batch: int, device: str) -> Quantiles:
    patch = model.config.patch_size
    assert np.allclose(model.output_head.knots, LEVELS), model.output_head.knots

    def run(x: np.ndarray, h: int) -> np.ndarray:
        pad = -x.shape[1] % patch  # whole patches; what is added on the left is masked
        target = torch.tensor(np.pad(x, ((0, 0), (pad, 0))), dtype=torch.float32, device=device)
        mask = torch.ones_like(target, dtype=torch.bool)
        mask[:, :pad] = False
        q = model.forecast(
            {
                "target": target[:, None],
                "target_mask": mask[:, None],
                "series_ids": torch.zeros(len(x), 1, dtype=torch.long, device=device),
            },
            horizon=h,
            decode_block_size=None,
            has_missing_values=pad > 0,
        )
        return np.asarray(q[:, :, 0].float().cpu().numpy().transpose(1, 0, 2))

    return run


def moirai(model: Any, batch: int, device: str) -> Quantiles:
    assert np.allclose(model.module.quantile_levels, LEVELS), model.module.quantile_levels

    def run(x: np.ndarray, h: int) -> np.ndarray:
        with model.hparams_context(prediction_length=h, context_length=x.shape[1]) as m:
            q = m.predict(past_target=[v[:, None] for v in x.astype(np.float32)])
        return np.asarray(q).reshape(len(x), len(LEVELS), h)

    return run


def load(name: str, device: str) -> tuple[Any, Callable[..., Quantiles]]:
    repo = MODELS[name][0]
    if name.startswith("chronos"):
        base: Any = importlib.import_module("chronos").BaseChronosPipeline
        return base.from_pretrained(repo, device_map=device, dtype=torch.float32), chronos
    if name.startswith("timesfm"):
        tf: Any = importlib.import_module("timesfm")
        return tf.TimesFM_2p5_200M_torch.from_pretrained(repo, torch_compile=False), timesfm
    if name == "tirex":
        return importlib.import_module("tirex").load_model(repo, device=device), tirex
    if name.startswith("toto-2"):
        cls: Any = importlib.import_module("toto2").Toto2Model
        return cls.from_pretrained(repo).float().to(device).eval(), toto
    m2: Any = importlib.import_module("uni2ts.model.moirai2")
    model = m2.Moirai2Forecast(
        module=m2.Moirai2Module.from_pretrained(repo).float(),
        prediction_length=64,
        context_length=256,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )
    return model.to(device).eval(), moirai


def weights(model: Any) -> list[torch.Tensor]:
    for m in (model, getattr(model, "inner_model", None), getattr(model, "model", None)):
        if isinstance(m, torch.nn.Module):
            return list(m.parameters())
    return []


def in_batches(run: Quantiles, x: np.ndarray, h: int, batch: int) -> np.ndarray:
    with torch.no_grad():
        q = np.concatenate([run(x[i : i + batch], h) for i in range(0, len(x), batch)])
    assert q.shape == (len(x), len(LEVELS), h), q.shape
    assert np.isfinite(q).all(), "non-finite forecasts"
    return q


def sanity(run: Quantiles, batch: int) -> dict[str, float]:
    """A slow sinusoid must be easy, a forecast must not depend on the rest of the batch, and the
    scale of the input should not matter.  253 samples: contexts lose three to the filter."""
    t = np.arange(254)
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * t / 24 + rng.uniform(0, 6, (32, 1)))
    x = (x + 0.05 * rng.standard_normal(x.shape)).astype(np.float32)
    f = in_batches(run, x[:, :-1], 1, batch)[:, 4, 0]
    alone = in_batches(run, x[:4, :-1], 1, batch)[:, 4, 0]
    scaled = in_batches(run, 100 * x[:, :-1], 1, batch)[:, 4, 0] / 100
    return {
        "sinusoid_nmse": float(((f - x[:, -1]) ** 2).mean() / x.var()),
        "batch_dependence": float(np.abs(f[:4] - alone).max()),
        "scale_dependence": float(np.abs(scaled - f).max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--contexts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--sets", nargs="*", help="only the arrays whose name starts so")
    ap.add_argument("--limit", type=int, default=None, help="windows per array, for a quick test")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("highest")
    contexts = np.load(args.contexts)
    names = [k for k in contexts.files if not k.endswith("__h")]
    names = [k for k in names if not args.sets or k.startswith(tuple(args.sets))]
    out = dict(np.load(args.out)) if args.out.exists() else {}
    todo = [k for k in names if k not in out]
    if not todo:
        print(f"{args.model}: already done")
        return
    print(f"=== {args.model} ({MODELS[args.model][0]}) on {device}", flush=True)
    model, make = load(args.model, device)
    run = make(model, args.batch, device)
    params = weights(model)
    if params:
        kinds = {p.dtype for p in params if p.is_floating_point()}
        print(f"  {sum(p.numel() for p in params) / 1e6:.1f} M parameters, {kinds}", flush=True)
        assert kinds == {torch.float32}, "weights are not in 32-bit precision"
        out["parameters"] = np.array(sum(p.numel() for p in params))
    check = sanity(run, args.batch)
    print("  sanity:", {k: f"{v:.2g}" for k, v in check.items()}, flush=True)
    assert check["sinusoid_nmse"] < 0.05, "fails on a slow sinusoid: the model is misused"
    assert check["batch_dependence"] < 1e-3, "forecasts depend on the rest of the batch"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for k in todo:
        q = in_batches(run, contexts[k][: args.limit], int(contexts[f"{k}__h"]), args.batch)
        out[k], out[f"{k}__q"] = q[:, 4].astype(np.float32), q[:, :, 0].astype(np.float32)
        out["versions"] = np.array(
            [f"{p} {importlib.metadata.version(p)}" for p in (*MODELS[args.model][1], "torch")]
        )
        tmp = args.out.with_name(args.out.stem + ".partial.npz")
        np.savez(tmp, **out)  # type: ignore[arg-type]
        tmp.replace(args.out)
        print(f"  {k}: done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
