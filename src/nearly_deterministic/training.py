"""Training loop for the in-context GPT (requires PyTorch).

Design choices
--------------
* **Infinite fresh data.**  Every step draws new AR tasks, so there is no
  over-fitting to a training set; the batch at step k is generated from the
  seed sequence ``[seed, k]``, which makes runs exactly resumable.
* **Every position is a prediction.**  With a causal mask, position t predicts
  x(t+1) from x(0..t), so one sequence trains all context lengths at once.
* **Resumable.**  ``checkpoint.pt`` is written atomically every
  ``ckpt_every`` steps; re-running the same command continues from it.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from .ar import ARBatch, ARConfig, sample_ar_batch, sample_tail_batch
from .metrics import excess_risk
from .models import GPT, GPTConfig

__all__ = ["RunConfig", "TrainConfig", "evaluate_eta", "load_model", "pick_device", "train"]


@dataclass
class TrainConfig:
    steps: int = 30_000
    batch_size: int = 64
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1_000
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    amp: bool = True  # mixed precision on CUDA (bf16 if supported, else fp16)
    # "mse": plain MSE on the unit-variance signals.  "eta": each sequence weighted by
    # 1 / max(σ_v², noise_floor), i.e. the training objective is the excess-risk metric η
    # itself (up to the floor); without it, nearly deterministic tasks get almost no weight.
    # "logeta": the mean over tasks and over context blocks [1,8), [8,32), [32,128), [128,T]
    # of log(block-mean squared error / σ_v²): scale-free, so a task with σ_v² = 1e-6 counts
    # as much as one with σ_v² = 1, and no single task or context range dominates a batch.
    loss: str = "mse"
    noise_floor: float = 1e-3
    # share of every batch drawn from the nearly deterministic part of the prior (σ_v² < tail_s2);
    # evaluation sets always follow the prior itself
    tail_frac: float = 0.0
    tail_s2: float = 1e-3
    log_every: int = 100
    eval_every: int = 1_000
    ckpt_every: int = 1_000
    eval_tasks: int = 2_048
    eval_contexts: tuple[int, ...] = (8, 16, 32, 64, 128, 256)


@dataclass
class RunConfig:
    model: GPTConfig = field(default_factory=GPTConfig)
    data: ARConfig = field(default_factory=ARConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    seed: int = 0

    @property
    def seq_len(self) -> int:
        return self.model.max_len

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "model": asdict(self.model),
            "data": asdict(self.data),
            "train": asdict(self.train),
            "seed": self.seed,
        }
        # Options added later are written only when used, so that checkpoints of runs started
        # before they existed still compare equal and resume.
        if self.model.passes == 1:
            del d["model"]["passes"]
        if self.model.feedback:
            del d["model"]["feedback"]
        if self.model.mixer == "softmax":
            del d["model"]["mixer"]
        if self.model.d_state == 0:
            del d["model"]["d_state"]
        if self.train.tail_frac == 0.0:
            del d["train"]["tail_frac"], d["train"]["tail_s2"]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        tr = dict(d.get("train", {}))
        for key in ("betas", "eval_contexts"):
            if key in tr:
                tr[key] = tuple(tr[key])
        return cls(
            model=GPTConfig(**d.get("model", {})),
            data=ARConfig(**d.get("data", {})),
            train=TrainConfig(**tr),
            seed=int(d.get("seed", 0)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> RunConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))


def pick_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up, then cosine decay to ``min_lr_ratio · lr``."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cos)


def _batch(cfg: RunConfig, step: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    B, T = cfg.train.batch_size, cfg.seq_len + 1
    k = round(cfg.train.tail_frac * B)
    b = sample_ar_batch(cfg.data, B - k, T, rng=[cfg.seed, step])
    xs, ss = b.x, b.noise_var
    if k:
        t = sample_tail_batch(cfg.data, k, T, cfg.train.tail_s2, rng=[cfg.seed, step, 1])
        xs, ss = np.concatenate([xs, t.x]), np.concatenate([ss, t.noise_var])
    x = torch.from_numpy(xs.astype(np.float32)).to(device, non_blocking=True)
    s2 = torch.from_numpy(ss.astype(np.float32)).to(device, non_blocking=True)
    return x, s2


def _loss(pred: torch.Tensor, x: torch.Tensor, s2: torch.Tensor, tc: TrainConfig) -> torch.Tensor:
    se = (pred.float() - x[:, 1:]) ** 2  # (B, T)
    if tc.loss == "mse":
        return se.mean()
    if tc.loss == "eta":
        w = 1.0 / torch.clamp(s2, min=tc.noise_floor)
        return (w[:, None] * se).sum() / (w.sum() * se.shape[1])
    if tc.loss == "logeta":
        T = se.shape[1]
        edges = [e for e in (0, 7, 31, 127, T) if e <= T]
        blocks = [se[:, a:b].mean(1) for a, b in itertools.pairwise(edges) if b > a]
        ratio = torch.stack(blocks, 1) / torch.clamp(s2, min=1e-12)[:, None]
        return torch.log(ratio + 1e-6).mean()
    raise ValueError(f"unknown loss {tc.loss!r}")


@torch.no_grad()
def predict_all(
    model: GPT, x: npt.NDArray[np.float64], device: torch.device, chunk: int = 1024
) -> npt.NDArray[np.float64]:
    """Model predictions for every position of ``x`` (shape ``(B, T)``) in float64."""
    model.eval()
    out = []
    for i in range(0, x.shape[0], chunk):
        xb = torch.from_numpy(x[i : i + chunk].astype(np.float32)).to(device)
        out.append(model(xb).double().cpu().numpy())
    result: npt.NDArray[np.float64] = np.concatenate(out)
    return result


def evaluate_eta(
    model: GPT, batch: ARBatch, contexts: tuple[int, ...] | list[int], device: torch.device
) -> dict[int, tuple[float, float]]:
    """η(n) (mean, s.e.) on a fixed batch; the prediction for x(n) sits at position n-1."""
    T = model.cfg.max_len
    pred = predict_all(model, batch.x[:, :T], device)
    res = {}
    for n in contexts:
        e = batch.x[:, n] - pred[:, n - 1]
        r = excess_risk(e, batch.noise_var, batch.v[:, n])
        res[int(n)] = (r.mean, r.stderr)
    return res


def _save_atomic(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_model(run_dir: str | Path, device: torch.device | str = "cpu") -> tuple[GPT, RunConfig]:
    """Load ``model.pt`` (or, if training is unfinished, ``checkpoint.pt``) from a run."""
    run_dir = Path(run_dir)
    path = run_dir / "model.pt"
    if not path.exists():
        path = run_dir / "checkpoint.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = RunConfig.from_dict(state["config"])
    model = GPT(cfg.model)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg


def train(
    cfg: RunConfig,
    out_dir: str | Path,
    device: str = "auto",
    verbose: bool = True,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """Train (or resume) a run in ``out_dir``; returns the last metrics record.

    ``stop_after`` ends this session after that many steps (with a checkpoint), e.g.
    to fit a time-limited session; re-running continues the same schedule.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)
    torch.manual_seed(cfg.seed)
    model = GPT(cfg.model).to(dev)
    tc = cfg.train
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "pos" not in n]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2 or "pos" in n]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": tc.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tc.lr,
        betas=tc.betas,
    )
    use_amp = tc.amp and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    ckpt_path = out / "checkpoint.pt"
    start = 0
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=dev, weights_only=False)
        if state["config"] != cfg.to_dict():
            raise ValueError(
                f"{ckpt_path} was written with a different config; use a new output directory"
            )
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start = int(state["step"])
        if verbose:
            print(f"resumed from step {start}")
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    eval_batch = sample_ar_batch(
        cfg.data, tc.eval_tasks, cfg.seq_len + 1, rng=[cfg.seed, 2**31]
    )  # disjoint from step seeds
    metrics_path = out / "metrics.jsonl"
    if verbose and start == 0:
        print(
            f"device {dev} · amp {use_amp and str(amp_dtype)} · "
            f"{model.num_parameters / 1e6:.2f}M parameters"
        )

    def checkpoint(step: int) -> None:
        _save_atomic(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "config": cfg.to_dict(),
            },
            ckpt_path,
        )

    t_last, n_acc = time.perf_counter(), 0
    loss_acc = torch.zeros((), device=dev)
    record: dict[str, Any] = {}
    end = tc.steps if stop_after is None else min(tc.steps, start + stop_after)
    for step in range(start, end):
        model.train()
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, tc)
        x, s2 = _batch(cfg, step, dev)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(x[:, :-1])
        loss = _loss(pred, x, s2, tc)
        opt.zero_grad(set_to_none=True)
        total = loss if model.first_pass is None else loss + _loss(model.first_pass, x, s2, tc)
        scaler.scale(total).backward()  # type: ignore[no-untyped-call]
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(opt)
        scaler.update()
        loss_acc += loss.detach()  # stays on device: no per-step host sync
        n_acc += 1

        done = step + 1
        if done % tc.log_every == 0 or done in (tc.steps, end):
            now = time.perf_counter()
            record = {
                "step": done,
                "loss": float(loss_acc) / n_acc,
                "lr": _lr_at(step, tc),
                "steps_per_s": n_acc / (now - t_last),
            }
            if done % tc.eval_every == 0 or done == tc.steps:
                eta = evaluate_eta(model, eval_batch, tc.eval_contexts, dev)
                record["eta"] = {str(n): m for n, (m, _) in eta.items()}
            with metrics_path.open("a") as f:  # closed each time so synced folders see it
                f.write(json.dumps(record) + "\n")
            if verbose:
                extra = ""
                if "eta" in record:
                    extra = "  η " + " ".join(f"{n}:{v:.3f}" for n, v in record["eta"].items())
                print(
                    f"step {done:>6}  loss {record['loss']:.4f}  "
                    f"{record['steps_per_s']:.1f} it/s{extra}",
                    flush=True,
                )
            t_last, n_acc = now, 0
            loss_acc.zero_()
        if done % tc.ckpt_every == 0 or done in (tc.steps, end):
            checkpoint(done)

    if end == tc.steps:
        torch.save({"model": model.state_dict(), "config": cfg.to_dict()}, out / "model.pt")
    elif verbose:
        print(f"stopped at step {end}/{tc.steps}; re-run the same command to continue")
    return record
