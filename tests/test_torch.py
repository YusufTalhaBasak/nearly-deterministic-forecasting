"""Tests for the PyTorch components (skipped when torch is not installed)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nearly_deterministic import ARConfig, sample_ar_batch  # noqa: E402
from nearly_deterministic.models import (  # noqa: E402
    GPT,
    GPTConfig,
)
from nearly_deterministic.training import RunConfig, TrainConfig, load_model, train  # noqa: E402

TINY = GPTConfig(n_layer=2, n_head=2, d_model=16, d_mlp=32, max_len=32)


# ------------------------------------------------------------------------- GPT
def test_gpt_shapes_and_hidden_states() -> None:
    model = GPT(TINY)
    x = torch.randn(3, 20)
    pred, hidden = model(x, return_hidden=True)
    assert pred.shape == (3, 20)
    assert len(hidden) == TINY.n_layer + 1 and hidden[0].shape == (3, 20, TINY.d_model)
    torch.testing.assert_close(model.readout(hidden[-1]), pred)


def test_gpt_is_causal() -> None:
    model = GPT(TINY).eval()
    x = torch.randn(2, 24)
    y = x.clone()
    y[:, 15:] = torch.randn(2, 9)  # change only the future
    with torch.no_grad():
        torch.testing.assert_close(model(x)[:, :15], model(y)[:, :15])


def test_gpt_rejects_too_long_input() -> None:
    with pytest.raises(ValueError):
        GPT(TINY)(torch.randn(1, TINY.max_len + 1))


# -------------------------------------------------------------------- training
def _tiny_run(steps: int = 40) -> RunConfig:
    tc = TrainConfig(
        steps=steps,
        batch_size=8,
        lr=3e-3,
        warmup_steps=5,
        log_every=10,
        eval_every=20,
        ckpt_every=10,
        eval_tasks=32,
        eval_contexts=(8, 16, 32),
        amp=False,
    )
    return RunConfig(model=TINY, data=ARConfig(p_max=3, rho_max=0.8), train=tc, seed=0)


def test_config_roundtrip() -> None:
    cfg = _tiny_run()
    assert RunConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()


def test_training_resumes_bit_exactly(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = _tiny_run()
    train(cfg, tmp_path / "full", device="cpu", verbose=False)
    train(cfg, tmp_path / "split", device="cpu", verbose=False, stop_after=20)
    assert not (tmp_path / "split" / "model.pt").exists()
    train(cfg, tmp_path / "split", device="cpu", verbose=False)
    a, _ = load_model(tmp_path / "full")
    b, _ = load_model(tmp_path / "split")
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(pa, pb, rtol=0, atol=0)


def test_resume_refuses_a_different_config(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = _tiny_run(10)
    train(cfg, tmp_path, device="cpu", verbose=False)
    other = replace(cfg, train=replace(cfg.train, lr=1e-2))
    with pytest.raises(ValueError):
        train(other, tmp_path, device="cpu", verbose=False)


def test_training_reduces_loss(tmp_path) -> None:  # type: ignore[no-untyped-def]
    rec = train(_tiny_run(150), tmp_path, device="cpu", verbose=False)
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    import json

    first = json.loads(lines[0])["loss"]
    assert rec["loss"] < first
    assert set(rec["eta"]) == {"8", "16", "32"}


def test_eta_weighted_loss(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from nearly_deterministic.training import _loss

    pred = torch.zeros(2, 4)
    x = torch.ones(2, 5)
    s2 = torch.tensor([1.0, 1e-6])
    tc = TrainConfig(loss="eta", noise_floor=1e-2)
    # weights 1 and 100 (floored); every squared error is 1 -> weighted mean is 1
    assert float(_loss(pred, x, s2, tc)) == pytest.approx(1.0)
    x2 = x.clone()
    x2[1] = 0.0  # no error on the low-noise sequence: only the weight-1 one counts
    assert float(_loss(pred, x2, s2, tc)) == pytest.approx(1.0 / 101.0)
    with pytest.raises(ValueError):
        _loss(pred, x, s2, TrainConfig(loss="nope"))
    cfg = _tiny_run(20)
    cfg.train = replace(cfg.train, loss="eta")
    rec = train(cfg, tmp_path, device="cpu", verbose=False)
    assert np.isfinite(rec["loss"])


def test_logeta_loss_is_scale_free() -> None:
    """Scaling a task's series, prediction and noise variance together leaves the loss unchanged."""
    import torch

    from nearly_deterministic.training import TrainConfig, _loss

    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 257, generator=g)
    pred = x[:, 1:] + 0.1 * torch.randn(4, 256, generator=g)
    s2 = torch.tensor([1.0, 1e-2, 1e-4, 1e-6])
    tc = TrainConfig(loss="logeta")
    c = torch.tensor([1.0, 10.0, 0.1, 3.0])[:, None]
    a = _loss(pred, x, s2, tc)
    b = _loss(pred * c, x * c, s2 * c[:, 0] ** 2, tc)
    assert torch.isfinite(a) and torch.allclose(a, b, atol=1e-5)


def test_tail_batch_matches_prior_and_autocovariance():
    from nearly_deterministic.ar import (
        ARConfig,
        _screen_tasks,
        ar_autocovariance,
        sample_tail_batch,
    )

    cfg = ARConfig()
    orders, a, _, s2 = _screen_tasks(cfg, 20_000, np.random.default_rng(0))
    for i in range(200):
        r0 = ar_autocovariance(a[i, : orders[i] + 1], 1.0, 0)[0]
        assert abs(s2[i] * r0 - 1) < 1e-5
    ref = sample_ar_batch(cfg, 20_000, 1, rng=1).noise_var
    assert abs((s2 < 1e-3).mean() - (ref < 1e-3).mean()) < 0.006
    assert np.allclose(
        np.quantile(s2, [0.25, 0.5, 0.75]), np.quantile(ref, [0.25, 0.5, 0.75]), atol=0.02
    )
    b = sample_tail_batch(cfg, 64, 257, 1e-3, rng=[0, 1])
    assert b.x.shape == (64, 257) and (b.noise_var < 1e-3).all()
    i = 3  # the filter reproduces the innovations
    p = b.order[i]
    e = sum(b.a[i, k] * b.x[i, p - k : 257 - k] for k in range(p + 1))
    assert np.allclose(e, b.v[i, p:], atol=1e-9)


def test_old_configs_serialise_without_the_new_options():
    from nearly_deterministic.training import RunConfig

    d = RunConfig().to_dict()
    assert "passes" not in d["model"] and "tail_frac" not in d["train"]
    d2 = RunConfig.from_dict({"model": {"passes": 2}, "train": {"tail_frac": 0.25}}).to_dict()
    assert d2["model"]["passes"] == 2 and RunConfig.from_dict(d2).train.tail_frac == 0.25


def test_two_pass_gpt_is_causal_and_trains(tmp_path):
    from nearly_deterministic.training import RunConfig, load_model, train

    cfg = RunConfig.from_dict(
        {
            "model": {
                "n_layer": 2,
                "n_head": 2,
                "d_model": 16,
                "d_mlp": 32,
                "max_len": 32,
                "passes": 2,
            },
            "train": {
                "steps": 4,
                "batch_size": 8,
                "warmup_steps": 2,
                "eval_every": 4,
                "eval_tasks": 16,
                "log_every": 2,
                "eval_contexts": [8, 32],
                "tail_frac": 0.25,
                "loss": "eta",
            },
        }
    )
    train(cfg, tmp_path, device="cpu", verbose=False)
    model, cfg2 = load_model(tmp_path)
    assert cfg2.model.passes == 2
    x = torch.randn(3, 32)
    y = x.clone()
    y[:, 20:] += 1.0
    with torch.no_grad():
        assert torch.allclose(model(x)[:, :20], model(y)[:, :20], atol=1e-5)
        assert not torch.allclose(model(x)[:, 20:], model(y)[:, 20:], atol=1e-3)


def test_feedback_control_ignores_the_errors():
    torch.manual_seed(0)
    kw = {"n_layer": 2, "n_head": 2, "d_model": 16, "d_mlp": 32, "max_len": 32, "passes": 2}
    x = torch.randn(2, 32)
    for feedback in (True, False):
        model = GPT(GPTConfig(**kw, feedback=feedback))
        with torch.no_grad():
            h = model.embed(x[..., None])
            _, scale, feats = model._feed_back(x, h)
        assert bool((feats[..., 0] == 0).all()) is not feedback
        assert bool((scale == 1).all()) is not feedback
    from nearly_deterministic.training import RunConfig

    assert "feedback" not in RunConfig().to_dict()["model"]


@pytest.mark.parametrize("mixer", ["softmax", "linear", "lstm"])
def test_mixers_are_causal_and_equally_large(mixer: str) -> None:
    torch.manual_seed(0)
    d_state = 35 if mixer == "lstm" else 0
    cfg = GPTConfig(
        n_layer=2, n_head=4, d_model=64, d_mlp=256, max_len=32, mixer=mixer, d_state=d_state
    )
    model = GPT(cfg).eval()
    x = torch.randn(3, 32)
    y = x.clone()
    y[:, 20:] = torch.randn(3, 12)
    a, b = model(x), model(y)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-6)
    assert not torch.allclose(a[:, 20:], b[:, 20:], atol=1e-3)
    if mixer == "lstm":  # the size of the 19 M parameter control
        full = {"n_layer": 1, "d_model": 512, "d_mlp": 2048}
        sizes = [
            GPT(GPTConfig(**full, mixer=m, d_state=s)).num_parameters
            for m, s in (("softmax", 0), ("lstm", 284))
        ]
        assert abs(sizes[1] / sizes[0] - 1) < 0.002


def test_linear_mixer_is_the_average_over_the_past() -> None:
    torch.manual_seed(1)
    cfg = GPTConfig(n_layer=1, n_head=2, d_model=16, d_mlp=16, max_len=8, mixer="linear")
    block = GPT(cfg).blocks[0]
    h = torch.randn(1, 8, 16)
    q, k, v = block.qkv(h).view(1, 8, 3, 2, 8).unbind(2)
    want = torch.stack(
        [
            sum((q[0, t] * k[0, s]).sum(-1, keepdim=True) * v[0, s] for s in range(t + 1))
            / ((t + 1) * 8**0.5)
            for t in range(8)
        ]
    )
    assert torch.allclose(block._attend(h)[0], want.reshape(8, 16), atol=1e-6)


@pytest.mark.parametrize("name", ["linear", "lstm"])
def test_control_configs_differ_only_in_the_mixer(name: str) -> None:
    base = RunConfig.from_json("configs/gpt_eta_L6_d512_long.json").to_dict()
    control = RunConfig.from_json(f"configs/gpt_eta_L6_d512_{name}.json").to_dict()
    assert "mixer" not in base["model"]
    assert control["model"].pop("mixer") == name
    control["model"].pop("d_state", None)
    assert control == base


@pytest.mark.parametrize("mixer", ["linear", "lstm"])
def test_control_resumes_exactly(mixer: str, tmp_path: Path) -> None:
    cfg = RunConfig.from_json("configs/debug.json")
    cfg.model.mixer, cfg.model.d_state = mixer, 16 if mixer == "lstm" else 0
    cfg.train.steps, cfg.train.ckpt_every, cfg.train.eval_every = 6, 3, 6
    train(cfg, tmp_path / "a", device="cpu", verbose=False)
    train(cfg, tmp_path / "b", device="cpu", verbose=False, stop_after=3)
    train(cfg, tmp_path / "b", device="cpu", verbose=False)
    a, _ = load_model(tmp_path / "a")
    b, _ = load_model(tmp_path / "b")
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-6)
