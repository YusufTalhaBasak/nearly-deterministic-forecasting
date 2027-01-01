"""Neural in-context predictors (requires PyTorch: ``pip install -e ".[torch]"``).

* :class:`GPT` — a standard decoder-only transformer (pre-LayerNorm, softmax
  attention, GELU MLP) reading the raw scalar sequence, with per-layer read-outs
  and an optional read-out of past errors.  ``GPTConfig.mixer`` swaps the attention for
  attention without softmax or for an LSTM, as controls.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["GPT", "GPTConfig"]


# --------------------------------------------------------------------------- #
# One-layer linear self-attention                                             #
# --------------------------------------------------------------------------- #
@dataclass
class GPTConfig:
    n_layer: int = 6
    n_head: int = 8
    d_model: int = 256
    d_mlp: int = 1024
    max_len: int = 256
    dropout: float = 0.0
    # 2: halfway through the network a first prediction is read out and its past one-step errors,
    # rescaled to unit size, are fed back into the residual stream; the second half predicts what
    # is left.  Same depth and width as ``passes = 1``, a few thousand extra parameters.
    passes: int = 1
    # False (control for ``passes = 2``): same layers, both readouts and both losses, but the
    # second half is not shown the errors or their scale, and its output is not rescaled.
    feedback: bool = True
    # How a layer combines the samples; everything else stays the same.  "softmax": attention.
    # "linear": the same queries, keys and values, with the product q·k in place of its softmax,
    # averaged over the past, so that a layer can multiply exactly.  "lstm": a recurrent layer of
    # ``d_state`` cells and no attention.
    mixer: str = "softmax"
    d_state: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        if cfg.mixer not in ("softmax", "linear", "lstm"):
            raise ValueError(f"unknown mixer {cfg.mixer!r}")
        self.n_head = cfg.n_head
        self.mixer = cfg.mixer
        self.ln1 = nn.LayerNorm(cfg.d_model)
        if cfg.mixer == "lstm":
            self.lstm = nn.LSTM(cfg.d_model, cfg.d_state, batch_first=True)
            with torch.no_grad():  # start by remembering
                bias = dict(self.lstm.named_parameters())
                bias["bias_ih_l0"][cfg.d_state : 2 * cfg.d_state] = 1.0
                bias["bias_hh_l0"].zero_()
            self.proj = nn.Linear(cfg.d_state, cfg.d_model)
        else:
            self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
            self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.fc2 = nn.Linear(cfg.d_mlp, cfg.d_model)
        self.dropout = cfg.dropout

    def _attend(self, h: Tensor) -> Tensor:
        B, T, D = h.shape
        q, k, v = self.qkv(h).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v))
        if self.mixer == "softmax":
            a = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            with torch.autocast(h.device.type, enabled=False):  # sums over the past in fp32
                past = torch.arange(1, T + 1, device=h.device, dtype=torch.float32)[:, None]
                scale = past * math.sqrt(D // self.n_head)
                q, k, v = (t.to(torch.float32) for t in (q, k, v))
                a = ((q @ k.transpose(-1, -2)) / scale).tril() @ v
        return a.transpose(1, 2).reshape(B, T, D)

    def _recur(self, h: Tensor) -> Tensor:
        with torch.autocast(h.device.type, enabled=False):
            out: Tensor = self.lstm(h.to(torch.float32))[0]
        return out

    def forward(self, h: Tensor) -> Tensor:
        z = self.ln1(h)
        mixed = self._recur(z) if self.mixer == "lstm" else self._attend(z)
        h = h + F.dropout(self.proj(mixed), self.dropout, self.training)
        mlp = self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h + F.dropout(mlp, self.dropout, self.training)


class GPT(nn.Module):
    """Decoder-only transformer for scalar sequences.

    Position t sees x(0..t) and predicts x(t+1); one forward pass therefore
    yields the in-context prediction for every context length n = t + 1.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(1, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, 1)
        self.first_pass: Tensor | None = None  # prediction of the first half, for its own loss
        if cfg.passes == 2:
            self.embed2 = nn.Linear(3, cfg.d_model)
            self.ln_f2 = nn.LayerNorm(cfg.d_model)
            self.head2 = nn.Linear(cfg.d_model, 1)
        elif cfg.passes != 1:
            raise ValueError("passes must be 1 or 2")
        self.apply(self._init)
        for blk in self.blocks:  # GPT-2 residual scaling of the two output projections
            assert isinstance(blk, _Block)
            for lin in (blk.proj, blk.fc2):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def readout(self, h: Tensor) -> Tensor:
        """Map a residual-stream state to a prediction (the "logit lens" for regression)."""
        out: Tensor = self.head(self.ln_f(h)).squeeze(-1)
        return out

    def _feed_back(self, x: Tensor, h: Tensor, window: int = 32) -> tuple[Tensor, Tensor, Tensor]:
        """First prediction, the causal scale of its recent errors, and the features fed back.

        The error known at position t is x(t) minus the prediction made at t − 1.  Everything runs
        in full precision: on nearly deterministic tasks these errors are 10⁻² of the signal.
        """
        with torch.autocast(x.device.type, enabled=False):
            first = self.readout(h.float())
            self.first_pass = first
            err = torch.cat([x[:, :1], x[:, 1:] - first[:, :-1]], 1)
            sq = F.pad(err.detach() ** 2, (window - 1, 0))
            count = torch.arange(1, x.shape[1] + 1, device=x.device).clamp(max=window)
            scale = (F.avg_pool1d(sq[:, None], window, 1)[:, 0] * window / count).sqrt()
            scale = scale.clamp(min=1e-4)
            if not self.cfg.feedback:
                err, scale = torch.zeros_like(err), torch.ones_like(scale)
            feats = torch.stack([err / scale, x, scale.log()], -1)
        return first, scale, feats

    def forward(
        self, x: Tensor, return_hidden: bool = False
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """``x``: ``(B, T)`` → predictions ``(B, T)``; optionally the L + 1 residual states."""
        T = x.shape[1]
        if self.cfg.max_len < T:
            raise ValueError(f"sequence length {T} exceeds max_len {self.cfg.max_len}")
        h = self.embed(x.unsqueeze(-1)) + self.pos(torch.arange(T, device=x.device))
        hidden = [h]
        half = self.cfg.n_layer // 2 if self.cfg.passes == 2 else -1
        scale: Tensor | None = None
        first: Tensor | None = None
        for i, blk in enumerate(self.blocks):
            if i == half:
                first, scale, feats = self._feed_back(x, h)
                h = h + self.embed2(feats)
            h = blk(h)
            hidden.append(h)
        if first is None or scale is None:
            pred = self.readout(h)
        else:
            with torch.autocast(x.device.type, enabled=False):
                rest = self.head2(self.ln_f2(h.float())).squeeze(-1)
                pred = first + scale * rest
        return (pred, hidden) if return_hidden else pred
