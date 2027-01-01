#!/usr/bin/env python3
"""Train the in-context GPT on random AR(p) tasks.

Re-running the same command resumes from ``<out>/checkpoint.pt``.

Examples
--------
    python scripts/train.py --config configs/gpt_eta_L6_d512_long.json --seed 0 \\
        --out runs/gpt_eta_L6d512_s0
    python scripts/train.py --config configs/debug.json --out runs/debug      # CPU smoke test
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from nearly_deterministic.training import RunConfig, train


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, default=Path("configs/gpt_eta_L6_d512_long.json"))
    ap.add_argument("--out", type=Path, required=True, help="run directory (created/resumed)")
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--steps", type=int, default=None, help="override the number of steps")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="end this session after N steps (checkpointed; re-run to continue)",
    )
    args = ap.parse_args()

    cfg = RunConfig.from_json(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.steps is not None:
        cfg.train = replace(cfg.train, steps=args.steps)
    final = train(cfg, args.out, device=args.device, stop_after=args.stop_after)
    print("final:", final)


if __name__ == "__main__":
    main()
