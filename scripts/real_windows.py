"""Save a fixed subsample of windows of resting EEG and read speech.

The recordings are cut by ``eeg_data.py`` and ``speech_data.py``, then
``--per-group`` windows per subject (EEG, per condition) or per speaker (speech, per rate) are
drawn with a fixed seed.  Each saved window keeps its index among all windows
of its condition.

    python scripts/real_windows.py --eeg-cache data/eegmmidb \\
        --speech-cache data/librispeech \\
        --out experiments/real_windows/real_windows.npz
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eeg_data import BASE, read_edf, windows
from speech_data import fetch, speech_windows


def pick(groups: np.ndarray, per_group: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = []
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        take = min(per_group, len(members))
        idx.append(np.sort(rng.choice(members, take, replace=False)))
    return np.concatenate(idx)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--eeg-cache", type=Path, default=Path("data/eegmmidb"))
    ap.add_argument("--speech-cache", type=Path, default=Path("data/librispeech"))
    ap.add_argument("--subjects", type=int, default=20)
    ap.add_argument("--speakers", type=int, default=40)
    ap.add_argument("--windows-per-speaker", type=int, default=400)
    ap.add_argument("--per-group", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out: dict[str, np.ndarray] = {}

    # EEG
    args.eeg_cache.mkdir(parents=True, exist_ok=True)
    for run, cond in (("R01", "eyes_open"), ("R02", "eyes_closed")):
        ws, subj = [], []
        for s in range(1, args.subjects + 1):
            name = f"S{s:03d}{run}.edf"
            f = args.eeg_cache / name
            if not f.exists():
                with urllib.request.urlopen(f"{BASE}/S{s:03d}/{name}", timeout=60) as r:
                    f.write_bytes(r.read())
            w = windows(read_edf(f.read_bytes()))
            ws.append(w)
            subj.append(np.full(len(w), s))
        x, sid = np.concatenate(ws), np.concatenate(subj)
        idx = pick(sid, args.per_group, seed=11)
        out[f"eeg_{cond}__x"], out[f"eeg_{cond}__idx"], out[f"eeg_{cond}__group"] = (
            x[idx],
            idx,
            sid[idx],
        )
        print(f"EEG {cond}: {len(x)} windows, kept {len(idx)}", flush=True)

    # speech
    import soundfile as sf  # type: ignore[import-not-found,import-untyped,unused-ignore]
    from scipy.signal import resample_poly

    root = fetch(args.speech_cache)
    speakers = sorted(p.name for p in root.iterdir() if p.is_dir())[: args.speakers]
    for rate in (8000, 16000):
        rng = np.random.default_rng(rate)
        xs, gs = [], []
        for spk in speakers:
            wl: list[np.ndarray] = []
            for f in sorted((root / spk).rglob("*.flac")):
                audio, _fs = sf.read(f, dtype="float64")
                sig = audio if rate == 16000 else resample_poly(audio, rate, 16000)
                wl.append(speech_windows(sig, rng, args.windows_per_speaker))
                if sum(len(w) for w in wl) >= 2 * args.windows_per_speaker:
                    break
            w = np.concatenate(wl)
            if len(w) > args.windows_per_speaker:
                w = w[np.sort(rng.choice(len(w), args.windows_per_speaker, replace=False))]
            xs.append(w)
            gs.append(np.full(len(w), int(spk)))
        x, g = np.concatenate(xs), np.concatenate(gs)
        idx = pick(g, args.per_group // 2, seed=rate)
        out[f"speech_r{rate}__x"], out[f"speech_r{rate}__idx"], out[f"speech_r{rate}__group"] = (
            x[idx],
            idx,
            g[idx],
        )
        print(f"speech {rate} Hz: {len(x)} windows, kept {len(idx)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)  # type: ignore[arg-type]
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
