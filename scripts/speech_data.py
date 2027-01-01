"""Read speech: LibriSpeech dev-clean (Panayotov et al., 2015; CC BY 4.0), at 8 and 16 kHz."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URLS = (
    "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "https://us.openslr.org/resources/12/dev-clean.tar.gz",
)
WIN = 257


def fetch(cache: Path) -> Path:
    root = cache / "LibriSpeech" / "dev-clean"
    if root.exists():
        return root
    cache.mkdir(parents=True, exist_ok=True)
    tgz = cache / "dev-clean.tar.gz"
    if not tgz.exists():
        for url in URLS:
            try:
                print(f"downloading {url}", flush=True)
                urllib.request.urlretrieve(url, tgz)
                break
            except OSError as err:
                print(f"  failed: {err}", flush=True)
        else:
            raise RuntimeError("could not download LibriSpeech dev-clean")
    with tarfile.open(tgz) as tf:
        tf.extractall(cache, filter="data")
    return root


def speech_windows(sig: np.ndarray, rng: np.random.Generator, max_w: int) -> np.ndarray:
    n = len(sig) // WIN
    w = sig[: n * WIN].reshape(n, WIN).astype(np.float64)
    rms = np.sqrt((w[:, :256] ** 2).mean(1))
    w = w[rms >= 0.25 * np.percentile(rms, 95)]
    w = w - w[:, :256].mean(1, keepdims=True)
    sd = w[:, :256].std(1, keepdims=True)
    w = w[sd[:, 0] > 1e-9] / sd[sd[:, 0] > 1e-9]
    if len(w) > max_w:
        w = w[np.sort(rng.choice(len(w), max_w, replace=False))]
    return np.asarray(w)
