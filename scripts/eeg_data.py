"""Resting EEG: PhysioNet EEG Motor Movement/Imagery Dataset (Schalk et al., BCI2000; 64 channels,
160 Hz, ODC-By 1.0, doi:10.13026/C28G6P)."""

from __future__ import annotations

import numpy as np

BASE = "https://physionet.org/files/eegmmidb/1.0.0"
WIN = 257


def read_edf(raw: bytes) -> np.ndarray:
    """Minimal EDF reader: physical values, shape (signals, samples), annotations dropped."""
    hdr = raw[:256].decode("ascii", "replace")
    n_rec, ns = int(hdr[236:244]), int(hdr[252:256])
    sh = raw[256 : 256 + ns * 256].decode("ascii", "replace")

    def field(offset: int, width: int) -> list[str]:
        base = offset * ns
        return [sh[base + i * width : base + (i + 1) * width].strip() for i in range(ns)]

    labels = field(0, 16)
    pmin = np.array(field(104, 8), float)
    pmax = np.array(field(112, 8), float)
    dmin = np.array(field(120, 8), float)
    dmax = np.array(field(128, 8), float)
    nsamp = np.array(field(216, 8), int)
    flat = np.frombuffer(raw[256 + ns * 256 :], dtype="<i2")
    rec_len = int(nsamp.sum())
    data = flat[: n_rec * rec_len].reshape(n_rec, rec_len)
    out = []
    starts = np.concatenate([[0], np.cumsum(nsamp)])
    for i in range(ns):
        if "Annotation" in labels[i]:
            continue
        d = data[:, starts[i] : starts[i + 1]].reshape(-1).astype(np.float64)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        out.append((d - dmin[i]) * gain + pmin[i])
    return np.stack(out)


def windows(sig: np.ndarray) -> np.ndarray:
    n = sig.shape[1] // WIN
    w = sig[:, : n * WIN].reshape(sig.shape[0], n, WIN).reshape(-1, WIN)
    w = w - w[:, :256].mean(1, keepdims=True)
    sd = w[:, :256].std(1, keepdims=True)
    keep = sd[:, 0] > 1e-9
    return np.asarray(w[keep] / sd[keep])
