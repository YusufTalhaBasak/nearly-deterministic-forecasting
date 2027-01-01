"""Windows, quality rule and readers of the physical signals; the report on known answers."""

from __future__ import annotations

import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
data = importlib.import_module("physical_data")


def test_both_rates_end_at_the_same_sample() -> None:
    w = np.arange(data.LENGTH, dtype=float)[None]
    for rate, step in data.RATES.items():
        x, y = data.contexts(w, rate)
        assert x.shape == (1, data.N) and y.shape == (1, data.H)
        assert x[0, -1] == data.START - 1
        assert y[0, 0] == data.START - 1 + step
        assert np.all(np.diff(np.concatenate([x[0], y[0]])) == step)
    assert data.contexts(w, "slow")[1].max() == data.LENGTH - 1


def test_quality_rule() -> None:
    rng = np.random.default_rng(0)
    w = rng.standard_normal((4, data.LENGTH))
    w[1, 100] = np.nan  # a missing sample
    w[2, 1000 : data.START] = 1.0  # a flat line
    w[3] = np.repeat(w[3, : data.LENGTH // 4 + 1], 4)[: data.LENGTH]  # a coarse staircase
    assert data.good(w).tolist() == [True, False, False, False]


def test_reader_of_the_patients() -> None:
    n = 60_001
    head = "Time [s], RESP, PLETH, V, AVR, II"
    rows = [f"{i / 125:.2f},{i % 7},{i % 5},0.1,0.2,{'' if i == 3 else i % 3}" for i in range(n)]
    z = data.parse_bidmc("\n".join([head, *rows]) + "\n")
    assert z["PLETH"][:6].tolist() == [0, 1, 2, 3, 4, 0]
    assert np.isnan(z["II"][3]) and np.isfinite(np.delete(z["II"], 3)).all()
    with pytest.raises(ValueError, match="8 minutes"):
        data.parse_bidmc("\n".join([head, *rows[:1000]]))
    slower = [f"{i / 100:.2f},1,1,1,1,1" for i in range(n)]
    with pytest.raises(ValueError, match="at 100"):
        data.parse_bidmc("\n".join([head, *slower]))


def test_reader_of_the_tides() -> None:
    rows = [{"t": "", "v": f"{i % 9}.5", "s": "0.0", "f": "0,0,0,0", "q": "v"} for i in range(7440)]
    x = data.parse_tide(json.dumps({"metadata": {}, "data": rows}).encode())
    assert x is not None and x[:3].tolist() == [0.5, 1.5, 2.5]
    rows[5]["v"] = ""
    x = data.parse_tide(json.dumps({"data": rows}).encode())
    assert x is not None and np.isnan(x[5])
    assert data.parse_tide(json.dumps({"data": rows[1:]}).encode()) is None
    assert data.parse_tide(b'{"error": {"message": "No data was found."}}') is None


def test_reader_of_the_ground_motion() -> None:
    obspy = pytest.importorskip("obspy")
    start = obspy.UTCDateTime(2026, 9, 1, 12)
    x = np.random.default_rng(0).integers(-999, 999, 3600 * 40).astype(np.int32)

    def body(cuts: list[tuple[int, int]]) -> bytes:
        traces = []
        for a, b in cuts:
            stats = {"network": "IU", "station": "ANMO", "channel": "BHZ", "sampling_rate": 40.0}
            traces.append(obspy.Trace(x[a:b], stats | {"starttime": start + a / 40}))
        out = io.BytesIO()
        obspy.Stream(traces).write(out, format="MSEED")
        return out.getvalue()

    whole = data.parse_ground(body([(0, len(x))]))
    assert whole is not None and np.array_equal(whole, x)
    gap = data.parse_ground(body([(0, 1000), (1100, len(x))]))
    assert gap is not None and np.isnan(gap).sum() == 100 and gap[1100] == x[1100]
    assert data.parse_ground(body([(0, 40_000)])) is None


def test_the_noise_share_by_step_reproduces_the_locked_gate() -> None:
    from foundation_confirm import gate
    from resolution_gate import noise_share

    x = np.random.default_rng(0).normal(size=(20, 256)).cumsum(1)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    w = noise_share(x, 64)
    assert np.array_equal(w < 0.3, gate(x, 64))
    assert (np.diff(w, axis=1) >= 0).all()  # the forecast gets harder with every step
