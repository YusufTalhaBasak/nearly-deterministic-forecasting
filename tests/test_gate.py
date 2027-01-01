"""Readers and windows of the new data; the rules of the gate test on models of known behaviour."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
data = importlib.import_module("gate_data")


def tsf(rows: list[str]) -> bytes:
    head = ["# a comment", "@relation x", "@attribute series_name string",
            "@attribute start_timestamp date", "@frequency hourly", "@data"]  # fmt: skip
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("x.tsf", "\r\n".join([*head, *rows]) + "\r\n")
    return out.getvalue()


def test_reader_of_the_monash_files() -> None:
    rows = [f"T{i}:2010-01-01 00-00-00:{i},?,{i}.5,-1e-3" for i in range(100)]
    found = data.series_of(tsf(rows), most=5)
    assert [x[0] for x in found] == [0, 24, 49, 74, 99]
    assert np.isnan(found[1][1]) and found[1][2:].tolist() == [24.5, -0.001]


def test_windows_of_ordinary_series() -> None:
    rng = np.random.default_rng(0)
    many = [rng.normal(size=4000) for _ in range(50)]
    many[0][:2400] = 3.0  # nothing moves in the first part
    many[1][3000] = np.nan
    x, g = data.ordinary_windows(many)
    assert x.shape[1] == data.CONTEXT + data.HORIZON and np.isfinite(x).all()
    assert len(np.unique(g)) == 40 and len(x) < 600
    few, g = data.ordinary_windows(many[2:7])
    assert len(few) == 200 and len(np.unique(g)) == 40  # the units are the times
    start = int(0.6 * 4000)
    first = (many[2] - many[2][:start].mean()) / many[2][:start].std()
    assert np.allclose(few[0], first[start - data.CONTEXT : start + data.HORIZON])


def test_reader_of_the_subjects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wfdb = pytest.importorskip("wfdb")
    n = 100 * 60 * 250 + 1
    z = np.random.default_rng(0).integers(-900, 900, (n, 3))
    for name in ("f1o01", "f2y03"):
        wfdb.wrsamp(
            name, fs=250, units=["mV"] * 3, sig_name=["RESP", "ECG", "BP"], d_signal=z,
            fmt=["212"] * 3, adc_gain=[409.6] * 3, baseline=[0] * 3, write_dir=str(tmp_path),
        )  # fmt: skip

    def fetch(url: str) -> bytes | None:
        path = tmp_path / url.split("/")[-1]
        return path.read_bytes() if path.exists() else None

    monkeypatch.setattr(data, "fetch", fetch)
    found = data.fantasia()
    assert {s: list(v) for s, v in found.items()} == {
        s: ["f1o01", "f2y03"] for s in ("breath", "heart", "pressure")
    }
    assert np.allclose(found["pressure"]["f2y03"], z[:, 2] / 409.6)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Path]:
    """Small sets of nearly deterministic and of noisy series, stored like the real ones."""
    test = importlib.import_module("gate_test")
    rng = np.random.default_rng(1)

    def series(count: int, length: int) -> np.ndarray:
        t = np.arange(length) + rng.uniform(0, 900, (count, 1))
        return np.asarray(np.sin(t / 37) + 0.4 * np.sin(t / 11) + 1e-4 * rng.normal(size=t.shape))

    def noisy(count: int, length: int) -> np.ndarray:
        return np.asarray(series(count, length) + rng.normal(size=(count, length)))

    fresh, made = {}, {}
    for s in data.PHYSICAL:
        kind = noisy if s == "heart" else series
        z = made if s == "chaos" else fresh
        z |= {f"{s}__x": kind(48, data.LENGTH), f"{s}__group": np.repeat(np.arange(24), 2)}
    for s in data.ORDINARY:
        kind = series if s == "weather" else noisy
        fresh |= {f"{s}__x": kind(48, 608), f"{s}__group": np.repeat(np.arange(24), 2)}
    monkeypatch.setattr("foundation_confirm.TASKS", 60)
    made |= data.tasks()
    np.savez(tmp_path / "fresh.npz", **fresh)
    np.savez(tmp_path / "made.npz", **made)
    sha = hashlib.sha256((tmp_path / "made.npz").read_bytes()).hexdigest()
    monkeypatch.setattr(test, "MADE_SHA", sha)
    sets = test.load(tmp_path)
    test.lock(sets, tmp_path)
    return test, sets, tmp_path


def imprecise(sets: Any, folder: Path, test: Any, late: float) -> None:
    """Models whose error is a fixed share of the power of their input, as in the diagnosis.  From
    step 5 on they are more precise by the factor ``late``, and then the filter only harms."""
    (folder / "raw").mkdir(exist_ok=True)
    rng = np.random.default_rng(2)
    rho = test.resolutions()
    for m in test.MODELS:
        out = {}
        for s, d in sets.items():
            y = d["y"]
            size = np.sqrt(rho[m] / 0.45 * np.where(np.arange(y.shape[1]) < 4, 1, late))
            out[f"{s}__k0"] = y + size * rng.normal(size=y.shape)
            out[f"{s}__k3"] = size * rng.normal(size=y.shape)  # the residual itself is noise
        np.savez(folder / "raw" / f"raw_{m}.npz", **out)


def test_rules_on_models_that_follow_the_diagnosis(world: tuple[Any, Any, Path]) -> None:
    test, sets, folder = world
    locked = json.loads((folder / "lock.json").read_text())
    assert test.digest(test.load(folder)) == locked["sha256 of the windows"]
    imprecise(sets, folder, test, late=1.0)
    out = test.report(sets, test.forecasts(sets, folder / "raw"), locked)
    assert out["rule 3"]["met"] and out["rule 3"]["cases"] > 20
    assert out["rule 5"]["met"]
    assert (
        out["rule 1"]["cases"] == out["rule 2"]["cases"] == 17 * 7 and out["rule 4"]["cases"] == 21
    )


def test_a_gate_that_harms_is_noticed(world: tuple[Any, Any, Path]) -> None:
    test, sets, folder = world
    locked = json.loads((folder / "lock.json").read_text())
    imprecise(sets, folder, test, late=1e-6)
    out = test.report(sets, test.forecasts(sets, folder / "raw"), locked)
    harmed = out["rule 6"]["missed by the gate at 0.3"]
    assert len(harmed) > len(out["rule 1"]["missed"])
