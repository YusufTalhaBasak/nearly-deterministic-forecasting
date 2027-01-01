"""New data for the test of the gate at the resolution of the model (``gate_test.py``).

Nothing here was used before in this project.  Recordings:

* ``breath``, ``heart``, ``pressure``: respiration, electrocardiogram and blood pressure at 250 Hz
  of 40 healthy subjects, two hours each, pressure of 20 (Fantasia Database, PhysioNet; Iyengar et
  al. 1996).  Other people, another sensor and twice the rate of those in ``physical_data.py``.
* ``tide``: water level every 6 minutes in July 2025 at NOAA stations that were not used before.
* ``ground``: vertical ground velocity (BHZ, location 00) at the stations of the network II, another
  operator than before, 10 June 2026, 00:00 to 01:00 UTC.
* ``pedestrians``, ``air``, ``weather``, ``wind``, ``demand``: five ordinary data sets of the Monash
  archive (Godahewa et al. 2021): hourly pedestrian counts in Melbourne, hourly air quality in
  Beijing and London, hourly weather at one place, power of Australian wind farms every minute and
  electricity demand of five Australian states every half hour.

Made here once and stored with a checksum (``--made``):

* ``chaos``: the systems of ``physical_data.py``, but their second coordinate, 80 periods later.
* ``tail``, ``prior``, ``resonant``: 1000 new AR tasks each, as in ``foundation_confirm.py``.

Windows of the physical signals: as in ``physical_data.py`` (2304 samples, forecast after sample
2048, two rates, the same quality rule), eight per subject or station, two per system.  Ordinary
data: context 512, horizon 96, forecasts in the last 40 % of each series, which is standardised by
its first 60 %; 40 evenly spaced series with 15 windows each.  ``weather`` and ``demand`` have
fewer than 20 series: all of them, 40 times of forecast each, and the times are the units of the
bootstrap.  A window is dropped if a sample is missing or if its context is constant.

    python scripts/gate_data.py --out fresh.npz          # needs obspy and wfdb; continues
    python scripts/gate_data.py --made --out made.npz    # needs dysts and numba
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import io
import tempfile
import time
import warnings
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

import physical_data as pd
from physical_data import LENGTH, Series, cut, fetch, fetch_all

PHYSICAL = ("breath", "heart", "pressure", "tide", "ground", "chaos")
ORDINARY = ("pedestrians", "air", "weather", "wind", "demand")
SYNTHETIC = ("tail", "prior", "resonant")
CONTEXT, HORIZON, FEW = 512, 96, 20
FEWEST_GROUPS = {"pressure": 10, "breath": 20, "heart": 20, "tide": 30, "ground": 15}

FANTASIA = "https://physionet.org/files/fantasia/1.0.0/{}"
SUBJECTS = [f"f{half}{age}{i:02d}" for half in "12" for age in "oy" for i in range(1, 11)]
FANTASIA_SIGNALS = {"breath": "RESP", "heart": "ECG", "pressure": "BP"}
TIDES = (
    "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=water_level"
    "&application=research&begin_date=20250701&end_date=20250731&datum=STND&station={}"
    "&time_zone=gmt&units=metric&format=json"
)
STATIONS = """
8411060 8419870 8447435 8452944 8454049 8465705 8519483 8537121 8539094 8540433 8551762
8555889 8571421 8571892 8573364 8573927 8577330 8631044 8635750 8636580 8637689 8639348 8652587
8654467 8658163 8720030 8720219 8720226 8720357 8722670 8723970 8725520 8726384 8726607 8726724
8728690 8729108 8729210 8732828 8735391 8737048 8738043 8739803 8741533 8760721 8760922 8761305
8761927 8762075 8764044 8764227 8766072 8767816 8767961 8768094 8770475 8770613 8770777 8771013
8771341 8772471 8773037 8773146 8773259 8773701 8773767 8774230 8774770 8775241 8775792 8776604
8779280 9411340 9414523 9414863 9415102 9415144 9416841 9437540 9439011 9440422 9441102 9442396
9449424 9449880 9451054 9452400 9452634 9453220 9454240 9455090 9457804 9459881 9461710 9463502
9468333 9468756 9491094 9497645
"""
GROUND = (
    "https://service.earthscope.org/fdsnws/dataselect/1/query?net=II&sta={}&loc=00&cha=BHZ"
    "&start=2026-06-10T00:00:00&end=2026-06-10T01:00:00"
)
GROUND_STATIONS = """
AAK ABKT ABPO ALE ARTI ARU ASCN BFO BORG BORK BRVK CMLA COCO DGAR EFI ERM ESK FFC HOPE IBFO JTS KAPI
KDAK KIV KURK KWAJ KWJN LVZ MBAR MSEY MSVF NIL NNA NRIL NVS OBN PALK PFO RAYN RPN SACV SHEL SIMI SUR
TAU TLY UOSS WRAB XBFO XPFO
"""
MONASH = {  # record at Zenodo, file, md5
    "pedestrians": ("4656626", "pedestrian_counts_dataset", "420043b57ed8577564d299742e8acf97"),
    "air": (
        "4656719", "kdd_cup_2018_dataset_with_missing_values", "bd6af1e03c576b6c95c5e4b58aba831f",
    ),
    "weather": ("5184708", "oikolab_weather_dataset", "40675cede7f925e3f0734ccd813f761b"),
    "wind": (
        "4654909", "wind_farms_minutely_dataset_with_missing_values",
        "b33eb66a9b63f0ae93d17a88b32cd28e",
    ),
    "demand": (
        "4659727", "australian_electricity_demand_dataset", "c9ec3ee8e81cd78d9edd2a29a7a2640b",
    ),
}  # fmt: skip
MIRRORS = (
    "https://zenodo.org/records/{record}/files/{file}.zip?download=1",
    "https://huggingface.co/datasets/Monash-University/monash_tsf/resolve/main/data/{file}.zip",
)
Arrays = dict[str, np.ndarray]


def fantasia() -> dict[str, Series]:
    wfdb: Any = importlib.import_module("wfdb")
    warnings.filterwarnings("ignore", "rdrecord")  # one line per subject otherwise
    tables: dict[str, Series] = {}

    def get(name: str) -> np.ndarray | None:
        head, body = (fetch(FANTASIA.format(f"{name}.{end}")) for end in ("hea", "dat"))
        if head is None or body is None:
            return None
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / f"{name}.hea").write_bytes(head)
            (Path(folder) / f"{name}.dat").write_bytes(body)
            r = wfdb.rdrecord(str(Path(folder) / name))
        if r.fs != 250 or r.sig_len < 100 * 60 * 250:
            raise ValueError(f"expected two hours at 250 Hz, found {r.sig_len} at {r.fs} Hz")
        tables[name] = {n.strip().upper(): r.p_signal[:, j] for j, n in enumerate(r.sig_name)}
        return np.empty(0)

    fetch_all(SUBJECTS, get, 4)
    return {
        s: {n: tables[n][c] for n in SUBJECTS if n in tables and c in tables[n]}
        for s, c in FANTASIA_SIGNALS.items()
    }


def slowly(
    url: str, names: Iterable[str], read: Callable[[bytes], np.ndarray | None]
) -> Callable[[], Series]:
    def get(name: str) -> np.ndarray | None:
        body = fetch(url.format(name))
        time.sleep(0.5)  # the services ask for pauses
        return None if body is None else read(body)

    return lambda: fetch_all(names, get, 2)


def series_of(archive: bytes, most: int = 80) -> list[np.ndarray]:
    """Evenly spaced series of a file in the format .tsf; a question mark is a missing value."""
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        name = next(n for n in z.namelist() if n.endswith(".tsf"))

        def lines() -> Iterable[bytes]:
            with z.open(name) as f:
                found = False
                for line in f:
                    if found and line.strip():
                        yield line
                    found = found or line.strip().lower() == b"@data"

        count = sum(1 for _ in lines())
        wanted = set(np.linspace(0, count - 1, min(count, most)).astype(int).tolist())
        return [
            np.array(line.rsplit(b":", 1)[1].replace(b"?", b"nan").split(b","), dtype=np.float64)
            for i, line in enumerate(lines())
            if i in wanted
        ]


def ordinary_windows(series: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    use = []
    for x in series:
        first = x[: int(0.6 * len(x))]
        if len(x) < 4 * (CONTEXT + HORIZON) or not np.nanstd(first) > 0:
            continue  # too short, or nothing moves
        use.append((x - np.nanmean(first)) / np.nanstd(first))
    few = len(use) < FEW
    if not few:
        use = [use[i] for i in np.linspace(0, len(use) - 1, min(40, len(use))).astype(int)]
    windows, group = [], []
    for g, x in enumerate(use):
        for j, t in enumerate(np.linspace(int(0.6 * len(x)), len(x) - HORIZON, 40 if few else 15)):
            w = x[int(t) - CONTEXT : int(t) + HORIZON]
            if np.isfinite(w).all() and w[:CONTEXT].std() > 1e-9:
                windows.append(w)
                group.append(j if few else g)
    print(f"  {len(use)} series, {len(windows)} windows, {len(set(group))} units", flush=True)
    return np.stack(windows), np.array(group)


def monash(name: str) -> tuple[np.ndarray, np.ndarray] | None:
    record, file, md5 = MONASH[name]
    for mirror in MIRRORS:
        body = fetch(mirror.format(record=record, file=file))
        if body is not None and hashlib.md5(body).hexdigest() == md5:
            return ordinary_windows(series_of(body))
        print(f"  {file}: not delivered, or other content, by {mirror.split('/')[2]}")
    return None


def download(path: Path) -> None:
    out: Arrays = dict(np.load(path)) if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    physical: dict[tuple[str, ...], Callable[[], dict[str, Series]]] = {
        tuple(FANTASIA_SIGNALS): fantasia,
        ("tide",): lambda: {"tide": slowly(TIDES, STATIONS.split(), pd.parse_tide)()},
        ("ground",): lambda: {"ground": slowly(GROUND, GROUND_STATIONS.split(), pd.parse_ground)()},
    }
    assert set(pd.TIDE_STATIONS.split()).isdisjoint(STATIONS.split())
    for sets, load in physical.items():
        if all(f"{s}__x" in out for s in sets):
            continue
        print(", ".join(sets), flush=True)
        for s, series in load().items():
            if not series:
                continue
            print(f" {s}")
            x, group, names = cut(series, 8)
            if len(np.unique(group)) < FEWEST_GROUPS[s]:
                print(f"  only {len(np.unique(group))} subjects or stations: not stored")
                continue
            out |= {f"{s}__x": x, f"{s}__group": group, f"{s}__names": names}
        np.savez_compressed(path, **out)  # type: ignore[arg-type]
    for s in ORDINARY:
        if f"{s}__x" in out:
            continue
        print(s, flush=True)
        found = monash(s)
        if found is not None:
            out |= {f"{s}__x": found[0], f"{s}__group": found[1]}
            np.savez_compressed(path, **out)  # type: ignore[arg-type]
    missing = [s for s in (*FEWEST_GROUPS, *ORDINARY) if f"{s}__x" not in out]
    if missing:
        raise SystemExit(f"MISSING: {missing}. Run the cell again; what is there is kept.")
    print("all sets are there")


def simulate(name: str) -> np.ndarray | None:
    """Two stretches of the second coordinate of one system, after 80 periods."""
    from scipy.integrate import solve_ivp

    model = getattr(importlib.import_module("dysts.flows"), name)()
    n = 8000 + 2 * LENGTH + 1000
    t = np.arange(n) * model.period / 100
    size = np.where(np.asarray(model.std) > 0, model.std, 1.0)
    with np.errstate(all="ignore"):
        s = solve_ivp(
            lambda t, y: np.asarray(model.rhs(y, t), dtype=np.float64),
            (0.0, t[-1]), np.asarray(model.ic, dtype=np.float64), method="LSODA", t_eval=t,
            rtol=1e-11, atol=1e-11 * size,
        )  # fmt: skip
    if s.y.shape[1] != n or not np.isfinite(s.y).all():
        return None
    y = s.y
    if hasattr(model, "_postprocessing"):  # maps angles and phases to bounded values
        y = np.stack([np.broadcast_to(v, n) for v in model._postprocessing(*y)])
    x = y[1]
    return np.concatenate([x[8000 : 8000 + LENGTH], x[-LENGTH:]])


def tasks() -> Arrays:
    from foundation_confirm import H_AR, N_AR, TASKS, representable
    from foundation_horizon import horizon_variance, run_forward
    from nearly_deterministic.ar import sample_ar_batch, sample_tail_batch
    from nearly_deterministic.training import RunConfig

    data = RunConfig.from_json("configs/gpt_eta_L6_long.json").data
    resonant = dataclasses.replace(data, p_min=4, p_max=8, rho_min=0.97, rho_max=0.999)
    seed, out = [2026, 12, 27], {}
    for name, b in (
        ("tail", sample_tail_batch(data, 2 * TASKS, N_AR, 1e-3, rng=[*seed, 1])),
        ("prior", sample_ar_batch(data, 2 * TASKS, N_AR, rng=[*seed, 2])),
        ("resonant", sample_ar_batch(resonant, 2 * TASKS, N_AR, rng=[*seed, 3])),
    ):
        a, s2 = np.asarray(b.a), np.asarray(b.noise_var)
        keep = np.flatnonzero(representable(a, s2))[:TASKS]
        x, a, s2 = np.asarray(b.x)[keep], a[keep], s2[keep]
        out |= {
            f"{name}__x": x,
            f"{name}__target": run_forward(a, x, np.zeros((len(x), H_AR))),
            f"{name}__v": horizon_variance(a, s2, H_AR),
        }
        print(f"  {name}: {len(x)} tasks, noise {s2.min():.1e} to {s2.max():.1e}")
    return out


def make(path: Path) -> None:
    out = tasks()
    pd.simulate = simulate  # the pool of physical_data.py, with this module's stretch
    x, group, names = cut(pd.chaos(), 2)
    out |= {"chaos__x": x, "chaos__group": group, "chaos__names": names}
    np.savez_compressed(path, **out)  # type: ignore[arg-type]
    print(path, hashlib.sha256(path.read_bytes()).hexdigest())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--made", action="store_true", help="simulated systems and AR tasks")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    make(args.out) if args.made else download(args.out)


if __name__ == "__main__":
    main()
