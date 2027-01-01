"""Signals that change slowly compared with their sampling: recordings and simulated systems.

Five recorded signals of three public sources and one simulated set.  The sources were chosen
because they record a physical quantity much faster than it changes, are open without an account and
have at least 40 independent subjects or stations; every signal of a source that fits is used.

* ``pulse``, ``breath``, ``heart``: photoplethysmogram, impedance respiration and lead II of the
  electrocardiogram at 125 Hz, 53 intensive-care patients, 8 minutes each (BIDMC PPG and Respiration
  Dataset, https://physionet.org/content/bidmc/1.0.0/).
* ``tide``: water level every 6 minutes at coastal stations of NOAA CO-OPS, January 2026
  (https://api.tidesandcurrents.noaa.gov).
* ``ground``: vertical ground velocity (channel BHZ, location 00) at the stations of the Global
  Seismographic Network IU, 1 September 2026, 12:00 to 13:00 UTC (https://service.earthscope.org).
* ``chaos``: the first bounded coordinate of the flows in the package dysts 1.0 (Gilpin 2021), from
  their stored initial conditions, 100 samples per dominant period, no noise.

Windows.  2304 consecutive samples, eight per patient or station and two per simulated system,
evenly spaced over the recording.  A forecast starts after sample 2048 of the window.  *Fast*: the
512 samples before it are the context, the 64 after it the target.  *Slow*: the same with every
fourth sample, ending at the same instant.

Quality, decided before any forecast: a window is dropped if a sample is missing, or if more than
half of the steps between neighbouring samples of one of its two contexts are exactly zero (a flat
line, or a sensor too coarse to show the signal).  Nothing else is removed.

    python scripts/physical_data.py --sets pulse breath heart tide ground --out recorded.npz
    python scripts/physical_data.py --sets chaos --out chaos.npz        # needs dysts and numba
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import io
import json
import multiprocessing
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

N, H, STRIDE = 512, 64, 4
START = N * STRIDE  # the forecast starts here
LENGTH = START + H * STRIDE
RATES = {"fast": 1, "slow": STRIDE}
PER_GROUP = {"chaos": 2}  # windows; 8 for the recordings
HEART_SIGNALS = {"pulse": "PLETH", "breath": "RESP", "heart": "II"}
SETS = ("pulse", "breath", "heart", "tide", "ground", "chaos")
Series = dict[str, np.ndarray]  # name of the patient, station or system: samples

BIDMC = "https://physionet.org/files/bidmc/1.0.0/bidmc_csv/bidmc_{:02d}_Signals.csv"
TIDES = (
    "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=water_level"
    "&application=research&begin_date=20260101&end_date=20260131&datum=STND&station={}"
    "&time_zone=gmt&units=metric&format=json"
)
TIDE_SAMPLES = 31 * 240
TIDE_STATIONS = """
8410140 8413320 8418150 8443970 8447930 8449130 8452660 8454000 8461490 8467150 8510560 8516945
8518750 8531680 8534720 8536110 8545240 8551910 8557380 8570283 8574680 8575512 8594900 8632200
8638610 8651370 8656483 8658120 8661070 8665530 8670870 8720218 8721604 8723214 8724580 8725110
8726520 8727520 8729840 8735180 8747437 8761724 8770570 8771450 8775870 8779770 9410170 9410230
9410660 9410840 9412110 9413450 9414290 9414750 9415020 9418767 9419750 9431647 9432780 9435380
9439040 9440910 9443090 9444900 9447130 9450460 9451600 9452210 9454050 9455500 9455760 9455920
9457292 9459450 9461380 9462620 1611400 1612340 1615680 1617760 1619910 1630000 1770000 1820000
1890000 9755371 9751401 9759110
"""
GROUND = (
    "https://service.earthscope.org/fdsnws/dataselect/1/query?net=IU&sta={}&loc=00&cha=BHZ"
    "&start=2026-09-01T12:00:00&end=2026-09-01T13:00:00"
)
GROUND_STATIONS = """
ADK AFI ANMO BBSR BILL CASY CCM CHTO COLA COR CTAO DAV DWPF FUNA FURI GNI GRFO GUMO HKT HNR HRV
INCN JOHN KBL KBS KEV KIEV KIP KMBO KNTN KONO KOWA LCO LSZ LVC MA2 MACI MAJO MAKZ MBWA MIDW MSKU
NWAO OTAV PAB PAYG PET PMG PMSA POHA PTCN PTGA QSPA RAO RAR RCBR RSSD SAML SBA SDV SFJD SJG SLBS
SNZO SSPA TARA TATO TEIG TIXI TRIS TRQA TSUM TUC ULN WAKE WCI WVT XMAS YAK YSS
"""


def fetch(url: str, tries: int = 4) -> bytes | None:
    """Content of a page; None if the server says that there is nothing."""
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "research"})
            with urllib.request.urlopen(request, timeout=120) as r:
                body: bytes = r.read()
            return body or None  # 204: no data
        except urllib.error.HTTPError as err:
            if err.code in (400, 404):
                return None
            problem = str(err)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            problem = str(err)
        time.sleep(5 * (attempt + 1))
    print(f"  given up: {url} ({problem})")
    return None


def fetch_all(
    names: Iterable[str], get: Callable[[str], np.ndarray | None], workers: int
) -> Series:
    names = list(names)

    def safe(name: str) -> np.ndarray | None:
        try:
            return get(name)
        except Exception as err:
            print(f"  {name}: {type(err).__name__}: {err}", flush=True)
            return None

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        found = list(pool.map(safe, names))
    out = {n: x for n, x in zip(names, found, strict=True) if x is not None}
    print(f"  {len(out)} of {len(names)} delivered; missing: {[n for n in names if n not in out]}")
    return out


def parse_bidmc(text: str) -> Series:
    """Columns of one patient by name; an empty cell is a missing sample."""
    rows = [line.split(",") for line in text.strip().splitlines()]
    names = [c.strip() for c in rows[0]]
    z = np.array([[float(c) if c.strip() else np.nan for c in r] for r in rows[1:]])
    rate = (len(z) - 1) / (z[-1, 0] - z[0, 0])  # the times are rounded: use the whole span
    if abs(rate - 125) > 1 or len(z) < 50_000:
        raise ValueError(f"expected 8 minutes at 125 Hz, found {len(z)} samples at {rate:.1f} Hz")
    return {n: z[:, j] for j, n in enumerate(names)}


def bidmc() -> dict[str, Series]:
    patients = [str(i) for i in range(1, 54)]
    tables: dict[str, Series] = {}

    def get(i: str) -> np.ndarray | None:
        body = fetch(BIDMC.format(int(i)))
        if body is None:
            return None
        tables[i] = parse_bidmc(body.decode())
        return np.empty(0)

    fetch_all(patients, get, 4)
    if tables:
        print("  columns of the first patient:", list(next(iter(tables.values()))))
    return {
        s: {i: tables[i][column] for i in patients if i in tables and column in tables[i]}
        for s, column in HEART_SIGNALS.items()
    }


def parse_tide(body: bytes) -> np.ndarray | None:
    data = json.loads(body).get("data")
    if not data or len(data) != TIDE_SAMPLES:
        return None  # a gap would shift the samples after it
    return np.array([float(r["v"]) if r["v"] not in ("", None) else np.nan for r in data])


def tides() -> Series:
    def get(station: str) -> np.ndarray | None:
        body = fetch(TIDES.format(station))
        time.sleep(0.5)  # the service asks for pauses
        return None if body is None else parse_tide(body)

    return fetch_all(TIDE_STATIONS.split(), get, 2)


def parse_ground(body: bytes) -> np.ndarray | None:
    read: Any = importlib.import_module("obspy").read
    traces = read(io.BytesIO(body))
    traces.merge()  # samples of a gap are masked
    if len(traces) != 1:
        return None
    x = np.ma.filled(np.ma.asarray(traces[0].data, dtype=np.float64), np.nan)
    rate = traces[0].stats.sampling_rate
    return np.asarray(x) if len(x) >= 0.99 * 3600 * rate else None


def ground() -> Series:
    def get(station: str) -> np.ndarray | None:
        body = fetch(GROUND.format(station))
        time.sleep(0.5)
        return None if body is None else parse_ground(body)

    return fetch_all(GROUND_STATIONS.split(), get, 2)


def simulate(name: str) -> np.ndarray | None:
    """Two stretches of LENGTH samples of one system, ten periods apart, after ten periods."""
    from scipy.integrate import solve_ivp

    model = getattr(importlib.import_module("dysts.flows"), name)()
    n = 2 * LENGTH + 2000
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
    x = y[0]
    return np.concatenate([x[1000 : 1000 + LENGTH], x[-LENGTH:]])


def chaos(limit: float = 240.0) -> Series:
    path = Path(importlib.import_module("dysts").__file__ or "").parent / "data"
    names = sorted(json.loads((path / "chaotic_attractors.json").read_text()))
    out: Series = {}
    failed: list[str] = []
    with multiprocessing.get_context("spawn").Pool(2, maxtasksperchild=8) as pool:
        jobs = {n: pool.apply_async(simulate, (n,)) for n in names}
        for n, job in jobs.items():
            try:
                x = job.get(limit)
            except Exception as err:
                print(f"  {n}: {type(err).__name__}", flush=True)
                x = None
            if x is None:
                failed.append(n)
            else:
                out[n] = x
        pool.terminate()
    print(f"  {len(out)} of {len(names)} systems integrated; not: {failed}")
    return out


def contexts(windows: np.ndarray, rate: str) -> tuple[np.ndarray, np.ndarray]:
    """Context (N samples) and target (H samples) of every window at one of the two rates."""
    s = RATES[rate]
    past = START - 1 - s * np.arange(N - 1, -1, -1)
    ahead = START - 1 + s * np.arange(1, H + 1)
    return windows[:, past], windows[:, ahead]


def good(windows: np.ndarray) -> np.ndarray:
    keep = np.isfinite(windows).all(1)
    for rate in RATES:
        still = np.diff(contexts(windows, rate)[0], axis=1) == 0
        keep &= still.mean(1) <= 0.5
    return np.asarray(keep)


def cut(series: Series, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows, the number of the patient, station or system, and the names."""
    windows, group = [], []
    names = list(series)
    for g, n in enumerate(names):
        x = series[n]
        for t in np.linspace(0, len(x) - LENGTH, count).astype(int):
            windows.append(x[t : t + LENGTH])
            group.append(g)
    w, g_ = np.stack(windows), np.array(group)
    keep = good(w)
    print(f"  {keep.sum()} of {len(keep)} windows kept, {len(np.unique(g_[keep]))} groups")
    return w[keep], g_[keep], np.array(names)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sets", nargs="+", choices=SETS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = dict(np.load(args.out)) if args.out.exists() else {}
    sources: dict[str, Callable[[], dict[str, Series]]] = {
        "bidmc": bidmc,
        "tide": lambda: {"tide": tides()},
        "ground": lambda: {"ground": ground()},
        "chaos": lambda: {"chaos": chaos()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for source, load in sources.items():
        wanted = [s for s in args.sets if s == source or (source == "bidmc" and s in HEART_SIGNALS)]
        wanted = [s for s in wanted if f"{s}__x" not in out]
        if not wanted:
            continue
        print(source, flush=True)
        for s, series in load().items():
            if s not in wanted or not series:
                continue
            print(f" {s}")
            x, group, names = cut(series, PER_GROUP.get(s, 8))
            out |= {f"{s}__x": x, f"{s}__group": group, f"{s}__names": names}
        np.savez_compressed(args.out, **out)  # type: ignore[arg-type]
    missing = [s for s in args.sets if f"{s}__x" not in out]
    print("missing sets:", missing or "none", f"| {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
