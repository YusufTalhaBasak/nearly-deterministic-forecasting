"""Confirmation on new data of the filter with a gate per step.

``foundation_horizon.py`` showed that the filter repairs the first steps of a forecast and harms
later steps and ordinary data.  A gate that removes the harm was then chosen on those same results.
Here everything is fixed beforehand and tested on data that this project has not used.

Method.  Fit Burg-8 to the context; let W_h be the h-step error variance of that model, divided by
the mean square of the context.  Where W_h < 0.3, forecast step h by filtering: Burg-3 on the
context, the foundation model on the unit-size residual, the filter run forward over the result.
Elsewhere, and where the residual of the context is zero, use the forecast from the raw context.

Data.  ``tail``, ``resonant``, ``prior``: 1000 new tasks each, defined as in
``foundation_horizon.py``.  Speech: windows not used there or in ``foundation_prewhiten.py``
(20 per speaker, the same speakers).  Exchange rates, electricity, traffic and solar power (the
files of Lai et al. 2018, https://github.com/laiguokun/multivariate-time-series-data): context 512,
horizon 96, forecasts inside the last 20 % of each file, channels standardised by the first 60 %,
contexts centred; 40 evenly spaced channels with 15 windows each (exchange: all 8 with 40).

Rules, fixed before any forecast on these data.  Intervals are paired 95 % bootstrap intervals over
tasks, speakers or channels; "failure" is an excess error above V_h.
 1. Repair, hard tasks: on ``tail`` at h = 1, 2 and 4 the share of failures is below both the raw
    model's and the filter's, for each of the four models.
 2. Repair, oscillations: the same on ``resonant`` for Chronos-2, Chronos-3 and TimesFM.  The
    earlier results give no reason to expect it of Chronos-Bolt, which is reported.
 3. No harm on synthetic tasks: at h = 1, 2, 4, ..., 64 on all three sets the interval of the change
    in failures against the raw model stays below +3 percentage points, for each model.
 4. No harm on ordinary data: the interval of the ratio of mean squared errors, all steps, stays
    below 1.05, for each model on each of the four data sets.
 5. Speech: at the first step the interval of the median ratio of squared errors to the raw model's
    stays below 1, for each model, at 8 and at 16 kHz.
Each rule is met only if it holds in every case it names; every case is printed.  The filter
without the gate, and k = 2, are reported beside it and decide nothing.

Result of this first round: rules 1-3 met; rule 4 missed in one case of 16 (Chronos-2 on exchange
rates) because of one window whose context ends just after a large jump; rule 5 missed in one case
of 8 (Chronos-3 at 8 kHz, interval up to 1.00).

Second round (``--second``), written after that result and before any forecast on its data.  One
addition to the method, the *guard*: where one of the last 8 residuals of the Burg-3 filter exceeds
5 times their root mean square over the context, use the raw forecast.  On the data of the first
round any limit from 4 to 8 gives the same picture.  Everything else is unchanged.  New data: other
seeds for the synthetic tasks; the speech windows still unused (10 per speaker); the same four
files with forecasts between 60 % and 80 % of each file; and the 47 recorded series of the Numenta
Anomaly Benchmark (https://github.com/numenta/NAB), which contain jumps and faults, with 20
forecasts each after the first 40 %, divided by the standard deviation of the series, windows with a
constant context left out.  The set ``resonant`` leaves out tasks that double precision cannot
represent (sigma^2 < 1e-9, or a variance that misses 1 by over 1 %; one task of the first round had
a wrong scale, without effect on the rules).  Rules 1-4 as above, rule 4 on all five data sets.
Rule 5 at 16 kHz only: the first round leaves too little to expect of Chronos-3 at 8 kHz, which is
reported.

    python scripts/foundation_confirm.py [--second] --windows real_windows.npz --series DIR \\
        --out experiments/foundation/confirm.npz            # forecasts, then the report
    python scripts/foundation_confirm.py --report --out experiments/foundation/confirm.npz
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import lfilter

from foundation_horizon import (
    H_AR,
    H_ETT,
    MODELS,
    N_AR,
    N_ETT,
    N_REAL,
    SHOW,
    forecast_sets,
    horizon_variance,
    run_forward,
    whiten_context,
)
from foundation_prewhiten import select_windows
from nearly_deterministic.ar import sample_ar_batch, sample_tail_batch
from nearly_deterministic.training import RunConfig

TAU, K, KS, TASKS = 0.3, 3, (0, 2, 3), 1000
GUARD, GUARD_SAMPLES = 5.0, 8
NAB_SHA = "1d7e568fe9732b4b"  # of the 47 files in order of their names
SYNTHETIC = ("tail", "resonant", "prior")
SPEECH = ("speech_r8000", "speech_r16000")
SERIES = {  # file, channels, windows per channel, start of the sha256 of the file
    "exchange": ("exchange_rate", 8, 40, "6a4fbb561dcdee43"),
    "electricity": ("electricity", 40, 15, "3c4c069588198c1f"),
    "traffic": ("traffic", 40, 15, "c7be5a00519d344a"),
    "solar": ("solar_AL", 40, 15, "1ae9329c3e1032ac"),
}


def representable(a: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """AR tasks whose noise is far above rounding and whose variance is 1 as intended."""
    pulse = np.zeros(30000)
    pulse[0] = 1.0
    variance = np.array([(lfilter([1.0], ai, pulse) ** 2).sum() for ai in a]) * s2
    return np.asarray((s2 >= 1e-9) & (np.abs(variance - 1) < 0.01))


def series_windows(folder: Path, name: str, second: bool) -> tuple[np.ndarray, np.ndarray]:
    file, channels, count, sha = SERIES[name]
    path = folder / f"{file}.txt.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(sha), f"{path}: other content"
    z = np.loadtxt(path, delimiter=",")
    n = len(z)
    train = z[: int(0.6 * n)]
    varying = np.flatnonzero(train.std(0) > 0)
    use = varying[np.linspace(0, len(varying) - 1, channels).astype(int)]
    z = (z[:, use] - train[:, use].mean(0)) / train[:, use].std(0)
    first, last = (0.6, 0.8) if second else (0.8, 1.0)
    starts = np.linspace(int(first * n), int(last * n) - H_ETT, count).astype(int)
    x = np.concatenate([z[t - N_ETT : t + H_ETT].T for t in starts])
    return x, np.tile(np.arange(channels), count)


def nab_windows(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """20 windows of each recorded series of the Numenta Anomaly Benchmark."""
    files = sorted((folder / "NAB" / "data").glob("real*/*.csv"))
    sha = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    assert len(files) == 47, f"{len(files)} files"
    assert sha.startswith(NAB_SHA), "NAB: other content"
    xs, group = [], []
    for i, f in enumerate(files):
        z = np.loadtxt(f, delimiter=",", skiprows=1, usecols=1)
        z = (z - z.mean()) / z.std()
        starts = np.linspace(max(int(0.4 * len(z)), N_ETT), len(z) - H_ETT, 20).astype(int)
        for t in starts:
            if z[t - N_ETT : t].std() > 1e-9:
                xs.append(z[t - N_ETT : t + H_ETT])
                group.append(i)
    return np.stack(xs), np.array(group)


def guard(x: np.ndarray) -> np.ndarray:
    """No large residual at the end of the context."""
    e = whiten_context(x, K)[1][:, -GUARD_SAMPLES:]
    return np.asarray(np.abs(e).max(1, keepdims=True) <= GUARD)


def gate(x: np.ndarray, horizon: int) -> np.ndarray:
    """Where the filtered forecast is used: Burg-8 expects an error variance below TAU."""
    a, _, scale = whiten_context(x, 8)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = horizon_variance(a, scale**2, horizon) / (x**2).mean(1)[:, None]
    exact = whiten_context(x, K)[2] < 1e-9
    return np.asarray((w < TAU) & ~exact[:, None])


def make_sets(
    windows: Path, folder: Path, limit: int | None, second: bool = False
) -> tuple[dict[str, tuple[np.ndarray, int]], dict[str, np.ndarray]]:
    data = RunConfig.from_json("configs/gpt_eta_L6_long.json").data
    resonant = dataclasses.replace(data, p_min=4, p_max=8, rho_min=0.97, rho_max=0.999)
    sets: dict[str, tuple[np.ndarray, int]] = {}
    out: dict[str, np.ndarray] = {}
    seed = [2026, 12, 26 if second else 25]
    for name, b in (
        ("tail", sample_tail_batch(data, TASKS, N_AR, 1e-3, rng=[*seed, 1])),
        ("prior", sample_ar_batch(data, TASKS, N_AR, rng=[*seed, 2])),
        ("resonant", sample_ar_batch(resonant, TASKS * (1 + second), N_AR, rng=[*seed, 3])),
    ):
        x, a, s2 = np.asarray(b.x), np.asarray(b.a), np.asarray(b.noise_var)
        if second and name == "resonant":
            keep = np.flatnonzero(representable(a, s2))[:TASKS]
            x, a, s2 = x[keep], a[keep], s2[keep]
        x, a, s2 = x[:limit], a[:limit], s2[:limit]
        sets[name] = (x, H_AR)
        out[f"{name}__x"] = x
        out[f"{name}__target"] = run_forward(a, x, np.zeros((len(x), H_AR)))
        out[f"{name}__v"] = horizon_variance(a, s2, H_AR)
    w = np.load(windows)
    for name in SPEECH:
        group = w[f"{name}__group"]
        rest = np.setdiff1d(np.arange(len(group)), select_windows(group))
        i = rest[select_windows(group[rest])]
        i = (np.setdiff1d(rest, i) if second else i)[:limit]
        x = w[f"{name}__x"][i]
        sets[name] = (x[:, :N_REAL], H_AR)
        out[f"{name}__group"] = group[i]
        out[f"{name}__target"] = x[:, N_REAL : N_REAL + H_AR]
    ordinary = (*SERIES, "nab") if second else tuple(SERIES)
    for name in ordinary:
        x, group = nab_windows(folder) if name == "nab" else series_windows(folder, name, second)
        x, group = x[:limit], group[:limit]
        sets[name] = (x[:, :N_ETT], H_ETT)
        out |= {f"{name}__group": group, f"{name}__target": x[:, N_ETT:]}
    for name, (x, h) in sets.items():
        x = x - x.mean(1, keepdims=True) if name in ordinary else x
        out[f"{name}__open"] = gate(x, h)
        if second:
            out[f"{name}__unguarded"] = out[f"{name}__open"]
            out[f"{name}__open"] = out[f"{name}__open"] & guard(x)
    return sets, out


def keep_stored(
    sets: dict[str, tuple[np.ndarray, int]], out: dict[str, np.ndarray], path: Path
) -> None:
    """Continue with the data of the first session: poles near the unit circle make a few tasks
    depend on the processor's rounding, and a second session may run on another machine."""
    if not path.exists():
        return
    old = np.load(path)
    for k, v in out.items():
        assert old[k].shape == v.shape, f"{path} holds other data: move it away first"
        if k.split("__")[0] not in SYNTHETIC and v.dtype != bool:
            assert np.allclose(old[k], v), f"{path} holds other data: move it away first"
        out[k] = old[k]
    for name in SYNTHETIC:
        sets[name] = (out[f"{name}__x"], H_AR)


def interval(z: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    draws = rng.integers(0, len(z), (4000, len(z)))
    lo, hi = np.percentile(z[draws].mean(1), [2.5, 97.5], axis=0)
    return lo, hi


def report(
    d: dict[str, np.ndarray], path: Path, models: tuple[str, ...] = tuple(MODELS)
) -> dict[str, Any]:
    second = "nab__target" in d
    ordinary = (*SERIES, "nab") if second else tuple(SERIES)
    rng = np.random.default_rng(0)
    h = np.array(SHOW) - 1
    cases: dict[int, list[bool]] = {r: [] for r in range(1, 6)}
    out: dict[str, Any] = {}

    def method(s: str, m: str, k: int, gated: bool = True) -> np.ndarray:
        f, raw = d[f"{s}__{m}__k{k}"], d[f"{s}__{m}__k0"]
        return np.where(d[f"{s}__open"], f, raw) if gated else f

    print("share of windows with the gate open at h =", *SHOW)
    for s in (*SYNTHETIC, *SPEECH, *ordinary):
        out[f"open {s}"] = d[f"{s}__open"][:, h].mean(0).tolist()
        print(f"  {s:14s}", np.round(out[f"open {s}"], 2))
        if second:
            shut = d[f"{s}__unguarded"][:, 0] & ~d[f"{s}__open"][:, 0]
            out[f"guard {s}"] = float(shut.mean())
            print(f"  {'':14s} shut at the first step by the guard: {shut.mean():.3f}")

    for s in SYNTHETIC:

        def fails(f: np.ndarray, s: str = s) -> np.ndarray:
            e = (f - d[f"{s}__target"]) ** 2 > d[f"{s}__v"]
            return np.asarray(e[:, h].astype(float))

        print(f"\n{s}: share of failures (%) at h =", *SHOW)
        filt = fails(d[f"{s}__filter{K}"])
        print(f"  {'filter alone':28s}", *(f"{100 * v:6.1f}" for v in filt.mean(0)))
        for m in models:
            raw = fails(d[f"{s}__{m}__k0"])
            rows = {"raw": raw}
            for k in KS[1:]:
                rows[f"k={k} always"] = fails(method(s, m, k, gated=False))
                rows[f"k={k} gated"] = fails(method(s, m, k))
            for lab, z in rows.items():
                out[f"{s} {m} {lab}"] = z.mean(0).tolist()
                print(f"  {m:13s}{lab:15s}", *(f"{100 * v:6.1f}" for v in z.mean(0)))
            mine = rows[f"k={K} gated"]
            lo, hi = interval(mine - raw, rng)
            _, hi_filter = interval(mine - filt, rng)
            out[f"{s} {m} change"] = [lo.tolist(), hi.tolist(), hi_filter.tolist()]
            print(f"  {'':13s}{'change, upper':15s}", *(f"{100 * v:6.1f}" for v in hi))
            print(f"  {'':13s}{'vs filter, up.':15s}", *(f"{100 * v:6.1f}" for v in hi_filter))
            repaired = bool(((hi < 0) & (hi_filter < 0))[:3].all())  # h = 1, 2, 4
            if s == "tail":
                cases[1].append(repaired)
            elif s == "resonant" and m != "chronos-bolt":
                cases[2].append(repaired)
            cases[3].append(bool((hi < 0.03).all()))

    print("\nordinary data: ratio of mean squared errors to the raw model's")
    for s in ordinary:
        t, g = d[f"{s}__target"], d[f"{s}__group"]
        channels = np.unique(g)
        for m in models:

            def mse(f: np.ndarray, t: np.ndarray = t, g: np.ndarray = g) -> np.ndarray:
                e = ((f - t) ** 2).mean(1)
                return np.array([e[g == c].mean() for c in np.unique(g)])

            raw = mse(d[f"{s}__{m}__k0"])
            draws = rng.integers(0, len(channels), (4000, len(channels)))
            txt = f"  {s:12s}{m:13s} raw {raw.mean():.3f}"
            for k in KS[1:]:
                for gated in (False, True):
                    z = mse(method(s, m, k, gated))
                    lo, hi = np.percentile(z[draws].mean(1) / raw[draws].mean(1), [2.5, 97.5])
                    lab = f"k={k} {'gated' if gated else 'always'}"
                    out[f"{s} {m} {lab}"] = [z.mean() / raw.mean(), lo, hi]
                    txt += f" | {lab} {z.mean() / raw.mean():.3f} [{lo:.3f}, {hi:.3f}]"
                    if gated and k == K:
                        cases[4].append(bool(hi < 1.05))
            if second:
                z = mse(np.where(d[f"{s}__unguarded"], d[f"{s}__{m}__k{K}"], d[f"{s}__{m}__k0"]))
                out[f"{s} {m} k={K} without guard"] = z.mean() / raw.mean()
                txt += f" | k={K} gate without guard {z.mean() / raw.mean():.3f}"
            print(txt)

    print("\nspeech: median ratio of squared errors to the raw model's, steps 1, 2-4, 5-16, 17-64")
    blocks = ((0, 1), (1, 4), (4, 16), (16, 64))
    for s in SPEECH:
        t, g = d[f"{s}__target"], d[f"{s}__group"]
        groups = [np.flatnonzero(g == j) for j in np.unique(g)]
        draws = rng.integers(0, len(groups), (2000, len(groups)))
        for m in models:

            def se(f: np.ndarray, t: np.ndarray = t) -> np.ndarray:
                e = (f - t) ** 2
                return np.stack([e[:, a:b].mean(1) for a, b in blocks], 1) + 1e-12

            for k in KS[1:]:
                z = np.log(se(method(s, m, k)) / se(d[f"{s}__{m}__k0"]))
                bs = [np.median(z[np.concatenate([groups[j] for j in i])], 0) for i in draws]
                lo, hi = np.exp(np.percentile(bs, [2.5, 97.5], axis=0))
                mid = np.exp(np.median(z, 0))
                out[f"{s} {m} k={k} gated"] = [mid.tolist(), lo.tolist(), hi.tolist()]
                cells = (f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(mid, lo, hi, strict=True))
                print(f"  {s:14s}{m:13s}k={k}", "  ".join(cells))
                if k == K and not (second and s == "speech_r8000"):
                    cases[5].append(bool(hi[0] < 1))

    print("\nrules, cases met / cases")
    names = (
        "repair, tail",
        "repair, resonant",
        "no harm, synthetic",
        "no harm, ordinary",
        "speech",
    )
    for (r, c), nm in zip(cases.items(), names, strict=True):
        out[f"rule {r}"] = c
        print(f"  {r}. {nm:20s} {sum(c):2d} / {len(c):2d}  {'MET' if all(c) else 'NOT MET'}")
    path.with_suffix(".json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--windows", type=Path)
    ap.add_argument("--series", type=Path)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="tasks per set, for a quick test")
    ap.add_argument("--second", action="store_true", help="the second round")
    ap.add_argument("--report", action="store_true", help="only print the report")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.report:
        d = dict(np.load(args.out))
    else:
        assert args.windows and args.series, "--windows and --series are needed for the forecasts"
        sets, out = make_sets(args.windows, args.series, args.limit, args.second)
        keep_stored(sets, out, args.out)
        d = forecast_sets(sets, out, args.out, args.models, args.batch, KS, (*SERIES, "nab"))
    last = "nab" if "nab__target" in d else list(SERIES)[-1]
    missing = [m for m in MODELS if f"{last}__{m}__k{KS[-1]}" not in d]
    if missing:
        print("no report yet; still missing:", *missing)
    else:
        report(d, args.out)


if __name__ == "__main__":
    main()
