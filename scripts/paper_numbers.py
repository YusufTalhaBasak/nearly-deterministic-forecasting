"""Every number of the paper that is not already in a report file, and the data behind its figures.

Reads the forecasts of the two confirmation rounds and of the three models added after them
(``foundation_more.py``; synthetic tasks of both rounds, other data of the second), the
predictions of our own networks on the same tasks (``own_on_confirm.py``) and the classical
forecasts (``burg_on_confirm.py``); writes ``results/paper_numbers.json``.

    PYTHONPATH=src python scripts/paper_numbers.py --windows real_windows.npz
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from foundation_horizon import MODELS, N_REAL, SHOW, whiten_context
from nearly_deterministic.testsets import load_tasks
from nearly_deterministic.training import RunConfig
from speech_context_only import replace_speech

ROUNDS = {1: "confirm", 2: "confirm2"}
ORDINARY = ("exchange", "electricity", "traffic", "solar", "nab")
COST_STEPS = (1, 2, 4, 8, 16)
SEEDS = tuple(f"main_s{i}" for i in range(3))
CONTROLS = ("main", "linear", "lstm")
NEW = ("tirex", "toto-2", "moirai-2")  # added after the second round
PUBLIC = (*MODELS, *NEW)
FORECASTS = Path("experiments/foundation_more/forecasts.npz")  # of the new models
H = np.array(SHOW) - 1
LIMITS = (1, 2, 10)  # avoidable error over noise variance


def load() -> tuple[dict[int, dict[str, np.ndarray]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    rounds = {r: dict(np.load(f"experiments/foundation/{f}.npz")) for r, f in ROUNDS.items()}
    for key, f in np.load(FORECASTS).items():
        rounds[int(key[0])][key[2:]] = f
    own = dict(np.load("results/own_on_confirm.npz"))
    replace_speech(rounds)
    return rounds, own, dict(np.load("results/burg_mdl_confirm.npz"))


def one_step(
    rounds: dict[int, dict[str, np.ndarray]], own: dict[str, np.ndarray], sets: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """One-step quantities on the synthetic tasks of both rounds, one entry per task.

    ``s2``: noise variance; ``power{k}``: mean square of what the model sees (k = 0: the context,
    else the residual of an order-k filter before rescaling); ``{model}__{k}``: squared avoidable
    error; ``{model}__gated``: the same for the method with its gate.
    """
    out: dict[str, list[np.ndarray]] = {}

    def add(key: str, v: np.ndarray) -> None:
        out.setdefault(key, []).append(np.asarray(v, dtype=np.float64))

    for r, d in rounds.items():
        for s in sets:
            x, t, v = d[f"{s}__x"], d[f"{s}__target"][:, 0], d[f"{s}__v"][:, 0]
            is_open = d[f"{s}__open"][:, 0]
            add("s2", v)
            add("hard", np.full(len(x), s == "tail"))
            add("power0", (x**2).mean(1))
            for k in (2, 3):
                add(f"power{k}", whiten_context(x, k)[2] ** 2)
                add(f"filter{k}", (d[f"{s}__filter{k}"][:, 0] - t) ** 2)
            add("burg", (own[f"{s}{r}__burg_mdl"] - t) ** 2)
            for m in PUBLIC:
                e = {k: (d[f"{s}__{m}__k{k}"][:, 0] - t) ** 2 for k in (0, 2, 3)}
                for k in e:
                    add(f"{m}__{k}", e[k])
                add(f"{m}__gated", np.where(is_open, e[3], e[0]))
            for m in SEEDS:
                e = {k: (own[f"{s}{r}__{m}__k{k}"] - t) ** 2 for k in (0, 2)}
                add(f"{m}__0", e[0])
                add(f"{m}__2", e[2])
                add(f"{m}__gated", np.where(is_open, e[2], e[0]))
    return {k: np.concatenate(v) for k, v in out.items()}


def binned(
    x: np.ndarray, y: np.ndarray, edges: np.ndarray, least: int = 25
) -> tuple[list[float], list[list[float]]]:
    """Bin centres and the quartiles of y in each bin with at least ``least`` tasks."""
    centre, q = [], []
    for lo, hi in itertools.pairwise(edges):
        i = (x >= lo) & (x < hi)
        if i.sum() >= least:
            centre.append(float(np.sqrt(lo * hi)))
            q.append(np.percentile(y[i], [25, 50, 75]).tolist())
    return centre, q


def resolution(share: np.ndarray, error: np.ndarray) -> float:
    """Noise share at which the median relative error equals the noise share (log interpolation)."""
    edges = 10.0 ** np.arange(-7, 0.26, 0.25)
    c, q = binned(share, error, edges)
    gap = np.log([m[1] for m in q]) - np.log(c)  # above 0: the typical task fails
    above = np.flatnonzero(gap > 0)
    if not len(above):  # the median forecast never fails
        return 0.0
    i = int(above[-1])
    if i + 1 == len(gap):
        return float(c[i])
    w = gap[i] / (gap[i] - gap[i + 1])
    return float(np.exp(np.log(c[i]) + w * (np.log(c[i + 1]) - np.log(c[i]))))


def speech(rounds: dict[int, dict[str, np.ndarray]]) -> dict[str, Any]:
    """First step on the speech windows of both rounds with the final method, guard included.

    Medians of per-window ratios of squared errors, and ratios of mean squared errors, with 95 %
    bootstrap intervals over the 40 speakers.  The new models have the windows of the second round.
    """
    rng = np.random.default_rng(0)
    out: dict[str, Any] = {}
    for s in ("speech_r8000", "speech_r16000"):
        group = np.concatenate([d[f"{s}__group"] for d in rounds.values()])
        t = np.concatenate([d[f"{s}__target"][:, 0] for d in rounds.values()])
        classical = np.concatenate([d[f"{s}__burg"][:, 0] for d in rounds.values()])
        is_open = np.concatenate([d[f"{s}__open"][:, 0] for d in rounds.values()])
        of_round = np.concatenate([np.full(len(d[f"{s}__group"]), r) for r, d in rounds.items()])
        names = np.unique(group)
        draws = rng.integers(0, len(names), (4000, len(names)))
        out[f"{s} windows"], out[f"{s} open"] = len(t), float(is_open.mean())
        for m in PUBLIC:
            have = [r for r, d in rounds.items() if f"{s}__{m}__k0" in d]
            i_m = np.isin(of_round, have)
            speakers = [np.flatnonzero(group[i_m] == j) for j in names]
            f = {
                k: np.concatenate([rounds[r][f"{s}__{m}__k{k}"][:, 0] for r in have])
                for k in (0, 3)
            }
            y, burg_m = t[i_m], classical[i_m]
            out[f"{s} {m} windows"] = len(y)
            e = (np.where(is_open[i_m], f[3], f[0]) - y) ** 2
            for name, ref in (("unfiltered", f[0]), ("Burg", burg_m)):
                e0 = (ref - y) ** 2
                z = np.log(e + 1e-12) - np.log(e0 + 1e-12)
                med, mean = [], []
                for i in draws:
                    j = np.concatenate([speakers[q] for q in i])
                    med.append(np.median(z[j]))
                    mean.append(e[j].mean() / e0[j].mean())
                out[f"{s} {m} vs {name}"] = {
                    "median": np.exp([np.median(z), *np.percentile(med, [2.5, 97.5])]).tolist(),
                    "mean": [e.mean() / e0.mean(), *np.percentile(mean, [2.5, 97.5])],
                }
            e0, e1 = (f[0] - y) ** 2, (burg_m - y) ** 2
            out[f"{s} {m} raw vs Burg"] = float(
                np.exp(np.median(np.log((e0 + 1e-12) / (e1 + 1e-12))))
            )
    return out


def first_steps(rounds: dict[int, dict[str, np.ndarray]], steps: int = 4) -> dict[str, Any]:
    """Ordinary data: mean squared error of the method over the first steps relative to the
    unfiltered model, with 95 % intervals over channels, and the share of steps with an open gate.
    Computed after both rounds; the rules are about all 96 steps."""
    out: dict[str, Any] = {}
    for r, d in rounds.items():
        for s in ORDINARY:
            if f"{s}__target" not in d:
                continue
            t, g, is_open = d[f"{s}__target"], d[f"{s}__group"], d[f"{s}__open"]
            out[f"open {s} {r}"] = float(is_open.mean())
            ch = np.unique(g)
            draws = np.random.default_rng(0).integers(0, len(ch), (4000, len(ch)))
            for m in PUBLIC:
                if f"{s}__{m}__k0" not in d:
                    continue
                raw = d[f"{s}__{m}__k0"]
                method = np.where(is_open, d[f"{s}__{m}__k3"], raw)
                e1, e0 = (
                    np.array([((f - t) ** 2)[g == c, :steps].mean() for c in ch])
                    for f in (method, raw)
                )
                ratio = e1[draws].mean(1) / e0[draws].mean(1)
                out[f"{s} {r} {m}"] = [
                    float(e1.mean() / e0.mean()),
                    *np.percentile(ratio, [2.5, 97.5]).tolist(),
                ]
    return out


def cost(
    rounds: dict[int, dict[str, np.ndarray]], own: dict[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    """What the failures cost on hard tasks: expected squared error, noise included, over that of
    the best possible forecast, V_h + (f - mu)^2 over V_h, and the avoidable part over the power of
    the context.  Median over tasks at the horizons ``COST_STEPS``."""
    target = np.concatenate([d["tail__target"] for d in rounds.values()])
    v = np.concatenate([d["tail__v"] for d in rounds.values()])
    power = np.concatenate([(d["tail__x"] ** 2).mean(1) for d in rounds.values()])
    h = np.array(COST_STEPS) - 1

    def row(f: np.ndarray, at: np.ndarray) -> dict[str, Any]:
        e = (f - target[:, : f.shape[1]]) ** 2
        ratio = 1 + e[:, at] / v[:, at]
        return {
            "total over best": np.median(ratio, 0).tolist(),
            "quartiles": np.percentile(ratio, [25, 75], axis=0).tolist(),
            "avoidable over power": np.median(e[:, at] / power[:, None], 0).tolist(),
        }

    out: dict[str, dict[str, Any]] = {}
    for m in PUBLIC:
        raw = np.concatenate([d[f"tail__{m}__k0"] for d in rounds.values()])
        method = np.concatenate(
            [
                np.where(d["tail__open"], d[f"tail__{m}__k3"], d[f"tail__{m}__k0"])
                for d in rounds.values()
            ]
        )
        out[m] = {"unfiltered": row(raw, h), "method": row(method, h)}
    first = np.array([0])
    for k, name in (("0", "unfiltered"), ("2", "method")):
        rows = [
            row(np.concatenate([own[f"tail{r}__{q}__k{k}"] for r in rounds])[:, None], first)
            for q in SEEDS
        ]
        out.setdefault("ours", {})[name] = {
            "total over best": [q["total over best"][0] for q in rows],
            "avoidable over power": [q["avoidable over power"][0] for q in rows],
        }
    return out


def change_in_failures(
    rounds: dict[int, dict[str, np.ndarray]], own: dict[str, np.ndarray]
) -> dict[str, list[float]]:
    """Failures on hard tasks after a change to training minus those of the main model, in points,
    with 95 % intervals over tasks and seeds."""

    def failed(run: str) -> np.ndarray:
        e = [
            (own[f"tail{r}__{run}__k0"] - d["tail__target"][:, 0]) ** 2 > d["tail__v"][:, 0]
            for r, d in rounds.items()
        ]
        return 100 * np.concatenate(e).astype(np.float64)

    main_model = np.array([failed(m) for m in SEEDS])
    out = {}
    for lab in ("tail15", "tail15log", "linear", "lstm"):
        new = np.array([failed(f"{lab}_s{i}") for i in range(3)])
        rng = np.random.default_rng(0)
        d = []
        for _ in range(10000):
            t = rng.integers(0, new.shape[1], new.shape[1])
            i, j = rng.integers(0, 3, (2, 3))
            d.append(new[i][:, t].mean() - main_model[j][:, t].mean())
        out[lab] = [float(new.mean() - main_model.mean()), *np.percentile(d, [2.5, 97.5]).tolist()]
    return out


def controls(
    rounds: dict[int, dict[str, np.ndarray]], own: dict[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    """The main model and the two controls (attention without softmax, LSTM), one step ahead: per
    seed the failures on hard tasks and on the prior, the total error over the best possible one
    and the resolution; over the three seeds the curve of the relative error."""

    def cat(s: str, key: str) -> np.ndarray:
        return np.concatenate([d[f"{s}__{key}"] for d in rounds.values()]).astype(np.float64)

    sets = ("tail", "prior")
    mu = {s: cat(s, "target")[:, 0] for s in sets}
    v = {s: cat(s, "v")[:, 0] for s in sets}
    power = {s: (cat(s, "x") ** 2).mean(1) for s in sets}
    share = np.concatenate([v[s] / power[s] for s in sets])
    out: dict[str, dict[str, Any]] = {}
    failed: dict[str, list[np.ndarray]] = {}
    for lab in CONTROLS:
        row: dict[str, Any] = {}
        relative = []
        for i in range(3):
            e = {
                (s, k): (np.concatenate([own[f"{s}{r}__{lab}_s{i}__k{k}"] for r in rounds]) - mu[s])
                ** 2
                for s in sets
                for k in (0, 2)
            }
            failed.setdefault(lab, []).append(e["tail", 0] > v["tail"])
            for (s, k), a in e.items():
                row.setdefault(f"failures {s} k={k}", []).append(float(100 * (a > v[s]).mean()))
                if s == "tail":
                    cost_ = float(np.median(1 + a / v[s]))
                    row.setdefault(f"total over best k={k}", []).append(cost_)
            relative.append(np.concatenate([e[s, 0] / power[s] for s in sets]))
            row.setdefault("resolution per seed", []).append(resolution(share, relative[-1]))
        x, y = np.tile(share, 3), np.concatenate(relative)
        row["resolution"] = resolution(x, y)
        j = (x > 1e-6) & (x < 1)
        row["slope"] = float(np.polyfit(np.log(x[j]), np.log(y[j] + 1e-14), 1)[0])
        centre, quartiles = binned(x, y, 10.0 ** np.arange(-7, 0.51, 0.5))
        row["curve"] = {"share": centre, "quartiles": quartiles}
        row["correlation of failures with main"] = float(
            np.mean(
                [
                    np.corrcoef(failed[lab][i], failed["main"][j])[0, 1]
                    for i in range(3)
                    for j in range(3)
                    if lab != "main" or i < j
                ]
            )
        )
        out[lab] = row
    return out


def ratio_to_bayes() -> dict[str, list[float]]:
    """Median avoidable error on the 3000 test tasks over that of the Bayes predictor at n = 16,
    64, 256, mean over seeds, for the main model, the networks trained on more hard tasks and the
    controls without softmax and without attention
    (``pertask_pred.py`` wrote the predictions; ``bayes_report.py`` has the other models)."""
    d = load_tasks(RunConfig.from_json(Path("configs/gpt_eta_L6_long.json")).data, "test", 3000)
    bayes = np.load("results/bayes_pertask.npz")
    old, new = np.load("results/preds_test.npz"), np.load("results/preds_test_tail15.npz")
    linear, lstm = (np.load(f"results/preds_test_{m}.npz") for m in ("linear", "lstm"))
    out = {}
    for lab, src, name in (
        ("main", old, "L6d512"), ("tail15", new, "tail15"), ("tail15log", new, "tail15log"),
        ("linear", linear, "L6d512linear"), ("lstm", lstm, "L6d512lstm"),
    ):  # fmt: skip
        out[lab] = []
        for n in (16, 64, 256):
            t = d["x"][:, n] - d["v"][:, n]
            best = np.median((bayes[f"pred_eta_n{n}"] - t) ** 2 / d["s2"])
            e = [np.median((src[f"pred_{name}_s{i}_n{n}"] - t) ** 2 / d["s2"]) for i in range(3)]
            out[lab].append(float(np.mean(e) / best))
    return out


def width_1024() -> dict[str, list[float]]:
    """Failures (%) on the hard tasks among the 3000 test tasks at n = 256: twice the width against
    the main width after the same 120 000 steps (the wide networks were not run on the others)."""
    d = load_tasks(RunConfig.from_json(Path("configs/gpt_eta_L6_long.json")).data, "test", 3000)
    z = np.load("results/preds_test.npz")
    hard = d["s2"] < 1e-3
    out = {"hard tasks": [int(hard.sum())]}
    for lab, runs in (
        ("width 512", ("L6d512x120k_s0",)),
        ("width 1024", ("L6d1024lr15x120k_s0", "L6d1024lr15x120k_s1")),
    ):
        e = [(z[f"pred_{q}_n256"] - (d["x"][:, 256] - d["v"][:, 256])) ** 2 for q in runs]
        out[lab] = [float(100 * (a > d["s2"])[hard].mean()) for a in e]
    return out


def recorded_noise_share(windows: Path) -> dict[str, float]:
    """Median noise share of the recorded windows by Burg's method (order up to 24 by MDL)."""
    w = np.load(windows)
    out = {}
    for s in ("speech_r16000", "speech_r8000", "eeg_eyes_open", "eeg_eyes_closed"):
        n = N_REAL if s.startswith("speech") else 256
        shares = []
        for x in w[f"{s}__x"][:, :n].astype(float):
            x = x - x.mean()
            f, b = x, x
            ratio = [1.0]  # residual power of the order-k fit over the power of the context
            for _ in range(24):
                f, b = f[1:], b[:-1]
                g = -2 * (f @ b) / (f @ f + b @ b)
                f, b = f + g * b, b + g * f
                ratio.append(ratio[-1] * (1 - g * g))
            mdl = n * np.log(ratio) + np.arange(25) * np.log(n)
            shares.append(ratio[int(np.argmin(mdl))])
        out[s] = float(np.median(shares))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--windows", type=Path, required=True)
    args = ap.parse_args()
    rounds, own, burg = load()
    z = one_step(rounds, own, ("tail", "prior"))
    hard = z["hard"] > 0
    out: dict[str, Any] = {"tasks": {"hard": int(hard.sum()), "prior": int((~hard).sum())}}

    # failures at one step on the 2000 hard tasks of both rounds
    def fail(key: str, where: np.ndarray) -> float:
        return float(100 * (z[key][where] > z["s2"][where]).mean())

    for m in (*PUBLIC, *SEEDS):
        ks = (0, 2, 3, "gated") if m in PUBLIC else (0, 2, "gated")
        out[f"fail {m}"] = {f"{k}": fail(f"{m}__{k}", hard) for k in ks}
    out["fail burg"] = fail("burg", hard)
    # the definition of a failure puts the limit at once the noise variance
    out["other limits"] = {
        f"{m} {k}": [
            float(np.mean([100 * (z[f"{q}__{k}"] > c * z["s2"])[hard].mean() for q in keys]))
            for c in LIMITS
        ]
        for m, keys in ({m: (m,) for m in PUBLIC} | {"ours": SEEDS}).items()
        for k in ("0", "gated")
    }
    out["fail filter alone"] = {k: fail(f"filter{k}", hard) for k in (2, 3)}
    for lab in ("tail15", "tail15log", "long", "log32", "w128", "w256"):
        runs = sorted({k.split("__")[1] for k in own if k.split("__")[1].startswith(lab + "_s")})
        for k in ("0", "2"):
            vals = []
            for run in runs:
                if any(f"tail{r}__{run}__k{k}" not in own for r in ROUNDS):
                    continue
                e = [
                    (own[f"tail{r}__{run}__k{k}"] - d["tail__target"][:, 0]) ** 2
                    > d["tail__v"][:, 0]
                    for r, d in rounds.items()
                ]
                vals.append(float(100 * np.concatenate(e).mean()))
            out[f"fail {lab} k={k}"] = vals
    out["fail main differenced"] = [
        float(
            100
            * np.concatenate(
                [
                    (own[f"tail{r}__{m}__kdiff"] - d["tail__target"][:, 0]) ** 2
                    > d["tail__v"][:, 0]
                    for r, d in rounds.items()
                ]
            ).mean()
        )
        for m in SEEDS
        if all(f"tail{r}__{m}__kdiff" in own for r in ROUNDS)
    ]

    out["noise share of hard tasks"] = {
        f"k={k}": np.percentile((z["s2"] / z[f"power{k}"])[hard], [25, 50, 75]).tolist()
        for k in (0, 2, 3)
    }
    out["median error of hard tasks"] = {
        m: {
            k: float(np.median(z[f"{m}__{k}"][hard]))
            for k in ((0, 2, 3) if m in PUBLIC else (0, 2))
        }
        for m in (*PUBLIC, *SEEDS)
    }
    out["median power of hard tasks"] = {
        f"k={k}": float(np.median(z[f"power{k}"][hard])) for k in (0, 2, 3)
    }

    # relative error against noise share, before and after filtering
    edges = 10.0 ** np.arange(-7, 0.51, 0.5)
    curves: dict[str, Any] = {}
    for m in (*PUBLIC, "ours", "burg"):
        keys = SEEDS if m == "ours" else (m,)
        ks = (0,) if m == "burg" else (0, 2) if m == "ours" else (0, 2, 3)
        for k in ks:
            name = "burg" if m == "burg" else f"__{k}"
            share = np.concatenate([z["s2"] / z[f"power{k}"] for _ in keys])
            err = np.concatenate(
                [z["burg" if m == "burg" else f"{q}{name}"] / z[f"power{k}"] for q in keys]
            )
            c, q3 = binned(share, err, edges)
            curves[f"{m} {k}"] = {"share": c, "quartiles": q3}
            if k == 0:
                if m != "burg":
                    curves[f"{m} resolution"] = resolution(share, err)
                i = (share > 1e-6) & (share < 1)
                slope = np.polyfit(np.log(share[i]), np.log(err[i] + 1e-14), 1)[0]
                curves[f"{m} slope"] = float(slope)
    out["curves"] = curves
    same: dict[str, list[float]] = {}  # median error on filtered over unfiltered inputs, same bin
    for m in (*PUBLIC, "ours"):
        raw_curve = curves[f"{m} 0"]
        at = {c: q[1] for c, q in zip(raw_curve["share"], raw_curve["quartiles"], strict=True)}
        fil_curve = curves[f"{m} {2 if m == 'ours' else 3}"]
        same[m] = [
            q[1] / at[c]
            for c, q in zip(fil_curve["share"], fil_curve["quartiles"], strict=True)
            if c in at
        ]
    out["filtered over unfiltered at the same share"] = same

    # share of failures by noise variance
    dec = 10.0 ** np.arange(-6, 0.1, 1)
    by_noise: dict[str, Any] = {"edges": dec.tolist(), "tasks": []}
    for lo, hi in itertools.pairwise(dec):
        i = (z["s2"] >= lo) & (z["s2"] < hi)
        by_noise["tasks"].append(int(i.sum()))
        for m in (*PUBLIC, "ours", "burg"):
            for k in ("0", "gated"):
                if m == "burg" and k == "gated":
                    continue
                keys = [f"{q}__{k}" for q in SEEDS] if m == "ours" else [f"{m}__{k}"]
                keys = ["burg"] if m == "burg" else keys
                by_noise.setdefault(f"{m} {k}", []).append(
                    float(np.mean([fail(q, i) for q in keys]))
                )
    out["by noise"] = by_noise

    # many steps ahead: classical alternative wherever the gate is open
    alt: dict[str, Any] = {}
    for r, d in rounds.items():
        for s in ("tail", "resonant", "prior"):
            e = (burg[f"{s}{r}"] - d[f"{s}__target"]) ** 2 > d[f"{s}__v"]
            alt[f"{s} {r} Burg failures"] = (100 * e[:, H].mean(0)).tolist()
        for s in ORDINARY:
            if f"{s}__target" not in d:
                continue
            t, g = d[f"{s}__target"], d[f"{s}__group"]
            ch = np.unique(g)

            def mse(f: np.ndarray, t: np.ndarray = t, g: np.ndarray = g) -> float:
                e = ((f - t) ** 2).mean(1)
                return float(np.mean([e[g == c].mean() for c in np.unique(g)]))

            for m in PUBLIC:
                if f"{s}__{m}__k0" not in d:
                    continue
                raw = d[f"{s}__{m}__k0"]
                gated = np.where(d[f"{s}__open"], burg[f"{s}{r}"], raw)
                alt[f"{s} {r} {m}"] = {
                    "raw": mse(raw),
                    "channels": len(ch),
                    "Burg where open": mse(gated) / mse(raw),
                    "Burg everywhere": mse(burg[f"{s}{r}"]) / mse(raw),
                }
    out["alternative"] = alt
    out["cost"] = cost(rounds, own)
    out["change in failures"] = change_in_failures(rounds, own)
    out["controls"] = controls(rounds, own)
    out["ratio to Bayes"] = ratio_to_bayes()
    out["twice the width"] = width_1024()
    out["first steps"] = first_steps(rounds)
    out["speech"] = speech(rounds)
    out["noise share of recordings"] = recorded_noise_share(args.windows)
    Path("results/paper_numbers.json").write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                k: v
                for k, v in out.items()
                if k not in ("curves", "alternative", "speech", "controls")
            },
            indent=1,
        )
    )
    print({k: v for k, v in curves.items() if k.endswith(("resolution", "slope"))})


if __name__ == "__main__":
    main()
