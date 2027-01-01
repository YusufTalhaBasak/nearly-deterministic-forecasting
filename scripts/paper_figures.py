"""The figures of the paper (``paper/figs``), all from result files.

Needs the outputs of ``foundation_confirm.py`` (both rounds), ``foundation_more.py``,
``paper_numbers.py``,
``spectral_gain.py``, ``foundation_report.py`` and ``foundation_error_parts.py``.

    PYTHONPATH=src python scripts/paper_figures.py [name ...]
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from foundation_error_parts import PARTS

OUT = Path("paper/figs")
GREY = "#6B6B6B"
FAIL = "#F6E3DC"
FULL, COLUMN = 6.5, 3.15
PUBLIC = {  # label, colour, marker; from the least to the most precise
    "chronos-bolt": ("Chronos-Bolt", "#0072B2", "o"),
    "chronos-2": ("Chronos-2", "#009E73", "s"),
    "moirai-2": ("Moirai 2.0", "#3E9BD0", "X"),
    "tirex": ("TiRex", "#B0246B", "P"),
    "timesfm-2.5": ("TimesFM 2.5", "#A87400", "D"),
    "chronos-3": ("Chronos-3", "#CC5F00", "^"),
    "toto-2": ("Toto 2.0", "#5B4BB5", "p"),
}
FIRST = ("chronos-bolt", "chronos-2", "timesfm-2.5", "chronos-3")  # used in every experiment
MODELS = {m: PUBLIC[m] for m in FIRST}
OURS = ("Our transformers", "#000000", "v")
LSTM = ("Our LSTMs", "#9B1C31", "<")
LINEAR = ("Ours, no softmax", "#8C8C8C", ">")
STEPS = (1, 2, 4, 8, 16, 32, 64)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.titlelocation": "left",
            "axes.titlepad": 5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
        }
    )


def letter(ax: Axes, text: str, dx: float, dy: float = 1.04) -> None:
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def save(fig: Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def load(name: str) -> Any:
    return json.loads(Path(f"results/{name}.json").read_text())


def second_round() -> Any:
    return load("confirm2") | load("foundation_more")["second round"]


def example() -> dict[str, np.ndarray]:
    """A typical smooth hard series for Chronos-2, chosen by rule.

    Among the hard series of the second round whose strongest period is at least 12 samples and
    whose gate is open for 8 steps, the one whose errors before and after filtering are closest to
    the medians of that group.
    """
    d = np.load("experiments/foundation/confirm2.npz")
    x, t, v = d["tail__x"], d["tail__target"][:, :8], d["tail__v"][:, :8]
    raw, fil = d["tail__chronos-2__k0"][:, :8], d["tail__chronos-2__k3"][:, :8]
    power = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
    period = x.shape[1] / (power[:, 1:].argmax(1) + 1)
    group = (period >= 12) & d["tail__open"][:, :8].all(1)
    e0, e1 = ((raw - t) ** 2 / v).mean(1), ((fil - t) ** 2 / v).mean(1)
    far = np.abs(np.log(e0 / np.median(e0[group]))) + np.abs(np.log(e1 / np.median(e1[group])))
    i = int(np.argmin(np.where(group, far, np.inf)))
    return {"x": x[i], "t": t[i], "raw": raw[i], "fil": fil[i], "v": v[i], "i": np.array(i)}


def intro() -> None:
    n = load("paper_numbers")["by noise"]
    fig, axs = plt.subplots(
        1, 3, figsize=(FULL * 0.86, 1.65), gridspec_kw={"wspace": 0.42, "width_ratios": [1.6, 1, 1]}
    )
    a, b, c = axs
    ex = example()
    past = np.arange(-27, 1)
    ahead = np.arange(1, 9)
    col = MODELS["chronos-2"][1]
    a.axvline(0.5, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)))
    a.plot(past, ex["x"][-28:], color="k", lw=1.1)
    a.plot(np.r_[0, ahead], np.r_[ex["x"][-1], ex["t"]], color="k", lw=1.1, ls=":")
    a.plot(ahead, ex["raw"], color=GREY, marker="s", ms=2.8, lw=0.9)
    a.plot(ahead, ex["fil"], color=col, marker="s", ms=2.8, lw=0.9, mfc="w", mew=0.9)
    a.text(9.6, ex["raw"][-1], "Chronos-2", color=GREY, fontsize=7, va="center")
    a.text(9.6, ex["fil"][-1] + 0.05, "with filter", color=col, fontsize=7, va="center")
    a.text(9.6, ex["t"][-1] - 0.05, "optimal", color="k", fontsize=7, va="center")
    a.set_xlim(-28, 28)
    a.set_xticks([-24, -16, -8, 0, 8])
    a.set_xlabel("time step (0: end of context)")
    a.set_ylabel("value")

    edges = np.array(n["edges"])
    mid = np.sqrt(edges[:-1] * edges[1:])
    for ax, key, title in (
        (b, "0", "Unfiltered"),
        (c, "gated", "With filter and gate"),
    ):
        ax.axvspan(1e-3, 1e-7, color="#F1F1F1", lw=0, zorder=0)
        ax.plot(mid, n["burg 0"], color=GREY, ls="--", lw=1)
        for m, (_, colour, mk) in {**PUBLIC, "ours": OURS}.items():
            ax.plot(mid, n[f"{m} {key}"], color=colour, marker=mk, lw=1.1)
        ax.set_xscale("log")
        ax.set_xlim(1.5, 5e-7)
        ax.set_xticks([1, 1e-2, 1e-4, 1e-6])
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
        ax.set_xlabel(r"noise variance $\sigma^2$")
        ax.set_title(title)
    b.set_ylabel("failures (%)")
    handles = [
        plt.Line2D([], [], color=colour, marker=mk, label=lab)
        for lab, colour, mk in (*PUBLIC.values(), OURS)
    ]
    handles.append(plt.Line2D([], [], color=GREY, ls="--", lw=1, label="Burg (classical)"))
    c.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.04, 0.5), labelspacing=0.22,
        borderaxespad=0,
    )  # fmt: skip
    for ax, s, dx in ((a, "a", -0.2), (b, "b", -0.27), (c, "c", -0.17)):
        letter(ax, s, dx)
    save(fig, "intro")
    print("example series", ex["i"], "noise variance", ex["v"][0])


def scaling() -> None:
    n = load("paper_numbers")
    curves = n["curves"]
    fig, axs = plt.subplots(
        1, 3, figsize=(FULL * 0.84, 1.85), sharex=True, sharey=True, gridspec_kw={"wspace": 0.1}
    )
    line = np.array([1e-8, 10.0])
    burg = curves["burg 0"]

    def draw(
        ax: Axes, c: Any, colour: str, mk: str, filtered: bool = False, band: bool = False
    ) -> None:
        q = np.array(c["quartiles"])
        if band:
            ax.fill_between(c["share"], q[:, 0], q[:, 2], color=colour, alpha=0.13, lw=0)
        face = "w" if filtered else colour
        ax.plot(c["share"], q[:, 1], color=colour, marker=mk, ms=3.6, mfc=face, mew=0.8, lw=1)

    for ax in axs:
        ax.fill_between(line, line, 10, color=FAIL, lw=0)
        ax.plot(line, line, color="k", lw=0.6)
        ax.plot(burg["share"], [q[1] for q in burg["quartiles"]], color=GREY, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(8e-8, 6)
        ax.set_ylim(3e-9, 1)
        ax.set_xticks([1e-6, 1e-4, 1e-2, 1])
        ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    for m, (_, colour, mk) in PUBLIC.items():
        draw(axs[0], curves[f"{m} 0"], colour, mk)
        draw(axs[1], curves[f"{m} 3"], colour, mk, filtered=True)
    draw(axs[2], n["controls"]["linear"]["curve"], *LINEAR[1:])
    draw(axs[2], n["controls"]["lstm"]["curve"], *LSTM[1:])
    draw(axs[2], curves["ours 0"], *OURS[1:], band=True)
    draw(axs[2], curves["ours 2"], *OURS[1:], filtered=True)
    axs[1].set_xlabel("noise share of the input, $r$")
    axs[0].set_ylabel("relative error, $D$")
    axs[0].text(2e-7, 0.16, "fails", fontsize=7, color="#A0522D")
    axs[0].text(2.5e-3, 2e-7, "Burg", fontsize=7, color=GREY)
    ours = [(OURS[0], *OURS[1:], None), (LSTM[0], *LSTM[1:], None), (LINEAR[0], *LINEAR[1:], None),
            ("Transformers, filtered", *OURS[1:], "w")]  # fmt: skip
    handles = [
        plt.Line2D([], [], color=c, marker=mk, ms=3.6, lw=1, mfc=face or c, mew=0.8, label=lab)
        for lab, c, mk, face in [*((*v, None) for v in PUBLIC.values()), *ours]
    ]
    axs[2].legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.03, 0.5), labelspacing=0.15,
        borderaxespad=0, handlelength=1.6,
    )  # fmt: skip
    titles = ("Public, unfiltered", "Public, filtered", "Our networks")
    for ax, t, title in zip(axs, "abc", titles, strict=True):
        letter(ax, t, 0, 1.03)
        ax.text(0.09, 1.035, title, transform=ax.transAxes, va="bottom")
    save(fig, "scaling")


def horizon() -> None:
    r = second_round()
    fig, axs = plt.subplots(
        1, 7, figsize=(FULL, 1.12), sharex=True, sharey=True, gridspec_kw={"wspace": 0.12}
    )
    x = np.arange(len(STEPS))
    d = np.load("experiments/foundation/confirm2.npz")
    order = tuple(reversed(PUBLIC))
    e = (d["tail__filter3"] - d["tail__target"]) ** 2 > d["tail__v"]
    alone = 100 * e[:, np.array(STEPS) - 1].mean(0)
    for ax, m in zip(axs, order, strict=True):
        lab, colour, mk = PUBLIC[m]
        ax.plot(x, alone, color=GREY, ls=":", lw=1.1)
        ax.plot(x, 100 * np.array(r[f"tail {m} raw"]), color=GREY, marker=mk, ms=3)
        ax.plot(x, 100 * np.array(r[f"tail {m} k=3 always"]), color=colour, lw=0.9, ls="--")
        ax.plot(
            x, 100 * np.array(r[f"tail {m} k=3 gated"]),
            color=colour, marker=mk, mfc="w", mew=0.8, ms=3.4,
        )  # fmt: skip
        ax.set_ylim(-3, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_xticks(x[::2], [str(v) for v in STEPS[::2]])
        ax.set_title(lab, color=colour)
    axs[0].set_ylabel("failures (%)")
    handles = [
        plt.Line2D([], [], color=GREY, marker="o", label="unfiltered"),
        plt.Line2D([], [], color="k", marker="o", mfc="w", mew=0.9, ms=4, label="filter + gate"),
        plt.Line2D([], [], color="k", ls="--", lw=0.9, label="filter, no gate"),
        plt.Line2D([], [], color=GREY, ls=":", lw=1.1, label="filter alone"),
    ]
    axs[3].set_xlabel("steps ahead")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4)
    save(fig, "horizon")


def ordinary() -> None:
    r = second_round()
    names = {
        "exchange": "Exchange\nrates",
        "electricity": "Electricity",
        "traffic": "Traffic",
        "solar": "Solar\npower",
        "nab": "NAB",
    }
    fig, ax = plt.subplots(figsize=(COLUMN, 1.7))
    x = 0.0
    ticks = []
    ax.axhspan(0.95, 1.05, color="#EFEFEF", lw=0)
    ax.axhline(1, color="k", lw=0.6)
    for s in names:
        ticks.append(x + 3)
        if x:
            ax.axvline(x - 1.25, color="#E4E4E4", lw=0.6)
        for m, (_, colour, mk) in PUBLIC.items():
            for lab, face in (("always", GREY), ("gated", colour)):
                mid, lo, hi = r[f"{s} {m} k=3 {lab}"]
                ax.plot([x, x], [lo, hi], color=face, lw=0.8, zorder=2 if lab == "gated" else 1)
                ax.plot(
                    x, mid, marker=mk, color=face, ms=3,
                    mfc=colour if lab == "gated" else "w", mew=0.7, zorder=3,
                )  # fmt: skip
            x += 1
        x += 1.5
    ax.set_yscale("log")
    ax.set_ylim(0.8, 13)
    ax.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlim(-1.2, x - 1.2)
    ax.set_xticks(ticks, list(names.values()))
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("relative squared error")
    handles = [
        plt.Line2D([], [], color=c, marker=mk, ls="none", ms=3, label=lab)
        for lab, c, mk in PUBLIC.values()
    ]
    handles.append(
        plt.Line2D([], [], color=GREY, marker="o", mfc="w", mew=0.7, ms=3, ls="none",
                   label="no gate")
    )  # fmt: skip
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.88), ncol=4,
        columnspacing=1, handletextpad=0.2, labelspacing=0.3,
    )  # fmt: skip
    save(fig, "ordinary")


def training() -> None:
    n = load("paper_numbers")
    rows: list[tuple[str, list[float], list[float]]] = [
        ("main model", *(
            [n[f"fail main_s{i}"][k] for i in range(3)] for k in ("0", "2"))),
        ("trained twice as long", n["fail long k=0"], n["fail long k=2"]),
        ("scale-free loss, 32 bit", n["fail log32 k=0"], n["fail log32 k=2"]),
        ("15 times more hard series", n["fail tail15 k=0"], n["fail tail15 k=2"]),
        ("the same, scale-free loss", n["fail tail15log k=0"], n["fail tail15log k=2"]),
        ("LSTM instead of transformer", *(
            n["controls"]["lstm"][f"failures tail k={k}"] for k in (0, 2))),
        ("attention without softmax", *(
            n["controls"]["linear"][f"failures tail k={k}"] for k in (0, 2))),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(COLUMN, 1.6), layout="constrained")
    ax.axhline(4.5, color="#E4E4E4", lw=0.6)
    for i, (_, raw, fil) in enumerate(rows):
        ax.plot([np.mean(fil), np.mean(raw)], [i, i], color="#D5D5D5", lw=1, zorder=1)
        ax.scatter(raw, [i] * len(raw), s=17, color="k", marker="v", lw=0, zorder=3)
        ax.scatter(
            fil, [i] * len(fil), s=17, facecolor="w", edgecolor="k", marker="v", lw=0.8, zorder=3
        )
    for k, name in ((2, "filter alone"),):
        ax.axvline(n["fail filter alone"][str(k)], color=GREY, ls=":", lw=1.1)
        ax.text(n["fail filter alone"][str(k)] - 1, -0.72, name, color=GREY, fontsize=7, ha="right")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.5, -0.95)
    ax.set_xlim(-2, 72)
    ax.set_xlabel("failures on hard series (%)")
    ax.legend(
        handles=[
            plt.Line2D([], [], color="k", marker="v", ls="none", label="unfiltered"),
            plt.Line2D([], [], color="k", marker="v", mfc="w", ls="none", label="filtered"),
        ],
        loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2,
    )  # fmt: skip
    save(fig, "training")


def size() -> None:
    families = load("scaling")
    n = load("paper_numbers")
    fig, ax = plt.subplots(figsize=(COLUMN, 1.75))
    ends = {"Chronos-Bolt": (-2, 0), "Chronos-3": (6, 6), "Toto 2.0": (-6, 0)}  # points: label
    for m in ("chronos-bolt", "chronos-3", "toto-2"):
        name, colour, mk = PUBLIC[m]
        models = families[name]["models"].values()
        x = [v["parameters (M)"] for v in models]
        raw, fil = ([v[f"failures k={k}"] for v in models] for k in (0, 3))
        ax.plot(x, raw, color=colour, marker=mk)
        ax.plot(x, fil, color=colour, marker=mk, mfc="w", mew=0.9, lw=0.9)
        ax.annotate(
            name, (x[-1], raw[-1]), (6, ends[name][0]), textcoords="offset points",
            color=colour, fontsize=7, va="center",
        )  # fmt: skip
    ours = [1.2, 4.8, 19.05]
    for k, face in (("0", "k"), ("2", "w")):
        y = [np.mean(n[f"fail {w} k={k}"]) for w in ("w128", "w256")]
        y.append(np.mean([n[f"fail main_s{i}"][k] for i in range(3)]))
        ax.plot(ours, y, color="k", marker=OURS[2], mfc=face, mew=0.9, lw=1.2 if k == "0" else 0.9)
    ax.text(1.25, 56, "ours", fontsize=7, va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 40000)
    ax.set_xticks([1, 10, 100, 1000], ["1 M", "10 M", "100 M", "1 B"])
    ax.minorticks_off()
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("parameters")
    ax.set_ylabel("failures on hard series (%)")
    ax.legend(
        handles=[
            plt.Line2D([], [], color=GREY, marker="o", label="unfiltered"),
            plt.Line2D([], [], color=GREY, marker="o", mfc="w", mew=0.9, lw=0.9, label="filtered"),
        ],
        loc="lower left", bbox_to_anchor=(0.1, 1.0), ncol=2, borderaxespad=0,
    )  # fmt: skip
    save(fig, "size")


SIGNALS = {
    "pulse": "Pulse",
    "breath": "Breathing",
    "heart": "ECG",
    "tide": "Tides",
    "ground": "Ground\nmotion",
    "chaos": "Simulated\nchaos",
}


def physical() -> None:
    r, g = load("physical"), load("resolution_gate")["physical"]
    lock = json.loads(Path("configs/physical_lock.json").read_text())
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(FULL, 1.95), gridspec_kw={"width_ratios": [1, 1.75], "wspace": 0.24}
    )
    a.axvspan(1e-6, 1, color=FAIL, lw=0)
    a.axhline(1, color="k", lw=0.6)
    for s in SIGNALS:
        for rate in ("fast", "slow"):
            share = lock["signals"][f"{s}_{rate}"]["noise share"]
            for m, (_, colour, mk) in PUBLIC.items():
                y = r[f"{s}_{rate} {m}"]["gain, steps 1"][0]
                a.plot(
                    share / lock["resolution"][m], y, marker=mk, color=colour, ms=3.2, mew=0.8,
                    mfc="w" if s == "chaos" else colour, ls="none",
                )  # fmt: skip
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(4e-5, 2.5e3)  # the simulated systems at the full rate lie outside, see the caption
    a.set_ylim(0.006, 2)
    a.set_xticks([1e-4, 1e-2, 1, 100], ["0.0001", "0.01", "1", "100"])
    a.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    a.minorticks_off()
    a.set_xlabel("noise share / resolution of the model")
    a.set_ylabel("relative squared error")
    a.text(0.6, 1.42, "failure predicted", fontsize=7, color="#A34A28", va="center", ha="right")
    a.text(2e3, 0.0085, "open: simulated", fontsize=7, color=GREY, ha="right")

    b.axhspan(0.9, 1.05, color="#EFEFEF", lw=0)
    b.axhline(1, color="k", lw=0.6)
    x, ticks = 0.0, []
    for s in SIGNALS:
        first = x
        for rate in ("fast", "slow"):
            for m, (_, colour, mk) in PUBLIC.items():
                key = "mean squared error, all steps"
                v = [g[f"{s}_{rate} {m} {lab}"][key][0] for lab in ("locked", "resolution")]
                b.plot([x, x], v, color="#CFCFCF", lw=0.6, zorder=1)
                b.plot(x, v[0], marker=mk, color=GREY, mfc="w", ms=2.8, mew=0.6, zorder=2)
                b.plot(x, v[1], marker=mk, color=colour, ms=2.8, mew=0, zorder=3)
                x += 1
            x += 1
        ticks.append((first + x - 2) / 2)
        if s != "chaos":
            b.axvline(x + 0.5, color="#E4E4E4", lw=0.6)
        x += 2
    b.set_yscale("log")
    b.set_ylim(0.83, 2.7)
    b.set_yticks([1, 1.5, 2, 2.5], ["1", "1.5", "2", "2.5"])
    b.minorticks_off()
    b.set_xlim(-1.5, x - 1.5)
    b.set_xticks(ticks, list(SIGNALS.values()))
    b.tick_params(axis="x", length=0)
    b.set_ylabel("relative squared error")
    handles = [
        plt.Line2D([], [], color=c, marker=mk, ls="none", ms=3.2, label=lab)
        for lab, c, mk in PUBLIC.values()
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=7,
        columnspacing=1.1, handletextpad=0.1,
    )  # fmt: skip
    letter(a, "a", -0.24)
    letter(b, "b", -0.1)
    save(fig, "physical")


def gain() -> None:
    g = load("foundation_report")["gain"]
    ours = load("spectral_gain")["tail"]
    parts = load("foundation_error_parts")["parts"]
    fig = plt.figure(figsize=(FULL, 1.66))
    a = fig.add_axes((0.07, 0.2, 0.29, 0.68))
    b = fig.add_axes((0.67, 0.2, 0.17, 0.68))
    edges = np.array(g["bands"])
    lam = np.sqrt(edges[1:-1] * edges[2:])
    a.plot(lam, g["Burg-8"][1:], color=GREY, ls="--", lw=1)
    seeds = np.array([ours[f"60k s{i}"][1:] for i in range(3)])
    a.plot(lam, seeds.mean(0), color=OURS[1], marker=OURS[2])
    for m, (_, colour, mk) in MODELS.items():
        a.plot(lam, g[m][1:], color=colour, marker=mk)
    a.set_xscale("log")
    a.minorticks_off()
    a.set_ylim(-0.08, 1.12)
    a.set_yticks([0, 0.5, 1])
    a.set_xticks([1e-6, 1e-4, 1e-2, 1])
    a.set_xlabel(r"variance $\lambda_i$ of the direction")
    a.set_ylabel(r"gain $g_i$")
    a.legend(
        handles=[
            plt.Line2D([], [], color=c, marker=mk, label=lab)
            for lab, c, mk in (OURS, *reversed(MODELS.values()))
        ] + [plt.Line2D([], [], color=GREY, ls="--", lw=1, label="Burg (classical)")],
        loc="center left", bbox_to_anchor=(1.01, 0.5), labelspacing=0.35, handlelength=1.6,
    )  # fmt: skip

    order = ("ours", "chronos-3", "timesfm-2.5", "chronos-2", "chronos-bolt")
    shades = dict(zip(PARTS, ("#7A3300", "#E39A5B", "#8FB3D1", "#DADADA"), strict=True))
    names = dict(
        zip(
            PARTS,
            (
                r"$\lambda_i<10^{-4}$",
                r"$10^{-4}\leq\lambda_i<10^{-2}$",
                r"$\lambda_i\geq10^{-2}$",
                "not a fixed filter",
            ),
            strict=True,
        )
    )
    for i, m in enumerate(order):
        left = 0.0
        for k, colour in shades.items():
            v = 100 * parts[m]["mean shares"][k]
            b.barh(i, v, left=left, color=colour, height=0.66, lw=0)
            left += v
    b.set_yticks(range(len(order)), [OURS[0] if m == "ours" else MODELS[m][0] for m in order])
    b.tick_params(axis="y", length=0)
    b.set_ylim(len(order) - 0.5, -0.5)
    b.set_xlim(0, 100)
    b.set_xticks([0, 50, 100])
    b.set_xlabel("share of the squared error (%)")
    b.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=names[k]) for k, c in shades.items()],
        loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=0.9, labelspacing=0.5,
    )  # fmt: skip
    letter(a, "a", -0.2)
    letter(b, "b", -0.62)
    save(fig, "gain")


def importance() -> None:
    g = load("spectral_gain")
    table = np.array(
        [[np.nan if v is None else v for v in r] for r in g["gain_by_eigenvalue_and_strength"]]
    )[1:]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    im = ax.imshow(table, origin="lower", aspect="auto", cmap="viridis", vmin=0.2, vmax=1.0)
    for (i, j), v in np.ndenumerate(table):
        if np.isfinite(v):
            ax.text(
                j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="k" if v > 0.7 else "w",
            )  # fmt: skip
    edges = g["strength_bands"]
    ax.set_xticks(np.arange(len(edges)) - 0.5, [f"{e:g}" for e in edges])
    ax.set_yticks(
        np.arange(len(table) + 1) - 0.5, [rf"$10^{{{k}}}$" for k in range(-7, len(table) - 6)]
    )
    ax.set_xlabel(r"importance, $w_i^2\lambda_i/\sigma^2$")
    ax.set_ylabel(r"variance $\lambda_i$ of the direction")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="median gain", ticks=[0.2, 0.6, 1.0])
    save(fig, "importance")


FIGURES: dict[str, Callable[[], None]] = {
    f.__name__: f
    for f in (
        intro,
        training,
        scaling,
        size,
        gain,
        horizon,
        ordinary,
        physical,
        importance,
    )
}


def main() -> None:
    style()
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()
