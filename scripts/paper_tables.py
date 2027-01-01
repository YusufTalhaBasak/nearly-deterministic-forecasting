"""The long tables of the appendix (``paper/tables``), from the reports of both rounds and of the
three models added after them.

PYTHONPATH=src python scripts/paper_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path("paper/tables")
MODELS = {
    "chronos-3": "Chronos-3",
    "timesfm-2.5": "TimesFM 2.5",
    "chronos-2": "Chronos-2",
    "chronos-bolt": "Chronos-Bolt",
}
NEW = {"toto-2": "Toto 2.0", "tirex": "TiRex", "moirai-2": "Moirai 2.0"}
PUBLIC = {  # from the most to the least precise
    "toto-2": "Toto 2.0",
    "chronos-3": "Chronos-3",
    "timesfm-2.5": "TimesFM 2.5",
    "tirex": "TiRex",
    "moirai-2": "Moirai 2.0",
    "chronos-2": "Chronos-2",
    "chronos-bolt": "Chronos-Bolt",
}
STEPS = (1, 2, 4, 8, 16, 32, 64)
ORDINARY = {
    "exchange": "Exchange rates",
    "electricity": "Electricity",
    "traffic": "Traffic",
    "solar": "Solar power",
    "nab": "NAB",
}


def load(name: str) -> Any:
    return json.loads(Path(f"results/{name}.json").read_text())


def interval(v: list[float]) -> str:
    return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"


def horizon_new(r: Any) -> str:
    rows = [r"\begin{tabular}{ll" + "r" * 7 + "}", r"\toprule"]
    rows.append(" & steps ahead & " + " & ".join(map(str, STEPS)) + r"\\")
    for s, title in (
        ("tail", "Hard series"),
        ("resonant", "Slow oscillations"),
        ("prior", "Prior"),
    ):
        rows += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\emph{{{title}}}}}\\"]
        for m, name in NEW.items():
            for lab, key in (("unfiltered", "raw"), ("filter, no gate", "k=3 always"),
                             ("method", "k=3 gated")):  # fmt: skip
                v = " & ".join(f"{100 * z:.1f}" for z in r[f"{s} {m} {key}"])
                rows.append(f"{name if key == 'raw' else ''} & {lab} & {v}" + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def ordinary_new(r: Any, first: Any) -> str:
    rows = [r"\begin{tabular}{llccc}", r"\toprule"]
    rows.append(r" & & \multicolumn{2}{c}{96 steps} & first four steps\\")
    rows.append(r" & & no gate & method & method\\")
    for s, title in ORDINARY.items():
        rows.append(r"\midrule")
        for i, (m, name) in enumerate(NEW.items()):
            v = (r[f"{s} {m} k=3 always"], r[f"{s} {m} k=3 gated"], first[f"{s} 2 {m}"])
            rows.append(f"{title if i == 0 else ''} & {name} & " + " & ".join(map(interval, v)))
            rows[-1] += r"\\"
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def speech(sp: Any) -> str:
    """Median and mean at both rates; the main text has the medians at 16 kHz."""
    rows = [r"\begin{tabular}{llrcccc}", r"\toprule"]
    rows.append(r" & & & \multicolumn{2}{c}{typical error (median of ratios)} & mean squared error"
                r" & typical error\\")  # fmt: skip
    rows.append(r" & & windows & vs.\ unfiltered & vs.\ Burg & vs.\ unfiltered & unfiltered vs.\ "
                r"Burg\\")  # fmt: skip
    for rate in (16000, 8000):
        rows.append(r"\midrule")
        for i, (m, name) in enumerate(PUBLIC.items()):
            k = f"speech_r{rate} {m}"
            v = (sp[f"{k} vs unfiltered"]["median"], sp[f"{k} vs Burg"]["median"],
                 sp[f"{k} vs unfiltered"]["mean"])  # fmt: skip
            lead = rf"{rate // 1000}\,kHz" if i == 0 else ""
            count = f"{sp[f'{k} windows']:,}".replace(",", r"\,")
            rows.append(f"{lead} & {name} & {count} & " + " & ".join(map(interval, v))
                        + f" & {sp[f'{k} raw vs Burg']:.2f}" + r"\\")  # fmt: skip
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def quantiles(more: Any) -> str:
    rows = [r"\begin{tabular}{lrrrrrr@{\hspace{16pt}}ccc}", r"\toprule"]
    rows.append(r" & \multicolumn{6}{c}{2\,000 hard series} & "
                r"\multicolumn{3}{c}{speech, 16\,kHz, second round}\\")  # fmt: skip
    rows.append(r" & \multicolumn{2}{c}{loss} & \multicolumn{2}{c}{width} & "
                r"\multicolumn{2}{c}{coverage (\%)} & loss of the method & "
                r"\multicolumn{2}{c}{coverage (\%)}\\")  # fmt: skip
    rows.append(r" & unfilt. & $k=3$ & unfilt. & $k=3$ & unfilt. & $k=3$ & vs.\ unfiltered & "
                r"unfilt. & method\\")  # fmt: skip
    rows.append(r"\midrule")

    def number(v: float) -> str:
        return f"{v:.1f}" if v >= 9.95 else f"{v:.2f}"

    for m, name in PUBLIC.items():
        q = more[f"quantiles {m}"]
        a, b = q["tail k=0"], q["tail k=3"]
        u, w = q["speech_r16000 unfiltered"], q["speech_r16000 method"]
        cells = [number(z[k]) for k in ("loss over best", "width over true") for z in (a, b)]
        cells += [str(int(100 * z["coverage of 0.8"] + 0.5)) for z in (a, b)]
        cells.append(interval(w["mean loss over unfiltered"]))
        cells += [str(int(100 * z["coverage of 0.8"] + 0.5)) for z in (u, w)]
        rows.append(f"{name} & " + " & ".join(cells) + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def horizon(rounds: list[Any]) -> str:
    rows = [r"\begin{tabular}{ll" + "r" * 7 + "@{\\hspace{14pt}}" + "r" * 7 + "}", r"\toprule"]
    rows.append(r" & & \multicolumn{7}{c}{first round} & \multicolumn{7}{c}{second round}\\")
    rows.append(" & steps ahead & " + " & ".join(str(h) for h in (*STEPS, *STEPS)) + r"\\")
    for s, title in (
        ("tail", "Hard series"),
        ("resonant", "Slow oscillations"),
        ("prior", "Prior"),
    ):
        rows += [r"\midrule", rf"\multicolumn{{16}}{{l}}{{\emph{{{title}}}}}\\"]
        for m, name in MODELS.items():
            for lab, key in (("unfiltered", "raw"), ("filter, no gate", "k=3 always"),
                             ("method", "k=3 gated")):  # fmt: skip
                v = [100 * z for r in rounds for z in r[f"{s} {m} {key}"]]
                first = name if key == "raw" else ""
                rows.append(f"{first} & {lab} & " + " & ".join(f"{z:.1f}" for z in v) + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def ordinary(rounds: list[Any]) -> str:
    def cell(v: list[float]) -> str:
        return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"

    rows = [r"\begin{tabular}{llcccc}", r"\toprule"]
    rows.append(r" & & \multicolumn{2}{c}{first round} & \multicolumn{2}{c}{second round}\\")
    rows.append(r" & & no gate & method & no gate & method\\")
    for s, title in ORDINARY.items():
        rows.append(r"\midrule")
        for i, (m, name) in enumerate(MODELS.items()):
            cells = []
            for r in rounds:
                for key in ("always", "gated"):
                    k = f"{s} {m} k=3 {key}"
                    cells.append(cell(r[k]) if k in r else "--")
            rows.append(f"{title if i == 0 else ''} & {name} & " + " & ".join(cells) + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def first_steps(r: Any) -> str:
    def cell(v: list[float]) -> str:
        return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"

    rows = [r"\begin{tabular}{llcccc}", r"\toprule"]
    rows.append(" & round & " + " & ".join(MODELS.values()) + r"\\")
    rows.append(r"\midrule")
    for s, title in ORDINARY.items():
        for k in (1, 2):
            if f"{s} {k} chronos-3" in r:
                cells = " & ".join(cell(r[f"{s} {k} {m}"]) for m in MODELS)
                name = title if k == 1 or s == "nab" else ""
                rows.append(f"{name} & {k} & {cells}" + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def cost(c: Any) -> str:
    rows = [r"\begin{tabular}{lrrrrr@{\hspace{18pt}}rrrrr}", r"\toprule"]
    rows.append(r" & \multicolumn{5}{c}{unfiltered} & \multicolumn{5}{c}{method}\\")
    rows.append("steps ahead & " + " & ".join([*map(str, (1, 2, 4, 8, 16))] * 2) + r"\\")
    rows.append(r"\midrule")

    def number(v: float) -> str:
        return f"{v:.0f}" if v >= 99.5 else f"{v:.1f}" if v >= 9.95 else f"{v:.2f}"

    dots = " & ".join(["--"] * 4)
    ours = [float(np.mean(c["ours"][k]["total over best"])) for k in ("unfiltered", "method")]
    rows.append(
        f"Our transformers & {number(ours[0])} & {dots} & {number(ours[1])} & {dots}" + r"\\"
    )
    for m, name in PUBLIC.items():
        v = [*c[m]["unfiltered"]["total over best"], *c[m]["method"]["total over best"]]
        rows.append(f"{name} & " + " & ".join(map(number, v)) + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def cutoffs(parts: Any) -> str:
    cuts = ("below 0.0001", "below 0.001", "below 0.01")
    rows = [r"\begin{tabular}{lrrr@{\hspace{18pt}}rrrr}", r"\toprule"]
    rows.append(r" & \multicolumn{3}{c}{share of the error} & \multicolumn{4}{c}{failing series}\\")
    cols = [rf"$<10^{{{k}}}$" for k in (-4, -3, -2)]
    rows.append(" & " + " & ".join([*cols, "all", *cols]) + r"\\")
    rows.append(r"\midrule")
    for m, name in {"ours": "Our transformers", **MODELS}.items():
        r = parts[m]
        v = [r[c]["share"] for c in cuts]
        v += [r["failures"], *(r[c]["failures if removed"] for c in cuts)]
        rows.append(f"{name} & " + " & ".join(str(int(100 * z + 0.5)) for z in v) + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


SIGNALS = {
    "pulse": "Pulse",
    "breath": "Breathing",
    "heart": "ECG",
    "tide": "Tides",
    "ground": "Ground motion",
    "chaos": "Simulated chaos",
}


def physical(r: Any, g: Any, lock: Any) -> str:
    """Errors relative to the unfiltered model, marked where the interval settles the rule."""
    models = list(PUBLIC)
    rows = [r"\begin{tabular}{llr" + "c" * len(models) + "}", r"\toprule"]
    head = " & ".join(PUBLIC.values())
    rows.append(rf" & rate & noise share & {head}\\")

    def number(v: float, bold: bool) -> str:
        if v < 0.005:
            digit, power = f"{v:.0e}".split("e")
            text = rf"{digit}\cdot10^{{{int(power)}}}"
            return rf"$\mathbf{{{text}}}$" if bold else f"${text}$"
        return rf"\textbf{{{v:.2f}}}" if bold else f"{v:.2f}"

    def share(v: float) -> str:
        power = int(np.floor(np.log10(v)))
        return f"{v:.2f}" if v > 0.02 else rf"${v / 10**power:.1f}\cdot10^{{{power}}}$"

    blocks: tuple[tuple[str, str, int], ...] = (
        ("Typical squared error, first step", "gain, steps 1", 0),
        ("Typical squared error, steps 2--4", "gain, steps 2-4", 0),
        ("Mean squared error, steps 1--64", "mean squared error, all steps", 1),
        ("Mean squared error, steps 1--64, gate at the resolution of the model", "strict", 1),
    )
    for title, key, harm in blocks:
        rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{{3 + len(models)}}}{{l}}{{\emph{{{title}}}}}\\")
        for s, name in SIGNALS.items():
            for rate, label in (("fast", "full"), ("slow", "quarter")):
                d = lock["signals"][f"{s}_{rate}"]
                cells = []
                for m in models:
                    if key == "strict":
                        v = g[f"{s}_{rate} {m} resolution"]["mean squared error, all steps"]
                    else:
                        v = r[f"{s}_{rate} {m}"][key]
                    mark = v[2] >= 1.05 if harm else v[2] < 1
                    text = number(v[0], not harm and mark) + (
                        r"$^\dagger$" if harm and mark else ""
                    )
                    predicted = not harm and m in d["predicted to fail"]
                    cells.append(rf"\underline{{{text}}}" if predicted else text)
                first = name if rate == "fast" else ""
                rows.append(f"{first} & {label} & {share(d['noise share'])} & "
                            + " & ".join(cells) + r"\\")  # fmt: skip
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def up(v: float) -> str:
    """One decimal, rounded half up as in the text."""
    return f"{np.floor(10 * v + 0.5 + 1e-9) / 10:.1f}"


def gate(g: Any) -> str:
    """The gate at 0.3 and the gate at the resolution of the model, side by side."""
    rows = [
        r"\begin{tabular}{l@{\hspace{12pt}}rrr@{\hspace{12pt}}rrr@{\hspace{12pt}}cc@{\hspace{12pt}}cc}"
    ]
    rows.append(r"\toprule")
    rows.append(
        r" & \multicolumn{3}{c}{hard series, 1 step} & \multicolumn{3}{c}{hard series, 4 steps} & "
        r"\multicolumn{2}{c}{speech, 16\,kHz, 1 step} & "
        r"\multicolumn{2}{c}{ordinary data, steps 1--4}\\"
    )
    rows.append(" & none & 0.3 & res. & none & 0.3 & res. & 0.3 & res. & 0.3 & res." + r"\\")
    rows.append(r"\midrule")
    labels = ("unfiltered", "locked", "resolution")
    for m, name in PUBLIC.items():
        t = g[f"tail {m}"]
        cells = [up(t[f"failures {lab}"][h]) for h in (0, 2) for lab in labels]
        for lab in labels[1:]:
            v = g[f"speech_r16000 {m} {lab}"]["gain, step 1"]
            cells.append(f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]")
        for lab in labels[1:]:
            key = "mean squared error, steps 1-4"
            z = [g[f"{s} {m} {lab}"][key][0] for s in ORDINARY]
            cells.append(f"{min(z):.2f}--{max(z):.2f}")
        rows.append(f"{name} & " + " & ".join(cells) + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def gate_test(r: Any, lock: Any) -> str:
    """The test of the gate by data set: ranges over the models and cases held."""
    names = {
        "breath": "Breathing", "heart": "ECG", "pressure": "Blood pressure", "tide": "Tides",
        "ground": "Ground motion", "chaos": "Simulated chaos",
        "pedestrians": "Pedestrians", "air": "Air quality", "weather": "Weather",
        "wind": "Wind power", "demand": "Electricity demand",
    }  # fmt: skip
    rows = [r"\begin{tabular}{llrrrcrcrcrc}", r"\toprule"]
    rows.append(
        r" & & & & & \multicolumn{4}{c}{all steps} & \multicolumn{2}{c}{steps 1--4} & first step,\\"
    )
    rows.append(
        r" & rate & windows & units & noise share & \multicolumn{2}{c}{gate at 0.3} & "
        r"\multicolumn{2}{c}{at the resolution} & \multicolumn{2}{c}{at the resolution} & "
        r"where open\\"
    )
    rows.append(r"\midrule")
    for s, d in lock["sets"].items():
        if s in ("tail", "prior", "resonant"):
            continue
        name, _, rate = s.partition("_")
        if s == "pedestrians":
            rows.append(r"\midrule")
        cells = []
        for key in ("all steps, 0.3", "all steps, resolution", "steps 1-4, resolution"):
            v = [r[f"{s} {m}"][key] for m in PUBLIC]
            lo, hi = min(z[0] for z in v), max(z[0] for z in v)
            cells += [f"{lo:.2f}--{hi:.2f}", f"{sum(z[2] < 1.05 for z in v)} of 7"]
        judged = d["judged by rule 3"]
        clear = sum(r[f"{s} {m}"]["typical, step 1, where open"][2] < 1 for m in judged)
        cells.append(f"{clear} of {len(judged)}" if judged else "--")
        share = d["noise share"]
        digit, power = f"{share:.1e}".split("e")
        text = f"{share:.2f}" if share > 0.02 else rf"${digit}\cdot10^{{{int(power)}}}$"
        label = {"fast": "full", "slow": "quarter", "": ""}[rate]
        rows.append(
            f"{names[name] if rate != 'slow' else ''} & {label} & {d['windows']} & {d['units']} & "
            f"{text} & " + " & ".join(cells) + r"\\"
        )
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def sizes(families: Any) -> str:
    rows = [r"\begin{tabular}{llrrrrrr}", r"\toprule"]
    rows.append(r" & & & & \multicolumn{2}{c}{failures (\%)} & \multicolumn{2}{c}{typical cost}\\")
    rows.append(
        r" & checkpoint & parameters & resolution & unfiltered & $k=3$ & unfiltered & $k=3$\\"
    )
    for name, family in families.items():
        rows.append(r"\midrule")
        for i, (m, v) in enumerate(family["models"].items()):
            p, z = v["parameters (M)"], v["resolution"]
            size = f"{p / 1000:.1f} B" if p >= 1000 else f"{p:.0f} M"
            power = int(np.floor(np.log10(z)))
            cost = [v[f"total over best k={k}"] for k in (0, 3)]
            rows.append(
                f"{name if i == 0 else ''} & {NAMES[m]} & {size} & "
                rf"${z / 10**power:.1f}\cdot10^{{{power}}}$ & {up(v['failures k=0'])} & "
                f"{up(v['failures k=3'])} & {cost[0]:.{0 if cost[0] >= 99.5 else 1}f} & "
                f"{cost[1]:.2f}" + r"\\"
            )
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def limits(z: Any) -> str:
    """Hard series with an avoidable error above one, two and ten times the noise variance."""
    rows = [r"\begin{tabular}{lrrr@{\hspace{18pt}}rrr}", r"\toprule"]
    rows.append(r" & \multicolumn{3}{c}{without filter} & \multicolumn{3}{c}{method}\\")
    rows.append(r" & $D>r$ & $D>2r$ & $D>10r$ & $D>r$ & $D>2r$ & $D>10r$\\")
    rows.append(r"\midrule")
    for m, name in {**PUBLIC, "ours": "Our transformers"}.items():
        cells = [up(v) for k in ("0", "gated") for v in z[f"{m} {k}"]]
        rows.append(f"{name} & " + " & ".join(cells) + r"\\")
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def within(z: Any) -> str:
    """Rank correlation between resolution and gain among the seven models, by set."""
    names = {"pulse": "Pulse", "breath": "Breathing", "heart": "ECG", "tide": "Tides",
             "ground": "Ground motion", "chaos": "Simulated chaos"}  # fmt: skip
    rows = [r"\begin{tabular}{lcc}", r"\toprule", r" & full rate & quarter rate\\", r"\midrule"]
    for s, name in names.items():
        v = [z[f"{s}_{r}"] for r in ("fast", "slow")]
        rows.append(f"{name} & " + " & ".join("--" if x is None else f"${x:.2f}$" for x in v)
                    + r"\\")  # fmt: skip
    return "\n".join([*rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


NAMES = {
    "toto-2-4m": "4m", "toto-2-22m": "22m", "toto-2": "313m (main text)", "toto-2-1b": "1B",
    "toto-2-2.5b": "2.5B", "chronos-3-tiny": "tiny", "chronos-3-mini": "mini",
    "chronos-3-small": "small", "chronos-3": "base (main text)", "chronos-3-large": "large",
    "chronos-bolt-tiny": "tiny", "chronos-bolt-mini": "mini", "chronos-bolt-small": "small",
    "chronos-bolt": "base (main text)",
}  # fmt: skip


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rounds = [load("confirm"), load("confirm2")]
    (OUT / "horizon.tex").write_text(horizon(rounds))
    (OUT / "ordinary.tex").write_text(ordinary(rounds))
    (OUT / "first_steps.tex").write_text(first_steps(load("paper_numbers")["first steps"]))
    (OUT / "cutoffs.tex").write_text(cutoffs(load("foundation_error_parts")["parts"]))
    (OUT / "cost.tex").write_text(cost(load("paper_numbers")["cost"]))
    more = load("foundation_more")
    (OUT / "horizon_new.tex").write_text(horizon_new(more["second round"]))
    first = load("paper_numbers")["first steps"]
    (OUT / "ordinary_new.tex").write_text(ordinary_new(more["second round"], first))
    (OUT / "speech.tex").write_text(speech(load("paper_numbers")["speech"]))
    (OUT / "quantiles.tex").write_text(quantiles(more))
    lock = json.loads(Path("configs/physical_lock.json").read_text())
    (OUT / "physical.tex").write_text(
        physical(load("physical"), load("resolution_gate")["physical"], lock)
    )
    (OUT / "gate.tex").write_text(gate(load("resolution_gate")["other"]))
    test_lock = json.loads(Path("configs/gate_lock.json").read_text())
    (OUT / "gate_test.tex").write_text(gate_test(load("gate_test"), test_lock))
    (OUT / "limits.tex").write_text(limits(load("paper_numbers")["other limits"]))
    (OUT / "within.tex").write_text(within(load("physical")["resolution and gain within a set"]))
    (OUT / "sizes.tex").write_text(sizes(load("scaling")))


if __name__ == "__main__":
    main()
