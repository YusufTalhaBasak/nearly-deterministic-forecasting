"""Check the numbers in the text of the paper against the result files.

Every claim below is a sentence fragment of ``main.tex`` whose numbers are filled in from the result
files; the script fails if a fragment is not in the text.  The long tables of the appendix are
written by ``paper_tables.py`` and need no check.

    PYTHONPATH=src python scripts/check_paper_numbers.py paper/main.tex
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

FIRST = ("chronos-3", "timesfm-2.5", "chronos-2", "chronos-bolt")
NEW = ("toto-2", "tirex", "moirai-2")  # added after the second round
PUBLIC = (*FIRST, *NEW)
SETS = ("exchange", "electricity", "traffic", "solar", "nab")
COST = ("unfiltered", "method")
NAMES = {
    "chronos-3": "Chronos-3",
    "timesfm-2.5": "TimesFM 2.5",
    "chronos-2": "Chronos-2",
    "chronos-bolt": "Chronos-Bolt",
    "toto-2": "Toto 2.0",
    "tirex": "TiRex",
    "moirai-2": "Moirai 2.0",
}


def load(name: str) -> Any:
    return json.loads(Path(f"results/{name}.json").read_text())


def fixed(v: float, digits: int = 0) -> str:
    """Rounded half up, as a reader would."""
    return f"{np.floor(v * 10**digits + 0.5 + 1e-9) / 10**digits:.{digits}f}"


def span_of(v: list[float], digits: int = 0) -> str:
    return f"{fixed(min(v), digits)}--{fixed(max(v), digits)}"


def interval(v: list[float]) -> str:
    return f"{fixed(v[0], 2)} [{fixed(v[1], 2)}, {fixed(v[2], 2)}]"


def claims() -> list[str]:
    n, c1, more = load("paper_numbers"), load("confirm"), load("foundation_more")
    old2, new2 = load("confirm2"), more["second round"]
    c2 = old2 | new2
    parts, gain = load("foundation_error_parts")["parts"], load("foundation_report")["gain"]
    raw = {m: n[f"fail {m}"]["0"] for m in PUBLIC}
    fil = {k: {m: n[f"fail {m}"][k] for m in PUBLIC} for k in ("2", "3")}
    ours = {k: [n[f"fail main_s{i}"][k] for i in range(3)] for k in ("0", "2")}
    alone = {k: n["fail filter alone"][k] for k in ("2", "3")}
    f"{fixed(min(raw.values()))}--{fixed(max(raw.values()))}"
    f"{fixed(min(fil['3'].values()))}--{fixed(max(fil['3'].values()))}"
    changed = {
        k: float(np.mean(n[f"fail {k} k=0"])) for k in ("long", "log32", "tail15", "tail15log")
    }
    less = {}
    for k, (mid, lo, hi) in n["change in failures"].items():
        less[k] = f"{fixed(-mid, 1)} points [{fixed(-hi, 1)}, {fixed(-lo, 1)}]"
    others = [v for k in (*changed, "w128", "w256") for v in n[f"fail {k} k=2"]]
    diff = n["fail main differenced"]
    control, lstm = n["controls"], n["change in failures"]["lstm"]
    wide = n["twice the width"]
    assert wide["width 1024"][0] == wide["width 1024"][1] == wide["width 512"][0]
    alike = control["lstm"]["correlation of failures with main"]
    linear = [control["linear"][f"failures tail k={k}"] for k in (0, 2)]
    cost = {k: {m: n["cost"][m][k]["total over best"] for m in PUBLIC} for k in COST}
    first = [cost["unfiltered"][m][0] for m in PUBLIC]
    fourth = [cost["unfiltered"][m][2] for m in PUBLIC]
    after = [[cost["method"][m][h] for m in PUBLIC] for h in (0, 2)]
    curves = n["curves"]
    slopes = [curves[f"{m} slope"] for m in PUBLIC]
    out = [
        rf"and in {fixed(float(np.mean(ours['0'])))}\% of the forecasts of transformers "
        "that we trained",
        rf"for the public models and to {fixed(float(np.mean(ours['2'])), 1)}\% for our "
        "transformers",
        rf"fail on {fixed(ours['0'][0], 1)}, {fixed(ours['0'][1], 1)} and "
        rf"{fixed(ours['0'][2], 1)}\%",
        rf"the seven public models on {span_of(list(raw.values()))}\%, while Burg's "
        "method does not",
        rf"fall from {span_of(list(raw.values()))}\% to "
        rf"{span_of([n[f'fail {m}']['3'] for m in PUBLIC])}\%. With two",
        rf"from {fixed(float(np.mean(ours['0'])))}\% to {fixed(changed['tail15log'])}\% at best",
        rf"changes little ({fixed(changed['long'], 1)}\%, against {fixed(ours['0'][0], 1)}\%",
        rf"32-bit precision ({fixed(changed['log32'], 1)}\%)",
        rf"lowers the failures by {less['tail15']}",
        rf"by {less['tail15log']}, to "
        rf"{fixed(changed['tail15log'], 1)}\%",
        *(
            f"{lab} & 3 & " + " & ".join(fixed(v, 2) for v in n["ratio to Bayes"][k])
            for lab, k in (
                ("width 512 (main)", "main"),
                ("width 512, 15 times more hard series", "tail15"),
                ("the same with the scale-free loss", "tail15log"),
                ("width 512, attention without softmax", "linear"),
                ("LSTM, same size", "lstm"),
            )
        ),
        "all of it the failures fall from "
        + " to ".join(fixed(float(np.mean(n[f"fail {k} k=0"])), 1) for k in ("w128", "w256"))
        + rf" and {fixed(float(np.mean(ours['0'])), 1)}\%",
        rf"On another {wide['hard tasks'][0]} hard series two networks",
        rf"fail as often ({fixed(wide['width 1024'][0], 1)}\% each) as the main model",
        "The LSTM fails on "
        + "{}, {} and {}".format(*(fixed(v, 1) for v in control["lstm"]["failures tail k=0"]))
        + rf"\% of the hard series (${fixed(lstm[0], 1)}$ points $[{fixed(lstm[1], 1)},"
        rf"{fixed(lstm[2], 1)}]$ against",
        rf"correlate by {fixed(alike, 2)}, as much as",
        rf"on all series and fails on {fixed(float(np.mean(linear[0])), 1)}\% of the hard ones",
        rf"{fixed(n['ratio to Bayes']['main'][2], 2)} for the transformer, "
        rf"{fixed(n['ratio to Bayes']['lstm'][2], 2)} for the LSTM and",
        rf"fail on at most {fixed(max(others), 1)}\% of the hard series, the LSTMs on at most "
        rf"{fixed(max(control['lstm']['failures tail k=2']), 1)}\% and the networks "
        rf"without softmax on {span_of(linear[1], 1)}\%",
        rf"fails on {fixed(alone['3'])}\% of the series with three coefficients and on "
        rf"{fixed(alone['2'])}\% with two",
        rf"error of the public models is {fixed(min(first))} to {fixed(max(first))} times the "
        rf"smallest possible one",
        rf"typically still {fixed(min(fourth), 1)}--{fixed(max(fourth), 1)} times",
        rf"our own transformers this factor is only "
        rf"{fixed(float(np.mean(n['cost']['ours']['unfiltered']['total over best'])), 1)}",
        rf"falls from {fixed(min(first))}--{fixed(max(first))} to {fixed(min(after[0]), 2)}--"
        rf"{fixed(max(after[0]), 2)} times",
        rf"with the method {fixed(min(after[1]), 2)}--{fixed(max(after[1]), 2)} times",
        rf"slope of {fixed(curves['burg slope'], 2)} on",
        rf"public models are {fixed(min(slopes), 2)} to {fixed(max(slopes), 2)}",
        rf"to {fixed(n['noise share of hard tasks']['k=2'][1], 2)} with two coefficients and to "
        rf"{fixed(n['noise share of hard tasks']['k=3'][1], 2)} with three",
        rf"leaves our transformers with {fixed(min(diff))}--{fixed(max(diff))}\% failures",
        *(
            rf"{lab} & "
            + " & ".join(
                fixed(float(np.mean(control[k][f"failures tail k={q}"])), 1) for q in (0, 2)
            )
            + " & --"
            for lab, k in (
                ("Our transformers", "main"),
                ("Our LSTMs", "lstm"),
                ("Ours without softmax", "linear"),
            )
        ),
        rf"filter alone & -- & {fixed(alone['2'], 1)} & {fixed(alone['3'], 1)}",
    ]
    for m in PUBLIC:
        v = " & ".join(fixed(n[f"fail {m}"][k], 1) for k in ("0", "2", "3"))
        out.append(rf"{NAMES[m]} & {v}\\")
    # what the directions of low variance account for
    weak = [100 * parts[m]["mean shares"]["below 1e-4"] for m in FIRST]
    rest = [100 * parts[m]["mean shares"]["no fixed filter"] for m in (*FIRST, "ours")]
    before = [100 * parts[m]["failures"] for m in FIRST]
    after = [100 * parts[m]["below 0.0001"]["failures if removed"] for m in FIRST]
    drop = max(
        1 - parts[m][k]["failures if removed"] / parts[m]["failures"]
        for m in (*FIRST, "ours")
        for k in ("below 0.0001", "below 0.001", "below 0.01")
    )
    low = [gain[f"{m} weak, strong"][0] for m in FIRST]
    out += [
        rf"hold {fixed(min(weak))}--{fixed(max(weak))}\% of the squared error in the public models "
        rf"and {fixed(100 * parts['ours']['mean shares']['below 1e-4'])}\% in ours",
        rf"from {fixed(min(before))}--{fixed(max(before))}\% to {fixed(min(after))}--"
        rf"{fixed(max(after))}\% in the public models and from "
        rf"{fixed(100 * parts['ours']['failures'])} to "
        rf"{fixed(100 * parts['ours']['below 0.0001']['failures if removed'])}\%",
        rf"cures at most {fixed(100 * drop)}\% of the failures",
        rf"over a part, {span_of(rest)}\%, that changes from position to position",
        rf"use ${fixed(min(low), 2)}$ to {fixed(max(low), 2)} times the right weight, against "
        rf"{fixed(gain['Burg-8 weak, strong'][0], 2)}",
    ]
    # several steps ahead, second round
    h4 = {
        (s, m, k): 100 * c2[f"{s} {m} {key}"][2]
        for s in ("tail", "resonant")
        for m in PUBLIC
        for k, key in ((0, "raw"), (1, "k=3 gated"))
    }
    hard, slow = ([[h4[s, m, k] for m in PUBLIC] for k in (0, 1)] for s in ("tail", "resonant"))
    out += [
        rf"on hard series fall from {span_of(hard[0])}\% to {span_of(hard[1])}\%",
        rf"failures at four steps fall from {span_of(slow[0])}\% to {span_of(slow[1])}\%",
        rf"fails on {fixed(100 * c2['tail chronos-bolt k=3 always'][-1])}\% of hard series at 64 "
        rf"steps, against {fixed(100 * c2['tail chronos-bolt raw'][-1])}\%",
    ]
    # ordinary data
    sets = SETS
    gated = {(s, m): c2[f"{s} {m} k=3 gated"] for s in sets for m in PUBLIC}
    always = {(s, m): c2[f"{s} {m} k=3 always"] for s in sets for m in PUBLIC}
    first = {(s, m): c1[f"{s} {m} k=3 gated"] for s in sets[:4] for m in FIRST}
    worst = first.pop(("exchange", "chronos-2"))
    alt = [v for k, v in n["alternative"].items() if re.search(r" 2 (?!Burg)", k)]
    beyond = [k for k, v in gated.items() if v[2] >= 1.05]
    if beyond != [("exchange", "chronos-bolt"), ("exchange", "moirai-2"), ("solar", "moirai-2")]:
        out.append(f"intervals beyond 1.05: {beyond}")
    out += [
        rf"over 96 steps in {sum(v[0] > 1 for v in always.values())} of the 35 cases of the second "
        rf"round, up to "
        rf"{fixed(max(v[0] for v in always.values()))}-fold",
        rf"between {fixed(min(v[0] for v in gated.values()), 2)} and "
        rf"{fixed(max(v[0] for v in gated.values()), 2)} times",
        *(f"({interval(gated[k])})" for k in beyond),
        rf"ratio was {fixed(min(v[0] for v in first.values()), 2)}--"
        rf"{fixed(max(v[0] for v in first.values()), 2)} in 15 of 16",
        rf"({fixed(worst[0], 2)} [{fixed(worst[1], 2)}, {fixed(worst[2], 2)}])",
        rf"up to {fixed(max(v['Burg everywhere'] for v in alt), 1)} times",
        rf"gives {fixed(min(v['Burg where open'] for v in alt), 2)}--"
        rf"{fixed(max(v['Burg where open'] for v in alt), 2)} times",
    ]
    first4, sign = n["first steps"], {}
    for s in sets:
        sign[s] = [100 * (first4[f"{s} 2 {m}"][0] - 1) for m in PUBLIC]
    grid = [*sign["electricity"], *sign["traffic"]]
    change = sign["exchange"]
    is_open = {s: 100 * first4[f"open {s} 2"] for s in sets}
    rare = [is_open[s] for s in ("electricity", "traffic", "nab")]
    out += [
        rf"open on {fixed(is_open['exchange'])}\% of all 96 steps on exchange rates, "
        rf"{fixed(is_open['solar'])}\% on solar power and {fixed(min(rare))}--"
        rf"{fixed(max(rare))}\% on the other three",
        rf"on exchange rates by ${fixed(min(change))}$ to $+{fixed(max(change))}$\%, but raises it "
        rf"by {span_of(grid)}\% on electricity and traffic and by {span_of(sign['solar'])}\% on "
        rf"solar power",
    ]
    ten = [n["other limits"][f"{m} 0"][2] for m in PUBLIC]
    out.append(rf"ten times the noise on {span_of(ten)}\% of these series")
    # speech
    sp = n["speech"]
    typical = {
        r: [100 * (1 - sp[f"speech_r{r} {m} vs unfiltered"]["median"][0]) for m in PUBLIC]
        for r in ("16000", "8000")
    }
    mean = {
        r: [100 * (1 - sp[f"speech_r{r} {m} vs unfiltered"]["mean"][0]) for m in PUBLIC]
        for r in ("16000", "8000")
    }
    noise = n["noise share of recordings"]
    out += [
        rf"of the first step by {fixed(min(typical['16000']))}--{fixed(max(typical['16000']))}\%",
        "the gain at the first step is "
        rf"{fixed(min(typical['8000']))}--{fixed(max(typical['8000']))}\%",
        rf"falls less than the typical one, by {span_of(mean['16000'])}\% at 16\,kHz "
        rf"and by up to {fixed(max(mean['8000']))}\% at 8\,kHz",
        rf"windows is {fixed(noise['speech_r16000'], 3)} at 16\,kHz and "
        rf"{fixed(noise['speech_r8000'], 2)} at 8\,kHz",
    ]
    excluded = sum(sp[f"speech_r8000 {m} vs unfiltered"]["median"][2] < 0.995 for m in PUBLIC)
    many = "interval excludes" if excluded == 1 else "intervals exclude"
    out.append(f"only {('no', 'one', 'two', 'three')[excluded]} {many} no change")
    # quantiles
    q = {m: more[f"quantiles {m}"] for m in PUBLIC}
    hard0, hard3 = ([q[m][f"tail k={k}"] for m in PUBLIC] for k in (0, 3))
    talk = [q[m]["speech_r16000 method"] for m in PUBLIC]
    width0, width3 = ([v["width over true"] for v in h] for h in (hard0, hard3))
    cover0, cover3, cover_talk = (
        span_of([100 * v["coverage of 0.8"] for v in h]) for h in (hard0, hard3, talk)
    )
    lower = [100 * (1 - v["mean loss over unfiltered"][0]) for v in talk]
    out += [
        rf"contain the next value in {cover0}\% of cases, but they are typically "
        rf"{fixed(min(width0))} to {fixed(max(width0))} times as wide",
        rf"they are {span_of(width3, 2)} times as wide as the ideal ones and contain "
        "the next value in "
        rf"{cover3}\% of cases",
        rf"quantile loss at 16\,kHz falls by {span_of(lower)}\%",
        rf"are too narrow and contain only {cover_talk}\%",
    ]
    # the cases in which the rules held
    total = {}
    spoken = load("speech_context_only")["rule 5"]
    for i, d in enumerate((c1, old2, new2)):
        d["rule 5"] = list(spoken[("first", "second", "added")[i]].values())
    for i in range(1, 6):
        held = [f"{sum(d[f'rule {i}'])} of {len(d[f'rule {i}'])}" for d in (c1, old2, new2)]
        out.append(" & ".join(held))
        cases = [v for d in (c1, old2, new2) for v in d[f"rule {i}"]]
        total[i] = (sum(cases), len(cases))
    if any(a != b for a, b in (total[i] for i in (1, 2, 3))):
        out.append(f"cases missed by rules 1 to 3: {total}")
    out += [
        rf"They held in all {sum(total[i][1] for i in (1, 2, 3))} cases",
        rf"held in {total[4][0]} of {total[4][1]} cases",
        rf"in {total[5][0]} of {total[5][1]} (Table",
    ]
    return out + sizes(alone) + physical() + gate_test()


def sizes(alone: dict[str, float]) -> list[str]:
    """Public models of different size."""
    families, n = load("scaling"), load("paper_numbers")
    small = {k: next(iter(v["models"].values())) for k, v in families.items()}
    large = {k: list(v["models"].values())[-1] for k, v in families.items()}
    every = [v for f in families.values() for v in f["models"].values()]
    raw = [v["failures k=0"] for v in every] + [n[f"fail {m}"]["0"] for m in PUBLIC]
    fil = [v["failures k=3"] for v in every] + [n[f"fail {m}"]["3"] for m in PUBLIC]
    millions = [v["parameters (M)"] for v in every]
    others = [m for m in PUBLIC if m not in ("toto-2", "chronos-3", "chronos-bolt")]
    step = []
    for k in ("Toto 2.0", "Chronos-3"):
        change = small[k]["failures k=0"] - large[k]["failures k=0"]
        step.append(change / np.log10(large[k]["parameters (M)"] / small[k]["parameters (M)"]))
    if fixed(min(step) / 10) != "1" or fixed(max(step) / 10) != "1":
        raise ValueError(f"points per tenfold size: {step}")
    a, b = "failures k=0", "failures k=3"
    span = f"{fixed(min(raw))}--{fixed(max(raw))}"
    bolt = [v[a] for v in families["Chronos-Bolt"]["models"].values()]
    return [
        rf"in {span}\% of the forecasts of {len(every) + len(others)} public foundation models",
        rf"From {fixed(min(millions))} million to {fixed(max(millions) / 1000, 1)} billion "
        "parameters",
        rf"{len(every) + len(others)} public foundation models that we test fail in {span}\%",
        rf"failures to {fixed(min(fil))}--{fixed(max(fil))}\% for the public models",
        rf"Toto~2.0 fall from {fixed(small['Toto 2.0'][a])} to {fixed(large['Toto 2.0'][a])}\%",
        rf"the failures of Chronos-3 fall from {fixed(small['Chronos-3'][a])} to "
        rf"{fixed(large['Chronos-3'][a])}\%",
        rf"Chronos-Bolt stays at {span_of(bolt)}\%",
        "fails on {}, {} and {}".format(*(fixed(small[k][b]) for k in families)),
        rf"model size, for {len(every)} public models",
    ]


def physical() -> list[str]:
    """The physical signals, and the gate at the resolution of the model."""
    o, gates = load("physical"), load("resolution_gate")
    g, other = gates["physical"], gates["other"]
    lock = json.loads(Path("configs/physical_lock.json").read_text())
    signals, resolution = lock["signals"], lock["resolution"]
    models = list(resolution)
    pairs = [(s, m) for s in signals for m in models]
    predicted = [(s, m) for s, m in pairs if m in signals[s]["predicted to fail"]]
    rest = [p for p in pairs if p not in predicted]
    held = {i: (o[f"rule {i}"]["held"], o[f"rule {i}"]["cases"]) for i in range(1, 7)}
    met = [i for i in range(1, 7) if o[f"rule {i}"]["met"]]
    one = {p: o[f"{p[0]} {p[1]}"]["gain, steps 1"] for p in pairs}
    recorded = [100 * (1 - one[p][0]) for p in predicted if one[p][2] < 1 and p[0][:5] != "chaos"]
    dense = [1 / one["chaos_fast", m][0] for m in models]
    share = {(s, m): signals[s]["noise share"] / resolution[m] for s, m in pairs}
    extra = [p for p in rest if one[p][2] < 1]
    key = "mean squared error, all steps"
    harm = {p: o[f"{p[0]} {p[1]}"][key][0] for p in pairs}
    strict = [g[f"{s} {m} resolution"][key] for s, m in pairs]
    ordinary = [other[f"{s} {m} resolution"] for s in SETS for m in models]
    kept = sum(g[f"{s} {m} resolution"]["gain, step 1"][2] < 1 for s, m in predicted)
    late = sorted(g[f"tide_fast {m} over Burg, steps 17-64"] for m in models)
    beats = sum(g[f"{s} {m} over the filter alone"][2] < 1 for s, m in predicted)
    burg = [o[f"chaos_fast {m}"]["unfiltered vs Burg"][0] for m in models]
    good = [
        o[f"{s}_{r} {m}"]["method vs Burg"][0]
        for s in ("pulse", "breath")
        for r in ("fast", "slow")
        for m in ("toto-2", "chronos-3")
    ]
    order = o["rank correlation of demand and gain"]
    within = o["resolution and gain within a set"]
    speech = [
        m for m in models if other[f"speech_r16000 {m} resolution"]["gain, step 1"][2] < 0.995
    ]
    checks = {
        "two rules met": met == [2, 6],
        "nothing gained on the ECG": min(one[s, m][0] for s, m in pairs if "heart" in s) > 0.995,
        "extra gains within six times": max(share[p] for p in extra) < 6,
        "tides": 0.25 < late[0] < late[3] < 0.35 < late[4],
        "chaos": all(4.5 < np.log10(v) < 5.5 for v in dense),
        "worst case": max(harm, key=lambda p: harm[p]) == ("tide_fast", "timesfm-2.5"),
        "over Burg on chaos": fixed(np.log10(min(burg))) == "7" and fixed(max(burg) / 1e8) == "4",
        "speech": speech == ["chronos-bolt"],
        "ordinary data below 1.05": all(v[key][2] < 1.05 for v in ordinary),
        "strict gate below 1.05": max(v[2] for v in strict) < 1.05,
        "rule 1 within 5": max(
            1 / share[tuple(k.split(" "))] for k in o["rule 1 missed"]  # type: ignore[index]
        ) < 5,
    }  # fmt: skip
    wrong = [f"claim about the physical signals: {k}" for k, ok in checks.items() if not ok]
    toto = other["tail toto-2"]
    return [
        *wrong,
        rf"({held[2][0]} of {held[2][1]} predicted cases",
        rf"gives {len(pairs)} pairs of a signal and a model. Before any forecast we wrote down the "
        rf"{len(predicted)} pairs",
        rf"In {held[2][0]} of the {held[2][1]} pairs",
        rf"by {span_of(recorded)}\% on the recorded signals",
        rf"in {beats} of the {len(predicted)} predicted pairs, was added",
        rf"(rank correlation {interval(order)} over all {len(pairs)} pairs)",
        rf"a rank correlation of {fixed(o['rank correlation without the resolution'], 2)}",
        rf"In {sum(v is not None and v > 0.8 for v in within.values())} of the {len(within)} sets",
        rf"({fixed(within['ground_slow'], 2)} and {fixed(within['chaos_slow'], 2)})",
        rf"helps in {len(extra)} of the {len(rest)} pairs without",
        rf"steps 2--4 falls in only {held[3][0]} of the {held[3][1]} pairs",
        rf"in the worst case to {fixed(max(harm.values()), 1)} times that",
        *(rf"\emph{{{held[i][0]} of {held[i][1]}, {'met' if i in met else 'not met'}" for i in
          (1, 2, 3, 4, 5)),
        rf"(tides: ratio {interval(o['tide fast vs slow'])})",
        rf"can then be excluded in all {len(pairs)} physical pairs (Figure~\ref{{fig:physical}}b) "
        rf"and in all {len(ordinary)} ordinary ones",
        rf"{kept} of the {held[2][0]} gains at the first step on physical signals remain clear",
        rf"Toto~2.0 still fails on {fixed(toto['failures resolution'][0])}\% of the hard series, "
        rf"against {fixed(toto['failures locked'][0])}\%",
        rf"Toto~2.0 then fails on {fixed(toto['failures resolution'][0])}\% of the nearly "
        rf"deterministic series instead of {fixed(toto['failures locked'][0])}\%",
        rf"at the first step is {span_of(good, 2)} times that of Burg",
    ]  # fmt: skip


def gate_test() -> list[str]:
    """The test of the gate at the resolution on new data."""
    o = load("gate_test")
    sets = json.loads(Path("configs/gate_lock.json").read_text())["sets"]
    rule = {i: o[f"rule {i}"] for i in range(1, 7)}
    old = rule[6]["missed by the gate at 0.3"]
    pairs = [(s, m) for s in sets for m in o["models"] if "all steps, 0.3" in o[f"{s} {m}"]]
    never = [f"{s} {m}" for s, m in pairs if o[f"{s} {m}"]["never open"]]
    if any(k in never for k in rule[1]["missed"]) or [i for i in rule if not rule[i]["met"]] != [3]:
        return ["claim about the gate test"]
    n, rest = len(pairs), len(pairs) - len(never)
    where = [v["typical, step 1, where open"] for v in (o[f"{s} {m}"] for s, m in pairs)
             if "typical, step 1, where open" in v]  # fmt: skip
    bolt = o["breath_fast chronos-bolt"]
    air = [f"air {m}" for m in o["models"]]
    left = [sum(k not in rule[i]["missed"] and k not in air for k in (f"{s} {m}" for s, m in pairs))
            for i in (1, 2)]  # fmt: skip
    below = sum(v[0] < 1 <= v[2] for v in where)
    first = load("resolution_gate")["physical"]
    total = [v["mean squared error, all steps"][0] for k, v in first.items()
             if k.endswith(" resolution") and not k.startswith("chaos")]  # fmt: skip
    total += [o[f"{s} {m}"]["all steps, resolution"][0] for s, m in pairs
              if "_" in s and not s.startswith("chaos")]  # fmt: skip
    same = sum(abs(v - 1) < 0.01 for v in total)
    if any(v[1] > 1 for v in where) or any(k in old for k in air):
        return ["claim about rule 3, or about air quality"]
    return [
        rf"can be ruled out in {rest - len(rule[1]['missed'])} of the {rest} cases on new data",
        rf"There are {n} pairs of data set and model. In {rule[1]['held']} of them an increase of "
        rf"the mean squared error by 5\% can be excluded, against {n - len(old)} with",
        rf"In {len(never)} pairs the new gate never opens",
        rf"Of the other {rest} it holds in {rest - len(rule[1]['missed'])}, against "
        rf"{rest - sum(k not in never for k in old)}",
        rf"Chronos-Bolt on breathing ({interval(bolt['all steps, resolution'])})",
        rf"It did so in {rule[3]['held']} of the {rule[3]['cases']} pairs",
        rf"of {sets['breath_fast']['units']} healthy subjects",
        rf"water levels at {sets['tide_fast']['units']} other stations",
        rf"ground motion at {sets['ground_fast']['units']} stations",
        rf"and {sets['pressure_fast']['units']} have blood pressure",
        rf"second coordinate of {sets['chaos_fast']['units']} of the simulated systems",
        rf"only {sets['air']['windows']} windows of air quality",
        rf"are {left[0]} and {left[1]} of {n - len(air)}",
        rf"on the recorded signals is {min(total):.2f}--{max(total):.2f} times that of the "
        rf"unfiltered model, and in {same} of {len(total)} pairs it changes by less than 1\%",
        rf"In {below} of the other {len(where) - rule[3]['held']} the ratio is below 1",
        *(rf"\emph{{{v['held']} of {v['cases']}, {'met' if v['met'] else 'not met'}"
          for v in (rule[i] for i in (1, 2, 3, 4, 5))),
        rf"\emph{{{len(old)} pairs, met",
    ]  # fmt: skip


def main() -> None:
    text = re.sub(r"\s+", " ", Path(sys.argv[1]).read_text())
    missing = [c for c in claims() if re.sub(r"\s+", " ", c) not in text]
    print(f"{len(claims()) - len(missing)} of {len(claims())} claims found")
    for c in missing:
        print("NOT IN THE TEXT:", c)
    sys.exit(bool(missing))


if __name__ == "__main__":
    main()
