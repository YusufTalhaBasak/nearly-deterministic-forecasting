# Limited Relative Precision in Time Series Foundation Models

**A Diagnosis on Nearly Deterministic Series**

<!-- names:start -->
[![arXiv](https://img.shields.io/badge/arXiv-2612.44540-b31b1b.svg)](https://arxiv.org/abs/2612.44540)
[![CI](https://github.com/YusufTalhaBasak/nearly-deterministic-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/YusufTalhaBasak/nearly-deterministic-forecasting/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

Yusuf Talha Başak, Yusuf Faruk Güldemir, Yousef Alkhanafseh, Ahmad Burak Ercan ([paper](https://arxiv.org/abs/2612.44540))

<!-- names:end -->
This repository holds the code, the forecasts and the results of the paper, and a small implementation of the method that
works with any forecaster.

A series that is almost completely determined by its past should be the easiest to forecast. The neural forecasters we tested
fail on exactly these series, and a linear filter with three coefficients, fitted to the context, repairs most of the failures
at the first steps without any training.

![A forecast of Chronos-2 with and without the filter, and the share of failures against the noise of the series](docs/figs/intro.png)

*(a) A nearly deterministic series and forecasts by Chronos-2. (b) Share of one-step forecasts that fail, by the noise variance
of the series. (c) The same models with the filter and the gate.*

- [Main results](#main-results)
- [Why the models fail](#why-the-models-fail)
- [Quick start](#quick-start)
- [Using it with your model](#using-it-with-your-model)
- [Limits](#limits)
- [Reproducing the paper](#reproducing-the-paper)
- [New forecasts](#new-forecasts) and [training our networks](#training-our-networks)
- [Contents](#contents), [data](DATA.md), [license](#license)

## Main results

A forecast *fails* if its avoidable error, the squared distance to the best possible forecast, is larger than the noise, which
no method can predict. The table gives the failures at the first step on 2,000 simulated autoregressive (AR) series whose noise
is less than 0.1 % of the signal power.

| Model | Unfiltered | With the filter | Resolution ρ |
|---|---:|---:|---:|
| Toto 2.0 | 59.1 % | **0.9 %** | 0.0005 |
| Chronos-3 | 61.9 % | **1.1 %** | 0.0007 |
| TiRex | 71.1 % | **8.6 %** | 0.0020 |
| TimesFM 2.5 | 72.1 % | **5.2 %** | 0.0016 |
| Moirai 2.0 | 84.7 % | **12.3 %** | 0.02 |
| Chronos-2 | 86.8 % | **8.1 %** | 0.02 |
| Chronos-Bolt | 92.3 % | **20.8 %** | 0.08 |
| Our transformers, trained on AR processes | 23.9 % | **0.1 %** | 0.00004 |
| *Filter alone, without a model* | | *35.4 %* | |
| *Burg's method (1975), order chosen by MDL* | *0.0 %* | | |

Filter with three coefficients and the gate at 0.3; our transformers with two coefficients. The *resolution* is the noise share
below which the typical forecast of a model fails.

- **Size helps little.** From 4 million to 2.5 billion parameters the failures of Toto 2.0 fall from 77 % to 50 %.
- **Attention alone does not explain it.** LSTMs of the same size fail as often as transformers, and mostly on the same series.
- **The resolution carries over to real signals.** Measured once on simulated series, it told in advance where the filter lowers
  the error of the first step on pulse, breathing, tides, ground motion and simulated chaos, in 48 of 49 predicted cases.
- **The filter rarely does harm if it is used only where it is needed.** On new data an increase of the mean squared error by 5 % can
  be excluded in 89 of the 90 cases in which the gate opened.

## Why the models fail

![Relative error of the models against the noise share of the input](docs/figs/scaling.png)

Write *r* for the share of the input power that is noise and *D* for the avoidable error divided by the input power. A forecast
fails exactly if *D* > *r* (shaded). When the noise falls, the error of Burg's method falls with it. The error of a network
hardly does, because it depends on the power of the input. The networks have a **limited relative precision**.

The filter does not make a network more precise. It gives the network an easier input: the residual of a linear prediction, in
which noise is a much larger share of the power (b). The forecast of the series follows by inverting the filter.

```
             ┌─ fit filter, take residual ─► model ─► invert filter ─┐
context x ───┤                                                       ├─► gate, for each step ─► forecast
             └──────────────────────────► model ─────────────────────┘
```

The gate takes the upper path only at steps whose estimated noise share is below a threshold τ:

| Threshold | Use it if | Cost |
|---|---|---|
| τ = 0.3 | the series are known to be nearly deterministic and only the next steps matter | can do harm many steps ahead |
| τ = ρ, the resolution of the model | the series are arbitrary | repairs less: Toto 2.0 fails on 14 % of the hard series instead of 1 % |

![Error with the filter relative to the unfiltered model on physical signals](docs/figs/physical.png)

*Physical signals. (a) The first step: the filter helps where the noise share of the signal is below the resolution of the
model. (b) Mean squared error over 64 steps: with τ = 0.3 (open) it can rise, with τ = ρ (filled) it stays within 1 % of the unfiltered model or falls.*

## Quick start

Python 3.10 or later.

<!-- names:start -->
```bash
git clone https://github.com/YusufTalhaBasak/nearly-deterministic-forecasting.git
cd nearly-deterministic-forecasting
```

<!-- names:end -->
```bash
pip install -e .
python examples/quickstart.py
```

The example needs no download. It takes a stand-in for a neural forecaster, one that knows the best forecast but returns it with an
error of 2 % of the amplitude of its input:

```
without filter: 40.7% of the forecasts fail
with filter:    0.5%
```

## Using it with your model

A forecaster is a function from contexts of shape `(series, samples)` to forecasts of shape `(series, horizon)`. It is called twice and
is not changed. For example, with Chronos-2:

```python
import numpy as np
import torch
from chronos import BaseChronosPipeline  # pip install chronos-forecasting

from nearly_deterministic.filtered import RESOLUTION, filtered_forecast, noise_share

pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cuda")


def chronos2(x: np.ndarray, horizon: int) -> np.ndarray:
    rows = list(torch.tensor(x, dtype=torch.float32))
    q, _ = pipeline.predict_quantiles(
        rows, prediction_length=horizon, quantile_levels=[0.5], cross_learning=False
    )
    return np.stack([v.reshape(horizon).float().cpu().numpy() for v in q])


forecast = filtered_forecast(x, horizon=16, model=chronos2, tau=RESOLUTION["chronos-2"])
```

`noise_share(x)` estimates from the context alone which share of the power cannot be predicted. If it is below the resolution of a
model, the unfiltered forecast of that model is likely to fail. `scripts/foundation_raw.py` contains the calls of all public models
that we tested. For a model that is not in `RESOLUTION`, measure its resolution on simulated series as in Section 5.2 of the paper.

## Limits

- The improvement is limited to the first few steps of highly predictable series.
- For AR processes themselves Burg's method is better: it almost never fails, and the filter does not improve on it.
- On recorded signals the best possible forecast is not known. There we can show only that the filter lowers the error.
- We do not know which part of a network limits its precision.
- The criteria of the tests were fixed in advance, and some were not met. The paper lists all of them.

## Reproducing the paper

```bash
pip install -e ".[dev,torch]"
python -m pytest -q
```

The repository holds the windows, the raw forecasts of all public models and the predictions of our own networks. All
reports, tables and figures can be computed from them on a CPU, in a few minutes:

```bash
bash reproduce.sh
```

The script ends with `check_paper_numbers.py`, which compares 134 statements in the text of the paper with the results.

| Part of the paper | Script | Input |
|---|---|---|
| Failures, resolution, filtered inputs (5.1–5.3) | `paper_numbers.py`, `foundation_more.py` | `experiments/foundation`, `experiments/foundation_more` |
| Repair on simulated series, ordinary data (5.3–5.5) | `foundation_confirm.py --report` | `experiments/foundation` |
| Speech (5.4), all numbers | `speech_context_only.py`, `paper_numbers.py` | `experiments/speech` |
| Size of the models | `scaling_report.py` | `experiments/scaling` |
| Physical signals (5.4) | `physical_report.py` | `experiments/physical` |
| Gate at the resolution of the model (5.5) | `resolution_gate.py`, `gate_test.py` | `experiments/physical`, `experiments/gate` |
| Bayes predictor, our networks (Appendices C, D) | `bayes_report.py`, `paper_numbers.py` | `results/*.npz` |
| Directions of low variance (Appendix E) | `spectral_gain.py`, `foundation_error_parts.py` | trained networks |
| Feedback of past errors (Appendix F) | `feedback_report.py` | `results/*.npz` |
| EEG (Appendix G) | `foundation_report.py` | `experiments/foundation` |
| Tables, figures | `paper_tables.py`, `paper_figures.py` | `results/*.json` |

The docstring of each report states the criteria of its test. They were fixed before the forecasts were computed.
`configs/physical_lock.json` and `configs/gate_lock.json` hold the predictions, the thresholds and the checksums of the
data that were stored at that time.

## New forecasts

The packages of the public models exclude each other, so each needs its own environment. A GPU is recommended.

```bash
pip install chronos-forecasting==3.0.0     # or timesfm[torch]==3.0.2, toto-2==2.0.0, tirex-ts==1.4.2, uni2ts==2.0.0
python scripts/foundation_raw.py --model chronos-2 \
    --contexts experiments/foundation_more/contexts.npz --out raw_chronos-2.npz
```

## Training our networks

```bash
python scripts/train.py --config configs/gpt_eta_L6_d512_long.json --seed 0 --out runs/gpt_eta_L6d512_s0
```

One run takes between half an hour and 15 hours on one GPU. The trained weights are not part of the repository; their
predictions are in `results/`.

| Configuration | Network | Seeds |
|---|---|---|
| `gpt_eta_L6_d512_long` | main model, width 512 | 0–2 |
| `gpt_eta_L6_d128_long`, `gpt_eta_L6_long` | widths 128 and 256 | 0–2 |
| `gpt_eta_L6_d512_120k` | trained twice as long | 0 |
| `gpt_logeta_L6_d512_fp32_long` | scale-free loss, 32 bit | 0 |
| `gpt_eta_L6_d512_tail`, `gpt_logeta_L6_d512_tail` | 15 times more hard series, with either loss | 0–2 |
| `gpt_eta_L6_d1024_lr15_120k` | width 1024 | 0–1 |
| `gpt_eta_L6_d512_linear`, `gpt_eta_L6_d512_lstm` | attention without softmax, LSTM | 0–2 |
| `gpt_eta_L6_d512_refine`, `gpt_eta_L6_d512_refine_ctrl` | feedback of past errors and its control | 0–2 |

## Contents

| Folder | |
|---|---|
| `src/nearly_deterministic` | `filtered.py`: the method for any forecaster. Also AR processes, Burg's method, the Bayes predictor, our networks and their training |
| `examples` | the quick start |
| `scripts` | data, forecasts, reports, tables and figures of the paper |
| `configs` | training runs and the two locks |
| `experiments` | windows and raw forecasts (350 MB); the sources are listed in [DATA.md](DATA.md) |
| `results` | what the paper takes its numbers from |
| `paper/main.tex` | the text, for the comparison with the results |
| `tests` | unit tests |

The scripts of the paper use their own versions of the filter and the gate, `whiten_context` and `run_forward` in `scripts/foundation_horizon.py`
and `gate` and `guard` in `scripts/foundation_confirm.py`. A test checks that `filtered_forecast` agrees with them.

<!-- names:start -->
## Citation

```bibtex
@article{basak2026limited,
  title         = {Limited Relative Precision in Time Series Foundation Models: A Diagnosis on Nearly Deterministic Series},
  author        = {Ba{\c{s}}ak, Yusuf Talha and G{\"u}ldemir, Yusuf Faruk and Alkhanafseh, Yousef and Ercan, Ahmad Burak},
  journal       = {arXiv preprint arXiv:2612.44540},
  year          = {2026}
}
```

<!-- names:end -->
## License

The code is under the [MIT License](LICENSE). It does not cover the text of the paper in `paper/`, or the windows of public data sets in
`experiments/`, which stay under the terms of their sources ([DATA.md](DATA.md)).
