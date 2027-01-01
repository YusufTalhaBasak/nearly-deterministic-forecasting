# Data

`experiments/` contains short windows of public data sets and forecasts of them. The simulated series are our own. Please
cite the original sources and follow their terms when you use the windows.

| Windows | Source | Built by |
|---|---|---|
| speech | LibriSpeech dev-clean, https://www.openslr.org/12 (CC BY 4.0) | `speech_data.py`, `real_windows.py` |
| EEG | EEG Motor Movement/Imagery Dataset, PhysioNet, doi:10.13026/C28G6P (ODC-By 1.0) | `eeg_data.py`, `real_windows.py` |
| exchange rates, electricity, traffic, solar power | files of Lai et al. (2018), https://github.com/laiguokun/multivariate-time-series-data | `foundation_confirm.py` |
| NAB | Numenta Anomaly Benchmark, https://github.com/numenta/NAB | `foundation_confirm.py` |
| ETT | Zhou et al. (2021), development only | `foundation_horizon.py` |
| pulse, breathing, ECG | BIDMC PPG and Respiration Dataset, https://physionet.org/content/bidmc/1.0.0/ | `physical_data.py` |
| breathing, ECG, blood pressure (second test) | Fantasia Database, PhysioNet; Iyengar et al. (1996) | `gate_data.py` |
| tides | NOAA CO-OPS, https://api.tidesandcurrents.noaa.gov | `physical_data.py`, `gate_data.py` |
| ground motion | Global Seismographic Network, IU (doi:10.7914/SN/IU) and II (doi:10.7914/SN/II), https://service.earthscope.org | `physical_data.py`, `gate_data.py` |
| pedestrians, air quality, weather, wind power, demand | Monash archive, Godahewa et al. (2021) | `gate_data.py` |
| simulated chaos | systems of the package `dysts`, Gilpin (2021) | `physical_data.py`, `gate_data.py` |

In `experiments/foundation` and `experiments/foundation_more` the speech windows were standardised with 64 samples that follow
the context. `experiments/speech` holds the same windows standardised by the context alone, and their forecasts. All numbers on
speech in the paper come from these (`speech_context_only.py`); `results/confirm*.json` keep the first evaluation.
