# Data-Centre Temperature Forecasting (24 hours ahead)

Author: **Ayush Shukla** · last updated 2026-12-22 · © all rights reserved (see `LICENSE`)

> **Best model: RA-FSF v38** (our latest). It is best on A2, Marconi 100 and Frontier: 0.870 of persistence's error (geometric mean). The next best are RSMix-H and RSMix-CPL (0.894), then ANN (0.938) and plain FSF (0.953).
> Code: `thermal_temperature_prediction/ra_fsf/code/ra38_fsf.py` · all models in one notebook: `thermal_temperature_prediction/ra_fsf/notebooks/fsf_rsmix_nn.ipynb` · full ranking: [Which model is best?](#which-model-is-best-short-answer)
>
> **FSF and RA-FSF are both our own models.** FSF (Fliess-signature forecaster) is the base method (0.953). RA-FSF is FSF improved: it uses FSF as its shape head and adds a level part refitted every day plus rolling selection.
>
> Older models in this README (TiDE, TSMixer, XGBoost, RSMix) are kept for comparison. RA-FSF replaces RSMix as our main forecaster.

Forecast the temperature of a data centre cooling system for the next 24 hours (15-minute steps on the
Kula data, 10-minute steps on the Melbourne data). The project has four parts:

1. **Replication** of Kula et al. (2025) on its own public data: TiDE, TSMixer, XGBoost, three scenarios,
   Optuna tuning, daily retraining over 53 test days.
2. **New data centres**: the same protocol on two University of Melbourne research-cloud datasets
   (Ilager et al., 2023), with Random Forest and AutoARIMA added.
3. **RSMix**, our own forecaster: a small equal-weight team of linear "pattern" forecasters, a
   "repeat yesterday" forecaster and a physics-based relaxation forecaster, with variants H and F.
4. **RA-FSF**, our latest and best forecaster (v38): Fliess-signature shape head + daily-refitted relative level head,
   chosen on rolling past blocks (past data only). See [Latest models](#latest-models-ra-fsf-relative-adaptive-fliess-signature-forecaster).

The slides in `docs/forecasting_results_FINAL.pptx` summarise everything for a non-technical audience.

## Repository layout

| Folder | What is in it |
|---|---|
| `paper_replication/` | Tuning with 7- and 14-day validation, exact re-run of the best settings, and two small experiments (`simple_check.py`, `novel_hybrid_kula.py`) on Kula's data |
| `new_data_centres/` | Analysis of the Melbourne results (tables, figures, test of the paper's claims) and a results viewer |
| `rsmix/` | RSMix model and experiment pipeline, speed benchmark, and `make_long_helper.py` (adds a 10- or 14-day look-back helper) |
| `experiments/` | `standalone_forecaster.py` (ridge model that runs on the raw Kula file and saves predictions and timing) and `hybrid_tide_tsm_xgb.py` (combines saved forecasts) |
| `docs/` | Final results deck, RSMix executive deck, RSMix technical report |
| `reported_results/` | Small result tables, selected settings and figures behind the slides |
| `thermal_temperature_prediction/ra_fsf/` | **RA-FSF (latest, best model)**: code, notebooks, tables, GPU reports, weekly reports |
| `data/` | Where the data goes (not stored in Git, see `data/README.md`) |

## Key results (test N-RMSE, lower is better)

**Kula's data, 53 test days**

| | S1 | S2 | S3 |
|---|---|---|---|
| Paper, best model | 0.132 | 0.132 | 0.127 |
| Our tuned TiDE / TSMixer / XGBoost, best | 0.1014 | 0.1037 | 0.1064 |
| RSMix-H | 0.1085 | 0.1107 | 0.1090 |
| RA-FSF v38 (latest; past data only) | 0.1167 | 0.1160 | 0.1124 |
| RLinear (plain linear model) | 0.1207 | 0.1207 | 0.1219 |
| Same as yesterday | 0.1757 | 0.1757 | 0.1757 |

Note: the tuned TiDE / TSMixer / XGBoost numbers used tomorrow's measured drivers. With past data only, as RA-FSF uses, they score 0.124–0.139.

Our tuned models are 21.8% below the paper on average (0.1084 against 0.1387) and reproduced exactly (0.00%)
when re-run from the saved settings. RSMix-H is 14-18% below the paper, 2.5-7% above our best tuned models,
and a second full run reproduced every number exactly.

**Melbourne data centres** (lowest N-RMSE of the five methods, our scoring)

| | S1 | S2 | S3 |
|---|---|---|---|
| Data centre 1 (inlet air) | 0.1275 | 0.1273 | 0.1259 |
| Data centre 2 (CPU) | 0.2002 | 0.2014 | 0.2003 |

## Latest models: RA-FSF (relative-adaptive Fliess-signature forecaster)

Author: Ayush Shukla · updated 2026-12-22 · see `LICENSE` (all rights reserved).

RA-FSF is our latest model. It uses an FSF shape head, plus a level head refitted every day on inputs relative to the recent level, and selects its settings on rolling 7-day blocks using past data only.
Code: `thermal_temperature_prediction/ra_fsf/code/` · tables: `thermal_temperature_prediction/ra_fsf/tables/` · notebook: `thermal_temperature_prediction/ra_fsf/notebooks/fsf_rsmix_nn.ipynb`.

**Test RMSE (°C), scenario S1 / S2 / S3, 24 h ahead, past data only**

| Dataset | v38 (adopted) | v41 (+FSF level inputs) | v42 (+error feedback) |
|---|---|---|---|
| A2 | 1.068 / 1.071 / 1.067 | 1.068 / 1.070 / 1.068 | 1.068 / 1.070 / 1.069 |
| Marconi 100 | 0.572 / 0.576 / 0.570 | 0.572 / 0.576 / 0.570 | 0.572 / 0.576 / 0.570 |
| Frontier | 2.268 / 2.288 / 2.280 | 2.268 / 2.289 / 2.280 | 2.268 / 2.288 / 2.279 |
| Kula | 0.117 / 0.116 / 0.112 | 0.117 / 0.116 / 0.112 | 0.116 / 0.115 / 0.112 |
| DC1 | 0.131 / 0.133 / 0.136 | 0.131 / 0.133 / 0.136 | 0.131 / 0.133 / 0.136 |
| DC2 | 0.659 / 0.657 / 0.660 | 0.659 / 0.657 / 0.660 | 0.659 / 0.657 / 0.664 |

The mean N-RMSE over the 18 settings is 0.2806 for all three versions. v41 and v42 gave no gain, so v38 stays the adopted model (`tables/ra38_fsf.csv`, `ra41_fsf.csv`, `ra42_fsf.csv`).

### Which model is best? (short answer)

**RA-FSF v38 is our best and adopted model.** Use it.

| Rank | Model | Geometric mean vs persistence (lower is better) | Best on |
|---|---|---|---|
| 1 | **RA-FSF v38** (latest) | **0.870** | A2, Marconi 100, Frontier (all three) |
| 2 | RSMix-H | 0.894 | — |
| 2 | RSMix-CPL | 0.894 | — |
| 4 | ANN (best grid setting: width 1024, depth 3) | 0.938 | — |
| 5 | FSF (plain) | 0.953 | — |
| 6 | ResMLP | 0.958 | — |
| — | Persistence (same as yesterday) | 1.000 | baseline |

**Test RMSE (°C), same data pipeline for every model** (`notebooks/fsf_rsmix_nn.ipynb`, 22 Dec 2026)

| Model | A2 | Marconi 100 | Frontier |
|---|---|---|---|
| Persistence | 1.133 | 0.572 | 3.166 |
| FSF | 1.119 | 0.650 | 2.446 |
| **RA-FSF v38** | **1.060** | **0.537** | **2.374** |
| RSMix-H | 1.078 | 0.543 | 2.509 |
| RSMix-CPL | 1.071 | 0.549 | 2.494 |
| ANN | 1.216 | 0.554 | 2.511 |
| ResMLP | 1.142 | 0.616 | 2.569 |

Notes, to avoid confusion:
- **v41 and v42 are not better than v38** (same mean N-RMSE, 0.2806), so v38 stays the adopted version.
- **The two tables use different test periods.** RA-FSF's numbers in the notebook (above) differ slightly from the benchmark table further up (for example Frontier 2.374 vs 2.268). Compare models within one table only.
- **RA-FSF refits every day.** It refits its level part every test day and re-chooses its settings every 14 days, using past data only. The other models are fitted once before the test.
- **Neural networks were run with one seed each.** Differences of a few percent between them are within run-to-run variation.


### Probabilistic forecasts (P10 / P50 / P90, 80 % band)

**Best: PRA-FSF.** It uses the RSMix 80 % band, shifted so its centre is the RA-FSF forecast. Nothing is tuned on the test.
Notebook section 9 (`notebooks/fsf_rsmix_nn.ipynb`); results in `tables/six_models/prob_results.csv`, fan chart in `tables/six_models/prob_fan.png`.

| Method | Coverage A2 / M100 / Frontier (target 0.80) | Pinball loss vs baseline (lower is better) | Winkler score vs baseline |
|---|---|---|---|
| Baseline (persistence + its error quantiles) | 0.88 / 0.59 / 0.73 | 1.000 | 1.000 |
| RSMix-CPL raw | 0.81 / 0.81 / 0.75 | 0.831 | 0.773 |
| **PRA-FSF** | 0.82 / 0.81 / 0.77 | **0.816** | **0.766** |
| PRA-FSF + adaptive conformal (guaranteed 80 %) | 0.81 / 0.80 / 0.80 | 0.857 | 0.841 |

Use PRA-FSF + ACI where 80 % coverage must hold (Frontier); it gives wider bands. RSMix uses one seed, so differences of 1–2 % are within noise.

**Other material (22 Dec 2026):**
- Geometric-mean grid study: `notebooks/grid_geomean.ipynb`
- GPU reasoning report and one-page GPU requirement: `gpu_benchmark/`
- Weekly report: `thermal_temperature_prediction/ra_fsf/Weekly_Report_2026-12-22_Ayush.pdf`

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
A CUDA GPU is strongly recommended for TiDE, TSMixer and RSMix.

## Running (the commands we used)

The scripts were written to run from one working folder that holds the data and the shared pipeline
file. Copy the script you want to run into that folder (or copy `cuda_opt_code_val.py` next to it).

```
python reproduce_kula_best.py                                   # exact re-run of the saved best settings
python paper_data2_analysis.py --out results_refined --dest paper2_analysis_refined
python rsmix_final.py prob1.csv --protocol kula --seeds 0 1 2 3 4
python run_all_final.py                                         # the full RSMix pipeline (about 1 hour on 24 cores)
python compute_benchmark.py --tuned_dir results_cuda_val14_100trials   # speed test: run it alone on a quiet PC
python standalone_forecaster.py                                 # raw file in, predictions, accuracy and timing out
python hybrid_tide_tsm_xgb.py                                   # needs the saved forecasts of the tuned models
python make_long_helper.py                                      # writes rsmix_long.py (scenarios 4 and 5)
```
Every script lists its options in the header comment at the top of the file.

## Not in this repository yet

Two files were not available when the repository was assembled. Copy them in from the working folder:

- `cuda_opt_code_val.py` into `paper_replication/` (the shared pipeline used by `reproduce_kula_best.py`,
  `simple_check.py`, `novel_hybrid_kula.py` and `cuda_opt_multival.py`)
- `dc_temperature_forecast3.py` into `new_data_centres/` (the pipeline that produced the Melbourne results)

## Status and limitations

- One run per result for the tuned TiDE / TSMixer / XGBoost models.
- The Kula data was retrained daily, the Melbourne data weekly.
- Random Forest and AutoARIMA on the Melbourne data come from the first (standard-training) run.
- RSMix and our tuned models are scored slightly differently on the Melbourne data (RSMix removes glitch
  readings, ours does not), so gaps under about 2% there are not reliable.
- The RSMix speed benchmark is still being run. RSMix updates yesterday's model each day while the tuned models
  are refitted from scratch, so earlier timing figures are not like-for-like and are not reported here.
- The final RSMix design (variant H) was chosen after seeing test results. The next step is a shadow pilot on
  NPCI data.
- `simple_check.py`, `novel_hybrid_kula.py`, `standalone_forecaster.py` and `hybrid_tide_tsm_xgb.py` have been
  tested only on stand-in data; results on the real data are pending.

## References

1. Kula et al. (2025). Modelling the Temperature of a Data Centre Cooling System Using Machine Learning Methods. *Energies* 18, 2581.
2. Ilager, Toosi, Jha, Brandic, Buyya (2023). A Data-driven Analysis of a Cloud Data Center: Statistical Characterization of Workload, Energy and Temperature. *Proc. 16th IEEE/ACM UCC 2023*. Dataset: https://zenodo.org/records/10069402
3. Bernstein (1929). Sur les fonctions absolument monotones. *Acta Mathematica* 52, 1-66.
4. Ni et al. (2024). Mixture-of-Linear-Experts for long-term time series forecasting. *AISTATS*.
