# Thermal Temperature Prediction (state 28 Nov 2026)

Forecast data-centre temperature for the next 24 hours, every 15 minutes, at midnight, so cooling can be planned
a day ahead. All headline results use **past data only** (nothing measured on the forecast day).

Datasets: Marconi A2 and Marconi100 (CINECA), Frontier (ORNL), Melbourne DC1 and DC2, Kula et al.
Protocol (same for every model): 100 Optuna trials + 12-point sweep, 14 validation days, settings chosen on
validation only, test days scored once, refit every 14 days. Metric: mean of daily RMSEs (°C).

## Our models
- **FSF / FSF-0**: Fliess-signature forecaster, a closed-form physics-derived model (about 40–140 parameters, CPU, seconds). FSF-0 uses the time path only.
- **RSMix-CPL**: a mixture of simple forecasters plus a physics expert and a change detector.
- **FSF-Obs** (new, 28 Nov): FSF-0 plus a tree model that learns FSF-0's error from its own recent errors (a learned observer).
- **FSF-GB** (new, 28 Nov): a tree model that predicts the temperature with FSF-0's forecast as an input.

## Results, past data only (°C, lower is better)

| Dataset | Scenario | Best before 28 Nov | FSF-Obs | FSF-GB |
|---|---|---|---|---|
| Marconi A2 | S1 | RSMix-CPL 1.065 | 1.114 | 1.081 |
| Marconi A2 | S2 | RF 1.068 | 1.104 | 1.070 |
| Marconi A2 | S3 | RSMix-CPL 1.087 | 1.117 | **1.068** |
| Marconi100 | S1 | FSF-0 0.571 | 0.582 | 0.590 |
| Marconi100 | S2 | FSF-0 0.575 | 0.585 | 0.595 |
| Marconi100 | S3 | TiDE 0.568 | 0.563 | **0.561** |
| Frontier | S1 | FSF-0 2.265 | 2.264 | 2.293 |
| Frontier | S2 | LightGBM 2.279 | 2.324 | 2.327 |
| Frontier | S3 | LightGBM 2.253 | 2.342 | 2.329 |
| Melbourne DC1 | S1 | FSF-0 0.1369 | 0.1376 | **0.1356** |
| Melbourne DC1 | S2 | FSF 0.1365 | 0.1406 | **0.1362** |
| Melbourne DC1 | S3 | FSF 0.1380 | 0.1412 | **0.1374** |
| Melbourne DC2 | S1 | FSF-0 0.661 | 0.656 | 0.658 |
| Melbourne DC2 | S2 | FSF-0 0.658 | 0.663 | 0.661 |
| Melbourne DC2 | S3 | LightGBM 0.622 | 0.657 | 0.662 |

- Before 28 Nov, our models (FSF-0, FSF, RSMix-CPL) were first in 10 of 15 settings.
- FSF-GB is first in 5 of 15 settings, but its margins are small (0.2–2%) and no significance test has been run yet. It is worse than FSF-0 on Marconi100 S1–S2 and Frontier S1.
- It is a promising extension, not a model that is best everywhere.

Full table for every model: `results/final/master_R.csv`. Coverage (128 of 135 runs done): `results/final/coverage.txt`.

## Layout
| Folder | Contents |
|---|---|
| `code/` | `fsf_obs.py` (FSF-Obs / FSF-GB), `fliess_forecaster.py` + `fsf_bench.py` (FSF), `rsmix_final.py` (RSMix), `benchmark_all.py` (baselines and protocol), whole-year, significance and ensemble scripts |
| `results/final/` | Master table for past data only, coverage, ensembles |
| `results/fsf_experiments/` | FSF ablations, variants and FSF-Obs / FSF-GB results |
| `results/paper_tables/` | Tables behind the paper draft |
| `CODE_MAP.md` | Which script produces which result |

Data files are not stored here. The scripts expect the 15-minute CSVs (`a2_outlet_15min.csv`, `m100_racks_15min.csv`, `frontier_15min.csv`, `dc1_inlet_15min.csv`, `dc2_cpu_15min.csv`) next to the code.

Still running or missing: Kula TiDE S2–S3 and TSMixer S3, DC1 TiDE S1, and the Marconi100 whole-year test.
