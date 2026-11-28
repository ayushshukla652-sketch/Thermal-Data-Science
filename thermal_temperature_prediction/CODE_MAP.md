# Code map: which code produces which output (21 Nov 2026)

All code is in `c:\Projects\ayush.s\m100_next`.

- **Rule 1.** No number in the deck or the paper is typed by hand. Each is read from a result file written by the scripts below.
- **Rule 2.** Model settings are chosen on validation days only. Test days are scored once.

## 1. Data
| What | Script | Output |
|---|---|---|
| Marconi A2 rack outlet temperature, 15-min, 2019 | `build_a2_csv.py` | `a2_outlet_15min.csv` |
| Marconi100 rack inlet temperature, 15-min, 2020–22 | (earlier, from the M100 ExaData tar files) | `m100_racks_15min.csv` |
| Frontier (ORNL) coolant return | `build_frontier.py` | `frontier_15min.csv` |

## 2. Models
| Model | Code | Notes |
|---|---|---|
| FSF (ours) | `fliess_forecaster.py` | Closed-form ridge on path-signature × state features |
| RSMix-H, RSMix-CPL (ours) | `rsmix_final.py` | Mixture of experts with a physics expert and a change detector |
| LightGBM, XGBoost, RF, TiDE, TSMixer, DLinear, AR, AutoARIMA | `benchmark_all.py` | The same tuning budget for every model |

## 3. Experiments → result files
| Experiment | Script | Result files | Guarantees |
|---|---|---|---|
| Standard benchmark (Kula protocol, last 20% of each record) | `benchmark_all.py`, `fsf_bench.py` | `bench_*/cache/*.pkl`, `bench_fsf_*` | 100 Optuna trials + sweep on validation only; 3 seeds; refit every 14 days |
| Realistic re-runs (past data only) | `benchmark_all.py --cov_mode past` | `bench_*_past/` | No forecast-day inputs |
| Significance tests | `make_paper.py`, `realistic_dm.py` | `paper/tables/table_dm_*.csv` | Diebold–Mariano, Newey–West variance, Holm correction |
| **Whole-year walk-forward (new, 21 Nov)** | `wholeyear.py`, `wholeyear_report.py` | `wholeyear_<ds>_<mode>/cache/`, `paper/tables/table_wholeyear_*` | See the box below |
| **Planned-inlet fairness check (new)** | `planned_baselines.py` | `fliess_exp/planned_baselines_a2.csv` | Tree models get exactly FSF-planned's information |
| ES-FSF, a negative result | `es_fsf.py` | `fliess_exp/es_fsf_*.csv` | Settings chosen on validation only |
| Adaptive FSF, a negative result | `afsf.py` | `fliess_exp/afsf_*.csv` | Forgetting factor chosen on validation only |
| FSF+, being tested | `fsf_plus.py` | `fliess_exp/fsf_plus_*.csv` | Variant chosen on validation only |
| FSF-led online ensemble | `wy_blend.py` | `fliess_exp/wy_blend_*.csv` | Weights use only past days' errors |
| Racks, Frontier, Kula data | `rack_fsf.py`, `run_frontier.py`, `kula_fsf.py` | `a2_racks/results/`, `fliess_exp/frontier/`, `fliess_exp/kula_fsf.csv` | FSF against simple references |

**Whole-year walk-forward: how it stays honest**
- Every day from 1 Mar 2019 (A2, 305 days) or 1 Sep 2020 (M100, 636 days) is forecast at midnight, using only data before that day.
- Models are refitted every 28 days.
- Data scaling uses only data from before the test period.
- Each model's settings come from the standard benchmark. Those settings were tuned on days that now lie inside the test period, so every score is also reported **without** those days. The ranking does not change.

## 4. Outputs you see
| Output | Built by | Reads |
|---|---|---|
| Paper `paper/main.tex` | `make_paper.py` (numbers, tables, figures) + `wholeyear_report.py` | All result files above; `[pending]` marks anything missing |
| 6-slide deck `paper/Thermal_Forecasting_Review_2026-11-23_6slides_final.pptx` | `make_review_deck.py --short`, via `update_previews.py` | `paper/numbers.tex`, `paper/tables/*.csv`, `fliess_exp/*`, `a2_racks/results`, `compute_cost/*` |
| Deck previews `paper/preview_6slides/*.png` | `update_previews.py` | The deck |
| Deck pictures `paper/figures/deck/*.png` | `make_deck_visuals.py` | `a2_outlet_15min.csv` + the whole-year forecasts |
| 19-slide backup deck `..._v2.pptx` | `make_review_deck.py` | Same as the 6-slide deck |
| Night log `NIGHT_LOG.md` | Written at each check-in | — |

## 4b. Information settings (correction of 22 Nov, see AUDIT_CLAIMS.md)
| Tag | Meaning | Code |
|---|---|---|
| [M] | Tomorrow's measured drivers given (an upper bound) | `cov_mode future` in benchmark_all/rsmix_final; `lag=0` in FSF; `--cov-mode future` in the September Darts scripts |
| [P] | Only tomorrow's planned inlet set-point (the measured inlet stands in for it) | FSF `variant="planned"`, `planned_baselines.py` |
| [R] | Past data + calendar only | `cov_mode past`, FSF-0 (`variant="time_path"`), `es_fsf.py`, `wholeyear_*_past` |

Kula et al. never state that measured forecast-day values were given. [M] was our choice. Comparisons with their published errors are made only in [R].

## 5. Known limits (also stated in the paper)
- **A2 standard results** use tomorrow's measured inputs (the published protocol). Without them, every model is close to holding the last value.
- **Marconi100:** FSF's lead is small and not statistically significant.
- **Whole-year test:** one seed; the deep models start with little data. The Marconi100 whole-year run covers CPU models only.
- **`realistic_dm.py`** picks "our best model" by its test error before testing it, which slightly favours us. Even so, none of our leads is significant, so the conclusion stands.
