# RA-FSF family (v1-v10), 7 Dec 2026

Single, non-ensemble refinement of LS-FSF: a multi-output ridge on inputs measured relative to the recent level that
predicts the daily level change and the 96-step FSF shape residual; recency weights; validation-only selection on rolling
7-day blocks with a gate against plain FSF-0; v8+ adds an initial-condition anchor for the first hours; v10 adds a 48-h raw lookback.
All results past data only; settings chosen on validation, test scored once. Metric: N-RMSE (mean daily RMSE / dataset sigma).

- `code/`: one file per version (`ra_fsf.py` = v1, `ra2_fsf.py` ... `ra10_fsf.py`), `hist_fsf.py` (history-length sweep copy of v10),
  `rank_table.py` (rank vs all models), `horizon_split.py`, `dm_ra.py` (Diebold-Mariano, Holm), `ra_report_data.py`.
- `tables/`: per-version result tables (`ra<N>_fsf.csv`), accuracy / N-RMSE table, horizon split, significance table.
- No version is first in most settings; v10 has the lowest mean N-RMSE over 18 settings (0.2820), see the report.
- History-length sweep of v10 (`tables/hist_sweep_table.csv`, N-RMSE with only the last 30 / 90 / 365 days or all history): mean 0.2953 / 0.2845 / 0.2821 / 0.2820.
- v11 (7 Dec): v10 + piecewise-linear (hinge) nonlinear option for the level/shape ridge heads. The validation gate chose it in 0 of 18 settings, so v11 = v10 exactly (`tables/ra11_fsf.csv`). `diag_lgb_gap.py`: LightGBM's lead on DC2 S3 / Frontier S3 is in the daily level and comes from a few days (top 10 % of days carry 78 % / 98 % of the gap).
- v12 (8 Dec): v10 + Huber (outlier-robust) ridge option. Gate chose it in 0 of 18 settings; mean N-RMSE 0.2822 (v10 0.2820): Kula S3 0.1114 (v10 0.1118), M100 S2/S3 slightly worse from a changed near-tie choice. `tables/ra12_fsf.csv`.
- v13 (8 Dec): v10 + pooled prior for the next-day level change learned from the other data sets (only rows that ended before the target test start). Gate chose it in 0 of 18 settings, v13 = v10 exactly (`tables/ra13_fsf.csv`).
- 48-h horizon (8 Dec, `code/ra10h_fsf.py`, `tables/ra10hH192_fsf.csv`): v10 at 192 steps vs FSF-0 at the same horizon (other models not retrained at 48 h). Mean gain vs FSF-0 over 3 scenarios: Kula +9.1 %, A2 +4.6 %, DC2 +0.6 %, Frontier +0.1 %, M100 -0.2 %, DC1 -0.6 %.
- 7-day horizon (`tables/ra10hH672_fsf.csv`, `tables/horizon_table.csv`): v10 vs FSF-0 at 672 steps; mean gain A2 +7.3 %, DC2 +2.9 %, Frontier +1.6 %, Kula +0.4 %, DC1 +0.2 %, M100 -0.7 %. Other models not retrained at these horizons.
- v14 (8 Dec): v10 + analog-days residual correction (K=40 most similar past days, same time of day, shrink 0.5), selectable by validation. 17 of 18 settings identical to v10; M100 S1-S3 chose the analog option on the shape head and were ~1 % WORSE on test (validation over-selects). `tables/ra14_fsf.csv`.
- v15 (8 Dec): v14 with 15 analog days instead of 40. 15 of 18 settings identical to v10; M100 S1-S3 again chose the analog option and were 1.4-1.7 % worse on test. `tables/ra15_fsf.csv`. (One of its streams was cut by a console window-close event and was rerun for Frontier and M100.)
- v16 (8 Dec): v15 with a stricter rule for the analog option (>=75 % of validation blocks and >=3 % gain). Identical to v15: M100 still selects it (validation gain is large) and is 1.4-1.7 % worse on test, so validation and test disagree on M100 (shift), a gate cannot fix this. `tables/ra16_fsf.csv`.
- v42 (15 Dec): v41 + error-feedback inputs: how far FSF's own (out-of-sample) forecast of the daily mean level missed on each of the last 3 days (yesterday's miss and the 3-day mean miss), known at the issue time. No earlier version had them. Mean N-RMSE 0.2806 = v38/v41 (0.2806): 12 of 18 settings change by less than 0.05 %; Kula S1/S2 improve 0.4-0.5 % (0.1160 / 0.1151, rank 1 vs best known in S1 and S3), DC2 S3 is 0.6 % worse (0.6640 vs 0.6600), A2 S3 +0.14 %. Rank 1 in 3 of 18, same as before. Conclusion: day-to-day persistence of the level error carries no usable extra signal; the plateau stays. `code/gen42.py`, `code/ra42_fsf.py`, `tables/ra42_fsf.csv`, `tables/sig_ra42.csv`.

## 22 Dec 2026 update (no new model version)
- Error-feedback inputs added to RA-FSF: mean N-RMSE 0.2806 -> 0.2806 (no gain). Online model selection from saved errors: within about +-1% of RA-FSF alone. RA-FSF has plateaued on its current inputs.
- Marconi 100 with one year of training (`code/ra42y_fsf.py`, `tables/ra42yf50_fsf.csv`, `ra42yf30_fsf.csv`).
- RA-FSF + neural network (stacking, walk-forward): no gain in 6 of 7 datasets (`code/ra_nn_hybrid.py`, `tables/ra_nn_hybrid.csv`).
- `gpu_benchmark/`: one-script CPU-vs-GPU benchmark (ridge, ANN, TiDE, XGBoost) with 11 correctness tests and a PDF report. H100 numbers are projections; the RTX 5080 was shared with other workloads. Run: `python gpu_justification.py --gpu`.
- Weekly report 15-22 Dec 2026: `Weekly_Report_2026-12-22_Ayush.pdf`.

## 22 Dec 2026 (evening): grid study, GPU reasoning, notebooks
Author: Ayush Shukla · 2026-12-22 18:42 IST
- `notebooks/grid_geomean.ipynb`: grid study (ANN / ResMLP, 48 settings x 3 datasets) chosen by geometric mean of RMSE vs persistence on validation; winner ANN 1024x3, test geomean 0.928.
- `notebooks/fsf_rsmix_nn.ipynb`: FSF, RA-FSF v38, RSMix-H, RSMix-CPL, ANN, ResMLP on one data pipeline (A2, M100, Frontier).
- `code/grid_geomean.py`, `code/parallel_grid.py` (several datasets/settings at once on one GPU), `code/selftest_gpu.py` (self-generated synthetic test data).
- `gpu_benchmark/GPU_reasoning_report.pdf`, `gpu_benchmark/GPU_requirement.pdf`; tables in `tables/grid_study/`.
