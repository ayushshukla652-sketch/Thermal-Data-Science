# RA-FSF v10 on 4 CPU cores + 1 H100
Build: `docker build -t YOUR_REGISTRY/ra-fsf:v10 . && docker push YOUR_REGISTRY/ra-fsf:v10`; edit image in job.yaml; `kubectl apply -f job.yaml`;
logs: `kubectl logs -f job/ra-fsf-v10`; results: fliess_exp/ra10_fsf.csv (test_C = RMSE in deg C) and err_*.npy.
Local check (no GPU): `USE_GPU=0 python ra10_fsf.py dc1`.
Honest note: RA-FSF is closed-form ridge, mostly feature building in numpy (CPU). The H100 only takes the Gram-matrix and
solve steps (gpu_shim.py), so expect a modest speed-up; the 4 cores are what limit run time. Past-data-only protocol unchanged.
Data files are not in git: copy the five *_15min.csv files here and prob1.csv into data/ before docker build.
