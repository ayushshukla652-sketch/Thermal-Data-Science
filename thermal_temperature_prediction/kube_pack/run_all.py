"""Runs RA-FSF v10 on the 6 data sets as 4 parallel worker processes (one per CPU core); ridge algebra goes to the GPU when present.
   python run_all.py            -> fliess_exp/ra10_fsf.csv (+ err_*.npy)"""
import os, sys, subprocess, glob, time
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "fliess_exp"), exist_ok=True)
JOBS = ["a2", "frontier", "m100", "dc1", "dc2", "kula"]        # longest first
W = int(os.environ.get("WORKERS", "4"))
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
run, t0 = [], time.time()
while JOBS or run:
    run = [(k, p) for k, p in run if p.poll() is None]
    while JOBS and len(run) < W:
        k = JOBS.pop(0)
        run.append((k, subprocess.Popen([sys.executable, "ra10_fsf.py", k], cwd=HERE, env=env)))
        print("started", k, flush=True)
    time.sleep(5)
parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "fliess_exp", "ra10_fsf_*.csv")))]
out = pd.concat(parts, ignore_index=True)
out.to_csv(os.path.join(HERE, "fliess_exp", "ra10_fsf.csv"), index=False)
print(out[["dataset", "scenario", "test_C"]].to_string(), "\nminutes: %.1f" % ((time.time() - t0) / 60))
