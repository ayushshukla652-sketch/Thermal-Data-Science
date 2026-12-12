export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd /c/Projects/ayush.s/m100_next
while tasklist //FI "PID eq 31424" 2>/dev/null | grep -q " 31424 "; do sleep 60; done
for k in a2 m100; do /c/Users/localadmin/miniconda3/envs/paperrep/python.exe -W ignore ra34_fsf.py $k >> ra34_b.log 2>&1; done
