export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RA_HOR=672 RA_TAG=H672
cd /c/Projects/ayush.s/m100_next
while tasklist //FI "PID eq 7648" 2>/dev/null | grep -q " 7648 "; do sleep 60; done
for k in kula; do /c/Users/localadmin/miniconda3/envs/paperrep/python.exe -W ignore ra10hc_fsf.py $k >> ra10hc_H672.log 2>&1; /c/Users/localadmin/miniconda3/envs/paperrep/python.exe -W ignore ra29hc_fsf.py $k >> ra29hc_H672.log 2>&1; done
