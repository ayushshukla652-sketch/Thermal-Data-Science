export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd /c/Projects/ayush.s/m100_next
for T in 672 192; do for k in dc2 kula dc1 frontier a2 m100; do RA_HOR=$T RA_TAG=H$T /c/Users/localadmin/miniconda3/envs/paperrep/python.exe -W ignore ra38hc_fsf.py $k >> ra38hc_H$T.log 2>&1; done; done
