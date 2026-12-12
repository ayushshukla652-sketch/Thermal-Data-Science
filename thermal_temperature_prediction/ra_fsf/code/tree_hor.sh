export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd /c/Projects/ayush.s/m100_next
for T in 192 672; do for M in XGBoost RF; do for k in dc2 dc1 frontier a2 m100; do RA_HOR=$T /c/Users/localadmin/miniconda3/envs/paperrep/python.exe -W ignore tree_hor.py $M $k >> tree_hor.log 2>&1; done; done; done
