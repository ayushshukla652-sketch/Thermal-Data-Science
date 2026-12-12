export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd /c/Projects/ayush.s/m100_next
for k in kula dc1 dc2 frontier a2 m100; do /c/Users/localadmin/miniconda3/envs/paperrep/python.exe -W ignore ra35_fsf.py $k >> ra35_a.log 2>&1; done
