export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd /c/Projects/ayush.s/m100_next
for k in kula dc2 frontier dc1 a2 m100; do /c/Users/localadmin/miniconda3/envs/paperrep/python.exe -W ignore ra38_fsf.py $k >> ra38_a.log 2>&1; done
