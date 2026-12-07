import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
import sys,argparse,numpy as np
import ra6_fsf as R
FB=R.FB;B=R.B;H=96
X="fliess_exp"
def load(ds):
    if ds=="kula":
        from kula_fsf import KulaData; D=KulaData(r"C:\Projects\ayush.s\prob1.csv")
    else:
        csv,t,vd=FB.DS[ds]
        B.A=argparse.Namespace(file=os.path.join(R.HERE,csv),target=None,drop=[],test_frac=0.2,val_days=vd,cov_mode="past",stride=4,refit_days=14,out="fliess_exp")
        B.A.target=B.resolve_target(B.A.file,t); D=B.Data(B.A)
    D.y=D.y.astype(float); return D
for ds in ("kula","a2","dc1","m100","frontier","dc2"):
    D=load(ds); sc=2
    e=np.load(f"{X}/err_ra6fsf_{ds}_S{sc}.npy"); ts=D.test_idx[:len(e)]
    Y=D.y[ts[:,None]+np.arange(H)]; per=D.y[ts-1][:,None]-Y
    r=lambda a,s,t: float(np.sqrt(np.nanmean(a[:,s:t]**2,1)).mean())*D.sd
    out=[f"{w}: RA {r(e,a,b):.3f} persist {r(per,a,b):.3f}" for w,(a,b) in {"0-15m":(0,1),"0-1h":(0,4),"1-6h":(4,24)}.items()]
    print(ds," | ".join(out),flush=True)
