import os,sys,glob,pickle,numpy as np,pandas as pd
TAG=sys.argv[1] if len(sys.argv)>1 else "ra6"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
HERE=os.path.dirname(os.path.abspath(__file__)); X=os.path.join(HERE,"fliess_exp")
STEM={"a2":"a2_outlet_15min","m100":"m100_racks_15min","frontier":"frontier_15min","dc1":"dc1_inlet_15min","dc2":"dc2_cpu_15min"}
SD={"a2":2.105,"m100":2.817,"frontier":4.448,"dc1":0.546,"dc2":6.534,"kula":1.0}
BASE=["XGBoost","LightGBM","RF","TiDE","TSMixer"]
B={"0-1h":(0,4),"1-6h":(4,24),"6-12h":(24,48),"12-24h":(48,96)}
r=lambda e,a,b: float(np.sqrt(np.nanmean(e[:,a:b]**2,1)).mean())   # mean over days of RMSE in the window
rows=[]
for ds in list(STEM)+["kula"]:
  for sc in (1,2,3):
    E={"RA":np.load(f"{X}/err_{TAG}fsf_{ds}_S{sc}.npy")}
    if ds=="kula":
        E["RSMix"]=np.load(f"{HERE}/../results_kula_rsmix_err/kula_err_{'RSMix-H' if sc==1 else 'RSMix-F' if sc==2 else 'RSMix-F'}_S{sc}.npy")
        E["PPR"]=np.load(f"{X}/err_ppr_kula_S{sc}.npy")
    else:
        E["FSF-0"]=np.load(f"{X}/err_{STEM[ds]}_past_S{sc}_time_path.npy")
        for f in glob.glob(f"{HERE}/bench_{ds}_past_full/cache/S{sc}_*.pkl"):
            q=pickle.load(open(f,"rb"))
            if q["model"] in BASE: E[q["model"]]=np.mean([v["err"] for v in q["seeds"].values()],0)
    n=min(len(v) for v in E.values()); E={k:v[:n] for k,v in E.items()}
    for w,(a,b) in B.items():
        sc_={k:r(v,a,b)*SD[ds] for k,v in E.items()}
        oth={k:v for k,v in sc_.items() if k!="RA"}; bk=min(oth,key=oth.get)
        rows.append(dict(ds=ds,sc=sc,window=w,RA=sc_["RA"],best_other=bk,best=oth[bk],gain_pct=100*(oth[bk]-sc_["RA"])/oth[bk]))
T=pd.DataFrame(rows)
print(T.groupby("window",sort=False).gain_pct.agg(["mean","min","max"]).round(1))
print("\nsettings where RA-FSF is better than the best other, by window:")
print(T.assign(win=T.gain_pct>0).groupby("window",sort=False).win.sum().astype(str)+" of "+str(len(T)//4))
print("\nby dataset (mean gain %):"); print(T.pivot_table(index="ds",columns="window",values="gain_pct").round(1)[list(B)])
T.round(4).to_csv(f"{X}/horizon_split_{TAG}.csv",index=False)
