import os,sys,glob,pickle,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); X=HERE+"/fliess_exp"
STEM={"a2":"a2_outlet_15min","m100":"m100_racks_15min","frontier":"frontier_15min","dc1":"dc1_inlet_15min","dc2":"dc2_cpu_15min"}
SD={"a2":2.105,"m100":2.817,"frontier":4.448,"dc1":0.546,"dc2":6.534}
for ds,sc in [("dc2",3),("frontier",3),("m100",3),("a2",1),("dc2",1),("frontier",2)]:
    E={"v10":np.load(f"{X}/err_ra10fsf_{ds}_S{sc}.npy"),"FSF0":np.load(f"{X}/err_{STEM[ds]}_past_S{sc}_time_path.npy")}
    for f in glob.glob(f"{HERE}/bench_{ds}_past_full/cache/S{sc}_*.pkl"):
        q=pickle.load(open(f,"rb"))
        if q["model"] in ("LightGBM","XGBoost"): E[q["model"]]=np.mean([v["err"] for v in q["seeds"].values()],0)
    n=min(len(v) for v in E.values()); E={k:v[:n] for k,v in E.items()}
    print(f"\n{ds} S{sc} ({n} days)  [N-RMSE: total | level part | shape part | 0-6h | 6-24h]")
    for k,e in E.items():
        lev=e.mean(1,keepdims=True); sh=e-lev
        rm=lambda z:float(np.sqrt(np.nanmean(z**2,1)).mean())/SD[ds]
        print(f"  {k:9s} {rm(e):.4f} | {rm(np.repeat(lev,96,1)):.4f} | {rm(sh):.4f} | {rm(e[:,:24]):.4f} | {rm(e[:,24:]):.4f}")
    if "LightGBM" in E:
        a=np.sqrt(np.nanmean(E["v10"]**2,1)); b=np.sqrt(np.nanmean(E["LightGBM"]**2,1))
        d=(a-b)/SD[ds]; print(f"  days LightGBM better: {(b<a).mean():.2f}; gap concentrated: top-10% days carry {np.sort(d)[::-1][:max(1,n//10)].sum()/max(d.sum(),1e-9):.2f} of the total gap" )
