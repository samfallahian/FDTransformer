"""DRAFT fig6: free-running error, small 3x3x3 vs large 5x5x5 control.

Reads the small (delta_norm_e50_*) and large (large_delta_norm_e50_*) rollout
outputs for 60->20 (n=1000) and 1->79 (n=100), and draws error vs horizon with
bootstrap bands (v1 as published and true persistence for reference) plus the
paired large / small error ratio with its 95% interval. Window 926 (a large-model
divergence) is also shown removed, as a sensitivity check.

To be folded into plot_results.py once the 1->79 n=1000 comparison is reviewed.
Run:  .venv-og-validation/bin/python transformer_smaller_cube/figures/fig6_small_vs_large_draft.py
"""
from pathlib import Path
import numpy as np, pandas as pd, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
R=str(HERE.parent/"rollouts")+"/"
INK,INK2,GRID,AXIS="#191919","#666666","#e7e7e7","#c2c2c2"
BLUE,ORANGE,AQUA="#257de0","#f47230","#00b894"
rng=np.random.default_rng(0); NB=2000
def load(d):
    df=pd.read_csv(R+d+"/per_sequence.csv")
    return df.pivot_table(index=["method","horizon"],columns="sample_index",values="rmse")
def sse(p,m): return (p.loc[m].to_numpy()**2)  # horizons x windows
out={}
for tag in ("ctx60_h20_n1000","ctx1_h79_n100"):
    S,L=load("delta_norm_e50_"+tag),load("large_delta_norm_e50_"+tag)
    assert list(S.columns)==list(L.columns)
    s,l,p=sse(S,"transformer"),sse(L,"transformer"),sse(S,"true_persistence")
    ls,ll=sse(S,"linear"),sse(L,"linear")
    n=s.shape[1]; idx=rng.integers(0,n,(NB,n))
    g=lambda a: np.sqrt(3*a.mean(1))
    def band(a):
        b=np.sqrt(3*a[:,idx].mean(2)); return np.percentile(b,2.5,1),np.percentile(b,97.5,1)
    r=np.sqrt(l[:,idx].sum(2)/s[:,idx].sum(2))
    out[tag]=dict(h=np.arange(1,s.shape[0]+1),small=g(s),large=g(l),pers=g(p),lin_s=g(ls),lin_l=g(ll),
        bs=band(s),bl=band(l),ratio=np.sqrt(l.sum(1)/s.sum(1)),rlo=np.percentile(r,2.5,1),rhi=np.percentile(r,97.5,1))
    if tag.startswith("ctx60"):
        keep=np.array(S.columns)!=926
        out[tag]["excl"]=g(l[:,keep]); out[tag]["ratio_excl"]=np.sqrt(l[:,keep].sum(1)/s[:,keep].sum(1))
    chk=pd.read_csv(R+"large_delta_norm_e50_"+tag+"/per_horizon.csv")["transformer_global_centroid_l2"].to_numpy()
    print(tag,"check vs per_horizon max rel diff",np.abs(out[tag]["large"]/chk-1).max())
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":AXIS,"axes.labelcolor":INK2,
  "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(1,3,figsize=(16,4.8),gridspec_kw=dict(width_ratios=[1,1.35,1]))
SC=1e3
for a,tag,title in ((ax[0],"ctx60_h20_n1000","60 observed → 20 forecast (1,000 windows)"),(ax[1],"ctx1_h79_n100","1 observed → 79 forecast (v1's 100 windows)")):
    d=out[tag]; h=d["h"]; ends=[]
    vp=json.load(open(R+"large_delta_norm_e50_"+tag+"/summary.json"))["v1_per_horizon"]
    y=np.array([e["autoregressive_v1"]["global_centroid_l2"] for e in vp][:len(h)])*SC
    a.plot(h,y,color=INK,lw=1.2,ls="--"); ends.append((y[-1],"v1 as published",INK))
    if "excl" in d:
        a.plot(h,d["excl"]*SC,color=ORANGE,lw=1.4,ls=":"); ends.append((d["excl"][-1]*SC,"Large, without window 926",ORANGE))
    a.plot(h,d["pers"]*SC,color=AQUA,lw=1.6); ends.append((d["pers"][-1]*SC,"True persistence",AQUA))
    for k,b,c,lab in (("small","bs",BLUE,"Small 3×3×3"),("large","bl",ORANGE,"Large 5×5×5 control")):
        a.fill_between(h,d[b][0]*SC,d[b][1]*SC,color=c,alpha=.2,lw=0); a.plot(h,d[k]*SC,color=c,lw=2.2); ends.append((d[k][-1]*SC,lab,c))
    ends.sort(); ymax=a.get_ylim()[1]; gap=ymax*0.065; ys=[]
    for y,lab,c in ends:
        yy=max(y,ys[-1]+gap) if ys else y; ys.append(yy)
        a.annotate("■",(h[-1],yy),xytext=(6,0),textcoords="offset points",color=c,va="center",fontsize=9)
        a.annotate(lab,(h[-1],yy),xytext=(18,0),textcoords="offset points",color=INK,va="center",fontsize=9)
    a.set_xlim(1,h[-1]); a.set_ylim(0,None); a.grid(axis="y",color=GRID,lw=.8); a.set_axisbelow(True)
    a.set_title(title,loc="left",color=INK,fontsize=11); a.set_xlabel("forecast horizon (frames)"); a.set_ylabel("centroid L2 error (×10⁻³ m/s)")
a=ax[2]
for tag,ls,lab in (("ctx60_h20_n1000","-","60 → 20"),("ctx1_h79_n100","--","1 → 79")):
    d=out[tag]; a.fill_between(d["h"],d["rlo"],d["rhi"],color=ORANGE,alpha=.18,lw=0); a.plot(d["h"],d["ratio"],color=ORANGE,lw=2,ls=ls)
    a.annotate(lab,(d["h"][-1],d["ratio"][-1]),xytext=(5,0),textcoords="offset points",color=INK,va="center",fontsize=9)
d=out["ctx60_h20_n1000"]; a.plot(d["h"],d["ratio_excl"],color=ORANGE,lw=1.4,ls=":")
a.text(6.5,0.84,"dotted: 60 → 20 w/o window 926",color=INK,fontsize=8.5,va="bottom")
a.axhline(1,color=INK2,lw=1); a.text(1.5,1.02,"equal",color=INK2,fontsize=9,va="bottom")
a.text(1.15,0.84,"large better ↓",color=INK2,fontsize=9,va="bottom"); a.text(1.5,1.5,"small better ↑",color=INK2,fontsize=9)
a.set_xscale("log"); a.set_xticks([1,2,5,10,20,40,79]); a.set_xticklabels(["1","2","5","10","20","40","79"])
a.set_xlim(1,79); a.set_ylim(0.8,2.45); a.grid(axis="y",color=GRID,lw=.8); a.set_title("Error ratio, large ÷ small (paired 95% CI)",loc="left",color=INK,fontsize=11)
a.set_xlabel("forecast horizon (frames, log scale)"); a.set_ylabel("ratio of L2 errors")
fig.suptitle("Free-running forecast error: small 3×3×3 vs large 5×5×5, identical training and windows",x=0.01,ha="left",color=INK,fontsize=13)
fig.text(0.01,0.005,"Both trained with delta target + normalized inputs, 50 × 4,000 windows on MPS. Bands: bootstrap 95% over windows.",color=INK2,fontsize=8.5)
fig.tight_layout(rect=(0,0.03,0.97,0.95)); fig.savefig(HERE/"fig6_small_vs_large_draft.png",dpi=160)
for tag,d in out.items():
    for i in [0,1,4,9,19,39,59,78]:
        if i<len(d["h"]): print(tag,i+1,"S %.3e L %.3e ratio %.3f [%.3f,%.3f] linS %.3e linL %.3e pers %.3e"%(d["small"][i],d["large"][i],d["ratio"][i],d["rlo"][i],d["rhi"][i],d["lin_s"][i],d["lin_l"][i],d["pers"][i]))
