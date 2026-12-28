"""Analytic diagrams only. No checkpoint experiments."""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.2,"pdf.fonttype":42,"figure.dpi":150})
out=Path(__file__).parent
blue="#225b88"; red="#c75a45"; green="#34866c"; gray="#646b73"
def save(fig,name):
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    fig.savefig(out/(name+".png"),dpi=225,bbox_inches="tight")
    plt.close(fig)
# Peak scaling and exact box-noise rate
fig,ax=plt.subplots(1,2,figsize=(9.2,3.5),layout="constrained")
ns=np.unique(np.round(np.logspace(1,4,65)).astype(int))
kap=3
b=np.array([max(k*(n-k)*(kap-1)**2/(n*(n+k*(kap-1))**2) for k in (int(n/(kap+1)),min(n,int(n/(kap+1))+1))) for n in ns])
c=(kap-1)*(ns//2)/(ns+(kap-1)*(ns//2))
ax[0].loglog(ns,np.sqrt(b),color=blue,lw=2,label=r"unit centered $\ell^2$ ball")
ax[0].loglog(ns,c,color=red,lw=2,label="centered unit box")
ax[0].set(xlabel="Archive length n",ylabel="Sharp peak / unit radius",title="A  |  Normalization changes the peak")
ax[0].legend(frameon=False,fontsize=8)
r=np.linspace(.05,8,801)
ax[1].step(r,np.log2(np.ceil(r)),where="pre",color=green,lw=2,label=r"$\log_2\lceil A/\eta\rceil$")
for k in range(1,9): ax[1].plot(k,np.log2(k),"o",ms=3,color=green)
ax[1].set(xlabel=r"Peak / box-noise radius $A/\eta$",ylabel="Zero-error bits per read",title="B  |  Feedback cannot beat this staircase")
ax[1].legend(frameon=False,fontsize=8)
save(fig,"peak_and_feedback")
# Computational boundary and grouping order
fig,ax=plt.subplots(1,2,figsize=(9.2,3.4),layout="constrained")
D=np.arange(1,65); rounds=np.ceil(np.log2(D))+1
ax[0].plot(D,D,color=gray,ls="--",label="D map evaluations")
ax[0].step(D,rounds,where="mid",color=blue,lw=2,label="reversed equal-domain tables")
ax[0].set(xlabel="Maps D",ylabel="Sufficient acyclic layers",title="A  |  Segment doubling counterexample")
ax[0].legend(frameon=False,fontsize=8)
m=np.arange(2,17)
ax[1].plot(m,m,"o-",color=red,label="alternating fixed scalar probes")
ax[1].plot(m,2*np.ones_like(m),ls="--",color=blue,label="free probes, output affine rank 1")
ax[1].set(xlabel="Number of probes M",ylabel="Required shared atoms",title="B  |  Probe access changes complexity",ylim=(0,17))
ax[1].legend(frameon=False,fontsize=8)
save(fig,"complexity_and_outputs")
# Depth trajectory and sharp constants
fig,ax=plt.subplots(1,2,figsize=(9.2,3.5),layout="constrained")
s=np.arange(2,81)
ax[0].loglog(s,1/(2-2*np.cos(np.pi/s)),color=blue,lw=2,label="centroid")
ax[0].loglog(s,1/(2-2*np.cos(np.pi/(2*s-1))),color=red,lw=2,label="last-layer anchor")
ax[0].set(xlabel="Group size s",ylabel="Sharp energy coefficient",title="A  |  Path-Laplacian budget")
ax[0].legend(frameon=False,fontsize=8)
N=400; x=np.arange(N)/(N-1);ks=np.arange(1,41)
dy=[];da=[]
for k in ks:
    chunks=np.array_split(x,k)
    dy.append(np.sqrt(sum(np.sum((a-a.mean())**2) for a in chunks)/N))
    da.append(np.sqrt(sum(np.sum((a-a[-1])**2) for a in chunks)/N))
ax[1].loglog(ks,dy,color=blue,lw=2,label="balanced centroid")
ax[1].loglog(ks,da,color=red,lw=2,label="balanced last anchor")
ax[1].loglog(ks,1/(np.sqrt(12)*ks),color=gray,ls="--",label=r"$1/(\sqrt{12}k)$")
ax[1].set(xlabel="Shared depth channels k",ylabel="RMS error (unit movement)",title="B  |  Exact scalar trajectory")
ax[1].legend(frameon=False,fontsize=8)
save(fig,"depth_sharing")
