# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
"""Analytic plots, not empirical data. NumPy/Matplotlib are figure-only dependencies."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.19,'pdf.fonttype':42})
out=Path(__file__).parent
blue='#225b88'; red='#c75a45'; green='#34866c'; gray='#646b73'
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',metadata={'Author':'Zijian Zeng','Subject':'PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA; ORCID 0000-0002-6038-5155; ShawnZengAI@outlook.com'})
    fig.savefig(out/(name+'.png'),dpi=240,bbox_inches='tight',metadata={'Author':'Zijian Zeng','Affiliation':'PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA','ORCID':'0000-0002-6038-5155','Email':'ShawnZengAI@outlook.com'})
    plt.close(fig)
t=np.arange(0,21)
fig,ax=plt.subplots(1,2,figsize=(9.2,3.45),layout='constrained')
for rho,color in [(.72,green),(1.,blue),(1.22,red)]:
    s=np.array([sum(rho**i for i in range(j)) for j in t])
    ax[0].plot(t,.02*s,color=color,lw=2,label=fr'$\rho={rho}$')
ax[0].set(xlabel='Rollout horizon',ylabel='Worst-case scalar error',title='A  |  Persistent local defect 0.02')
ax[0].legend(frameon=False)
J=np.arange(1,21)
for L,color in [(2,blue),(4,red)]:
    ax[1].plot(J,L*J,color=color,lw=2,label=f'post-L, L={L}')
    ax[1].plot(J,(L-1)*J+1,color=color,ls='--',label=f'pre-L, L={L}')
ax[1].set(xlabel='Chunks J',ylabel='Layer evaluations on longest path',title='B  |  Commit-timing graph')
ax[1].legend(frameon=False,fontsize=8)
save(fig,'rollout_and_commit')
# Four first-coordinate labels; adaptive second-stage intervals depend on y_1.
fig,ax=plt.subplots(1,3,figsize=(12.4,3.65),layout='constrained')
u=np.array([-1,-.95,.95,1]); eta=np.sqrt(1.0001)
for j,x in enumerate(u):
    ax[0].plot([x-eta,x+eta],[j,j],lw=3,color=blue if j<2 else red,solid_capstyle='round')
    ax[0].plot(x,j,'o',color='black',ms=4)
ax[0].axvline(0,color=gray,ls=':')
ax[0].set(xlabel='Possible first transcript',yticks=range(4),yticklabels=['message '+str(i+1) for i in range(4)],title='A  |  First-use intervals overlap')
ys=np.linspace(-2.001,2.001,6001)
span=np.zeros_like(ys)
for i,y in enumerate(ys):
    rr=np.sort(np.sqrt(np.maximum(0,eta**2-(y-u[np.abs(y-u)<=eta])**2)))
    if len(rr)>1: span[i]=2*rr.sum()-sum(rr[-2:])
ax[1].plot(ys,span,color=green,lw=2,label='Required second-stage center span')
ax[1].axhline(2,color=red,ls='--',label='Available span')
ax[1].set(xlabel='Observed first transcript',ylabel='Second-use span',title='B  |  Adaptive interval allocation')
ax[1].legend(frameon=False,fontsize=8,loc='lower right')
rho=np.linspace(.69,.99,400)
e1=np.abs(5*rho-4)/(60*(1+rho))
e2=np.abs(3-4*rho**2)/40
ax[2].plot(rho,e1,color=blue,ls='--',label='Head 1')
ax[2].plot(rho,e2,color=red,ls='--',label='Head 2')
ax[2].plot(rho,np.maximum(e1,e2),color=green,lw=2,label='Shared optimum envelope')
lo,hi=.85,6/7
for _ in range(50):
    mid=(lo+hi)/2
    if 12*mid**3+12*mid**2+mid-17>0: hi=mid
    else: lo=mid
rstar=(lo+hi)/2
ax[2].scatter([rstar],[abs(5*rstar-4)/(60*(1+rstar))],c='black',s=16,zorder=5)
ax[2].set(xlabel=r'$\rho=\mathrm{sech}(\delta)$',ylabel='Best max absolute error',title='C  |  Shared-key minimax')
ax[2].legend(frameon=False,fontsize=7)
save(fig,'feedback_geometry')
fig,ax=plt.subplots(1,2,figsize=(9.2,3.45),layout='constrained')
s=np.linspace(0,1.25,251); L=12
ax[0].plot(s,1+(L-1)*np.maximum(1-s,0),color=blue,lw=2,label='Sequential, persistent slots')
ax[0].axhline(L,color=red,ls='--',label='Cold layer-by-layer')
ax[0].axhline(1,color=green,ls=':',label='One scan if feasible')
ax[0].set(xlabel='Effective SRAM slots / shared block',ylabel='Reads / shared block',title='A  |  Capacity is not bandwidth')
ax[0].legend(frameon=False,fontsize=8)
n=np.arange(1,257); H=12; V=1.; a=.002
for rho,color in [(.7,green),(1.,blue),(1.12,red)]:
    G=sum(rho**i for i in range(H))
    ax[1].plot(n,G*(2*V*(n-1)/(1024+n-1)+a),color=color,lw=2,label=fr'$\rho={rho}$')
ax[1].axhline(.5,color=gray,ls='--',label='Tolerance')
ax[1].set(xlabel='Context length',ylabel='Worst-case horizon error',title='B  |  Fixed score gap and horizon')
ax[1].legend(frameon=False,fontsize=8)
save(fig,'resource_fidelity')
