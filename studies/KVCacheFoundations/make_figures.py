"""Analytic illustrations only: no learned-model experiments."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','font.family':'DejaVu Sans','pdf.fonttype':42,'axes.grid':True,'grid.alpha':.16,'legend.frameon':False})
C=['#235789','#D35400','#208C79','#963484']
def save(fig,name):
    fig.tight_layout(pad=1.3)
    fig.savefig(ROOT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(ROOT/(name+'.png'),dpi=220,bbox_inches='tight')
    plt.close(fig)
j=np.arange(1,65)
f,ax=plt.subplots(1,2,figsize=(9.4,3.25))
for L,c in zip((4,12,32),C):
    ax[0].plot(j,1/L+(1-1/L)/j,color=c,lw=2,label=f'L={L}')
    ax[0].axhline(1/L,color=c,ls=':',lw=1)
ax[0].set(xlabel='Completed chunks $J=T/C$',ylabel='Logical shared / full KV',title='A  •  Memory ratio',ylim=(0,1.04))
ax[0].legend()
L=12
ax[1].plot(j,np.full_like(j,L),label='Full KV: $L$',color=C[0],lw=2)
ax[1].plot(j,(L-1)*j+1,label='Direct reuse: $J(L-1)+1$',color=C[1],lw=2)
ax[1].plot(j,L*j,'--',label='Output projection: $JL$',color=C[2],lw=2)
ax[1].set(xlabel='Completed chunks $J$',ylabel='Contracted block path length',title='B  •  Reachability, not runtime')
ax[1].legend(fontsize=9)
save(f,'resource_depth')
f,ax=plt.subplots(1,2,figsize=(9.4,3.25))
a=np.linspace(0,1,301)
ax[0].plot(a,a*a,color=C[0],label='First transition')
ax[0].plot(a,(1-a)**2,color=C[2],label='Second transition')
ax[0].plot(a,a*a+(1-a)**2,color=C[1],lw=2,label='Total')
ax[0].scatter([.5],[.5],color=C[1],zorder=4)
ax[0].set(xlabel='Blend gate $\\alpha$',ylabel='Squared jump / endpoint distance²',title='A  •  Exact seam-energy floor')
ax[0].legend(fontsize=9)
def sm(z):
    z=np.asarray(z); e=np.exp(z-z.max());return e/e.sum()
def js(p,q):
    m=(p+q)/2;return .5*np.sum(p*np.log(p/m)+q*np.log(q/m))
M=np.linspace(.01,30,300)
direct=[];two=[]
for t in M:
    p=sm([t,0,.6*t]);q=sm([0,t,.6*t]);r=sm([.5*t,.5*t,.6*t])
    direct.append(js(p,q));two.append(js(p,r)+js(r,q))
ax[1].plot(M,direct,color=C[0],label='Direct JS')
ax[1].plot(M,two,color=C[1],label='Two-step JS')
ax[1].axhline(np.log(2),ls=':',color=C[0]);ax[1].axhline(2*np.log(2),ls=':',color=C[1])
ax[1].set(xlabel='Logit amplitude $M$',ylabel='JS divergence (nats)',title='B  •  Blending can increase total JS')
ax[1].legend(fontsize=9)
save(f,'seam_observability')
f,ax=plt.subplots(1,2,figsize=(9.4,3.25))
p=4;R=6;b=4;s=np.linspace(0,b,301)
ax[0].plot(s,2**(-2*(R-s)/p),color=C[2],lw=2)
ax[0].set(xlabel='Archive bits retained per context $s$',ylabel='Optimal local MSE / $p\\lambda$',title='A  •  Gaussian finite-rate frontier')
ax[0].annotate('$R=6$, $p=4$',xy=(2,.25),xytext=(.35,.46),arrowprops={'arrowstyle':'->','color':'#777'})
n=2.**np.arange(1,16)
for k,col in zip((2,4,16),C):
    bound=2*np.sqrt(k)/(k-1)*np.sqrt(n)
    ax[1].plot(n,bound,label=f'$\\kappa$={k}',color=col,lw=2)
    ax[1].plot(n,np.sqrt(n)*(k+1)/(k-1),ls='--',color=col,lw=1)
ax[1].set(xscale='log',yscale='log',xlabel='Old values $n$; $m=n-1$ probes',ylabel='Required inverse Lipschitz norm',title='B  •  Collective read conditioning')
ax[1].legend(fontsize=9)
ax[1].text(.04,.96,'solid: lower bound\\ndashed: Hadamard construction',transform=ax[1].transAxes,va='top',fontsize=8)
save(f,'capacity_conditioning')
