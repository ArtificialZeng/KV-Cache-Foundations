"""Analytic illustrations, not checkpoint experiments."""
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','font.family':'DejaVu Sans','pdf.fonttype':42,'axes.grid':True,'grid.alpha':.17,'legend.frameon':False})
colors=['#225A84','#C65930','#16877D','#8F4E95']
def save(fig,name):
    fig.tight_layout(pad=1.2)
    fig.savefig(ROOT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(ROOT/(name+'.png'),dpi=230,bbox_inches='tight')
    plt.close(fig)
n=32;kappa=3;alpha=(kappa-1)/(kappa+1);d=n-1
k=n//(kappa+1)
B=k*(n-k)*(kappa-1)**2/(n*(n+k*(kappa-1))**2)
M=d*np.arange(1,65)
bound=np.sqrt(M*B/d);had=alpha*np.sqrt(M/(n*d))
eta=.03;sigma=.05
f,ax=plt.subplots(1,2,figsize=(9.6,3.4))
ax[0].plot(M,np.minimum(1,eta/bound),lw=2,label='Universal lower envelope',color=colors[0])
ax[0].plot(M,np.minimum(1,eta/had),lw=2,ls='--',label='Repeated Hadamard',color=colors[1])
ax[0].set(xlabel='Scalar read count $M$',ylabel='Worst-case error on unit ball',title='A  •  Deterministic adaptive noise')
ax[0].legend(fontsize=8)
ax[1].plot(M,1/(1+M*B/(d*sigma*sigma)),lw=2,label='Bayesian lower envelope',color=colors[0])
ax[1].plot(M,1/(1+M*(alpha**2/n)/(d*sigma*sigma)),lw=2,ls='--',label='Repeated Hadamard',color=colors[1])
ax[1].set(xlabel='Scalar read count $M$',ylabel='MMSE / prior total variance',title='B  •  Gaussian read noise')
ax[1].legend(fontsize=8)
f.text(.5,.005,'Illustration: n=32, κ=3; closed-form bounds, not retrieval benchmarks.',ha='center',fontsize=8)
save(f,'adaptive_limits')

f,ax=plt.subplots(1,2,figsize=(9.6,3.4))
ns=np.arange(2,65)
ax[0].plot(ns,ns,color=colors[0],lw=2,label='Parity order')
ax[0].plot(ns,np.ones(len(ns)),color=colors[1],lw=2,label='Majority order')
ax[0].plot(ns,2*np.ones(len(ns)),color=colors[2],lw=2,label='Collision order')
ax[0].set(xlabel='Number of inputs',ylabel='Partial-predicate threshold degree',title='A  •  Exact order')
ax[0].legend(fontsize=9)
ax[1].plot(ns,np.ones(len(ns)),lw=2,color=colors[0],label='Parity')
ax[1].plot(ns,[math.ceil(math.log2(min(n//2+1,n-(n//2+1)+1)+1)) for n in ns],lw=2,color=colors[1],label='Strict majority')
ax[1].plot(ns,[math.ceil(math.log2(max(2,max(math.comb(int(n),t)+(t>=2) for t in range(int(n)))))) for n in ns],lw=2,color=colors[2],label='Distinctness, alphabet size n')
ax[1].set(xlabel='Number of inputs',ylabel='Exact deterministic state bits',title='B  •  Read-once state complexity')
ax[1].legend(fontsize=9)
save(f,'order_vs_memory')
f,ax=plt.subplots(1,2,figsize=(9.6,3.4))
ks=np.arange(1,5)
ax[0].step(ks,[2,0,0,0],where='mid',lw=2,color=colors[0],label='A: 2 distinct lines')
ax[0].scatter(ks,[2,0,0,0],color=colors[0])
ax[0].step(ks,[2,.4,.2,0],where='mid',lw=2,color=colors[1],label='B: 4 distinct lines')
ax[0].scatter(ks,[2,.4,.2,0],color=colors[1])
ax[0].set(xticks=ks,xlabel='Maximum channels k (width one)',ylabel='Exact grouped squared logit tail',title='A  •  Same global spectrum, different phase')
ax[0].legend(fontsize=8)
labels=['Required bits','Shared cap']
vals=[1048576,557888]
bars=ax[1].bar(labels,vals,color=[colors[0],colors[1]],width=.55)
ax[1].set(ylabel='Input-dependent bits',title='B  •  Explicit finite-word cut')
ax[1].ticklabel_format(style='plain',axis='y');ax[1].set_ylim(0,1250000)
for bar,v in zip(bars,vals):ax[1].text(bar.get_x()+bar.get_width()/2,v+20000,f'{v:,}',ha='center')
ax[1].text(.5,.96,'N=1024, L=256, d=5128, b=32',ha='center',va='top',transform=ax[1].transAxes,fontsize=8)
save(f,'grouping_and_cut')
