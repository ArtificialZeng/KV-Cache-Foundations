# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
"""Analytic illustrations only; no empirical data. Requires matplotlib."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import comb
from fractions import Fraction
from pathlib import Path
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelsize':11,'legend.fontsize':9,'figure.dpi':160,'savefig.dpi':240,
                     'axes.grid':True,'grid.alpha':.22,'pdf.fonttype':42})
colors=['#116466','#992E36','#3B5998','#B16C00']
def save(fig,name):
    fig.tight_layout(pad=1.5)
    meta={'Author':'Zijian Zeng','Title':name,'Subject':'PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA; ORCID 0000-0002-6038-5155; ShawnZengAI@outlook.com'}
    fig.savefig(name+'.pdf',metadata=meta,bbox_inches='tight')
    fig.savefig(name+'.png',metadata=meta,bbox_inches='tight')
    plt.close(fig)
p=np.arange(1,21)
fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for i,b in enumerate((1,2,4,8)):
    ax[0].plot(p,1-2.0**(-b*p),colors[i],marker='o',ms=2,label=f'{b}-bit cells')
    ax[1].plot(p,p*(1-2.0**(-b))/(1-2.0**(-b*p)),colors[i],label=f'b={b}')
ax[0].set(xlabel='Queries revealed together',ylabel='Reads / slow cells',ylim=(0,1.05),title='Full lookahead')
ax[0].legend(loc='lower right')
ax[1].plot(p,p,'k--',lw=1,label='Ideal ratio P')
ax[1].set(xlabel='Number of queries P',ylabel='Sequential / fused reads',title='Exact revelation penalty')
ax[1].legend()
save(fig,'revelation')

fig,ax=plt.subplots(1,2,figsize=(10,3.9))
gs=range(6,13)
n=720
# n_g=m*g is the actual archive in each scenario.
for g in gs:
    m=n//g; b=g.bit_length(); s=m*(2**g-1)
    lo=m//4+1
    # actual dimension threshold: smallest t with dimension >= 2^(m*g)
    D=1; j=0
    while D < 2**(m*g):
        j+=1
        D+=comb(s,j)*(2**b-1)**j
    ax[0].scatter(g,j/m,color=colors[0],s=22)
    ax[1].scatter(g,s*b/(m*g),color=colors[2],s=25)
ax[0].axhline(1,color=colors[1],label='Table upper bound')
ax[0].axhline(.25,color='gray',linestyle='--',label='Proved lower fraction')
ax[0].scatter([],[],color=colors[0],label='Exact dimension threshold')
ax[0].set(xlabel='Bits per lookup block g',ylabel='Reads / number of blocks m',ylim=(0,1.08),title='Probe lower and upper bounds')
ax[0].legend()
ax[1].set(xlabel='Bits per lookup block g',ylabel='Stored bits / archive bits',yscale='log',title='Redundancy paid for lookup')
save(fig,'redundancy')

fig,ax=plt.subplots(1,2,figsize=(10,3.8))
ns=np.logspace(1,5,220)
ax[0].loglog(ns,3/(10*ns),color=colors[1],lw=2,label='Strict half-gap (parity)')
for e in (.01,.05,.1):
    ax[0].axhline(e,linestyle='--',lw=1,label=f'Fixed error {e:g}')
ax[0].set(xlabel='Archive bits n',ylabel='Absolute output accuracy',title='Precision changes the problem')
ax[0].legend()
for i,e in enumerate((.01,.05,.1)):
    ax[1].loglog(ns,np.minimum(1,9/(256*(ns-1)*e**2)),color=colors[i],label=f'Error {e:g}')
ax[1].set(xlabel='Archive bits n',ylabel='Failure-probability upper bound',title='Mean-only sketch; uniform masks')
ax[1].legend()
save(fig,'precision')
