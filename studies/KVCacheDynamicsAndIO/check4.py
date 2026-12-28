# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
"""Study IV exact checks: typed residency, absorption, arithmetic, budget/rollout.

All arithmetic is integer or Fraction. Positive softmax weights are represented
as exact rationals (equivalently scores equal to their logarithms).
"""
from fractions import Fraction as F
from itertools import product,combinations
from functools import lru_cache
from random import Random

def run():
    count=0
    def ck(b):
        nonlocal count
        assert b
        count+=1
    def subs(mask,S):
        z=mask
        while True:
            if z.bit_count()<=S:yield z
            if z==0:return
            z=(z-1)&mask
    # Exhaustive optimal scan scheduler including arbitrary eviction/retention.
    for H in range(1,6):
        M=(1<<H)-1
        for S in range(H+1):
            @lru_cache(None)
            def opt(L,remaining,resident):
                if L==0:return 0
                if remaining==0:
                    return opt(L-1,M,resident)
                best=None
                for i in range(H):
                    bit=1<<i
                    if not remaining&bit:continue
                    cost=0 if resident&bit else 1
                    for R in subs(resident|bit,S):
                        val=cost+opt(L,remaining^bit,R)
                        best=val if best is None else min(best,val)
                return best
            for L in range(1,5):
                for a in range(S+1):
                    ck(opt(L,M,(1<<a)-1)==H-a+(L-1)*max(H-S,0))
    def R(H,L,S,a=0):return H-a+(L-1)*max(H-S,0)
    ck(R(10,4,3)==31)
    for H,L,S in product(range(1,32),range(1,14),range(0,34)):
        z=R(H,L,S);ck(z==L*H-(L-1)*min(H,S));ck(H<=z<=L*H)
        ck(R(H,L,S,min(H,S))==L*max(H-S,0))
    # Multi-layer contiguous groups on disjoint blocks: exact sum and savings.
    for H1,H2,l1,l2,S in product(range(1,8),range(1,8),range(1,5),range(1,5),range(0,9)):
        z=R(H1,l1,S)+R(H2,l2,S)
        ck(z==l1*H1+l2*H2-(l1-1)*min(H1,S)-(l2-1)*min(H2,S))
    # Cold raw input perturbations: a single changed positive weight or value.
    for n in range(2,50):
        V=[1]+[0]*(n-1);base=F(1,n)
        for i in range(n):
            W=[1]*n;W[i]=2
            y=F(sum(w*v for w,v in zip(W,V)),sum(W));ck(y!=base)
            V1=V[:];V1[i]+=1;ck(F(sum(V1),n)!=base)
    rng=Random(71)
    def dot(a,b):return sum(x*y for x,y in zip(a,b))
    def mv(A,x):return [dot(row,x)for row in A]
    def tv(A,x):return [dot(col,x)for col in zip(*A)]
    # Real-algebra absorption and independent-query token-major accumulators.
    for r,d,n,H in [(r,d,n,H)for r in range(1,5)for d in range(1,5)for n in range(1,6)for H in range(1,4)]:
        c=[[F(rng.randrange(-4,5),rng.randrange(1,5))for _ in range(r)]for _ in range(n)]
        A=[[[F(rng.randrange(-4,5))for _ in range(r)]for _ in range(d)]for _ in range(H)]
        D=[[[F(rng.randrange(-4,5))for _ in range(r)]for _ in range(d)]for _ in range(H)]
        Q=[[F(rng.randrange(-4,5))for _ in range(d)]for _ in range(H)]
        W=[[F(rng.randrange(1,6),rng.randrange(1,5))for _ in range(n)]for _ in range(H)]
        nums=[[F(0)]*r for _ in range(H)];den=[F(0)]*H
        for i in range(n):
            for h in range(H):
                ck(dot(Q[h],mv(A[h],c[i]))==dot(tv(A[h],Q[h]),c[i]))
                den[h]+=W[h][i]
                for j in range(r):nums[h][j]+=W[h][i]*c[i][j]
        for h in range(H):
            p=[w/sum(W[h])for w in W[h]]
            y=[sum(p[i]*mv(D[h],c[i])[j]for i in range(n))for j in range(d)]
            ck(y==mv(D[h],[z/den[h]for z in nums[h]]))
    # Affine factorization obstruction and repair, with exact mixed weights.
    for a in range(1,12):
        x=(-a,a);y=(0,0);ck(F(sum(x),2)==F(sum(y),2))
        ck(F(sum(v*v for v in x),2)!=F(sum(v*v for v in y),2))
        ck(F(sum(v*v for v in x),2)==F(x[0]*x[0]+x[1]*x[1],2))
    # Moment-curve affine rank: Vandermonde with constant column.
    def det(A):
        A=[list(map(F,row))for row in A];D=F(1)
        for j in range(len(A)):
            i=next((i for i in range(j,len(A))if A[i][j]),None)
            if i is None:return F(0)
            if i!=j:A[i],A[j]=A[j],A[i];D=-D
            p=A[j][j];D*=p;A[j]=[v/p for v in A[j]]
            for i in range(j+1,len(A)):
                v=A[i][j];A[i]=[x-v*y for x,y in zip(A[i],A[j])]
        return D
    for m in range(1,15):
        nodes=list(range(m+1));v=F(1)
        for i,j in combinations(nodes,2):v*=j-i
        ck(det([[F(x)**j for j in range(m+1)]for x in nodes])==v);ck(v!=0)
    # Ordinary position rotation obstruction; decoupled positional side equality.
    A=[[1],[0]];Q=[1,0];R0=[[1,0],[0,1]];R1=[[0,-1],[1,0]]
    ck(dot(Q,mv(R0,mv(A,[1])))==1);ck(dot(Q,mv(R1,mv(A,[1])))==0)
    for c,p,q in product(range(-3,4),repeat=3):
        ck(dot([q,2*q],[3*c,p])==dot([3*q,2*q],[c,p]))
    # Arithmetic counts and exact break-even conditions.
    for B,L,n,r,d in product(range(1,4),range(1,5),range(1,20),range(1,8),range(1,8)):
        f0=4*B*L*n*d;fa=4*B*L*r*(n+d);fe=4*B*L*n*d*(r+1)
        ck((fa<f0)==(r<d and n*(d-r)>d*r))
        ck(fe==B*L*n*(4*r*d+4*d));ck(fa==B*L*(4*n*r+4*d*r))
    for L,x,S in product(range(2,11),range(1,31),range(0,35)):
        gain=F(L*x,R(x,L,S));ck(1<=gain<=L)
        for rho in (F(3,2),F(2),F(3),F(5),F(10)):
            if rho<=L:
                threshold=F(L*x,L-1)*(1-1/rho)
                ck((gain>=rho)==(S>=threshold))
            else:ck(gain<rho)
    # Fixed-budget group Jevons identities, buffer capacity inversion.
    for L,k,H,S in product(range(1,13),range(1,13),range(1,15),range(0,17)):
        if k>L:continue
        q,r=divmod(L,k);sizes=[q+1]*r+[q]*(k-r)
        M=k*H
        ck(sum(R(H,g,S)for g in sizes)==M+(L-k)*max(H-S,0))
        ck(sum(R(H,g,0)for g in sizes)==F(L,k)*M)
    for B,w,L,k,Rb,M in product(range(1,3),range(1,4),range(1,6),range(1,6),range(0,5),range(1,80)):
        if k>L:continue
        nmax=F(M,B*k*w)-F((L-k)*Rb,k)
        for n in (Rb,Rb+1,max(Rb,int(nmax)),max(Rb,int(nmax)+1)):
            ck((B*w*(k*(n-Rb)+L*Rb)<=M)==(n<=nmax))
    # Attention dilution exact odds threshold and trajectory union/coupling sharpness.
    for m,N,g in product(range(1,8),range(1,25),range(1,12)):
        p=F(m*g,m*g+N)
        ck(p/(1-p)==F(m*g,N))
        for eps in (F(1,10),F(1,4),F(1,2)):
            ck((p>=1-eps)==(g>=F(N,m)*(1-eps)/eps))
        for j in range(1,5):
            # Required odds gap scales exactly with number of distractors.
            ck(F(j*N,m)==j*F(N,m))
    for T in range(1,14):
        for den in range(2,15):
            for num in range(1,den):
                e=F(num,den)
                # independent bad-token count gives exact trajectory TV
                from math import comb
                bad=sum(F(comb(T,j))*e**j*(1-e)**(T-j)for j in range(1,T+1))
                ck(bad==1-(1-e)**T);ck(bad<=T*e)
    # RMSNorm positive-ray curvature: exact rational unit-hyperbola samples
    # t=2u/(1-u^2), N(t)=2u/(1+u^2), epsilon=1, ||direction||^2/r=1.
    for den in range(4,19):
        us=[F(a,den)for a in range(1,den)]
        ts=[2*u/(1-u*u)for u in us];fs=[2*u/(1+u*u)for u in us]
        for t,f in zip(ts,fs):
            ck(f*f*(1+t*t)==t*t);ck(f>0)
        for i,j,k in combinations(range(len(ts)),3):
            ck((fs[j]-fs[i])/(ts[j]-ts[i])>(fs[k]-fs[j])/(ts[k]-ts[j]))
    # epsilon=0 opposite rays cannot agree with affine map constant on positive ray.
    for a,b in combinations(range(1,20),2):
        slope=F(1-1,b-a);ck(slope==0);ck(1+slope*(-a-b)!=-1)
    # Eager cold ridge including mandatory materialized writes/reads.
    for L,x,S,Y in product(range(2,10),range(1,20),range(0,22),range(0,40)):
        reads=R(x,L,S)
        if Y<x:ck(reads>Y)
        elif Y>=L*x:ck(reads<=Y)
        else:ck((reads<=Y)==(S>=F(L*x-Y,L-1)))
    for L,x,xe,S,ae in product(range(2,7),range(1,10),range(1,10),range(0,12),range(0,10)):
        if ae>xe:continue
        total=R(x,L,S)+L*(2*xe-ae)
        ck(total==x+(L-1)*max(x-S,0)+L*xe+L*(xe-ae))
    return count

if __name__=="__main__":
    print(run())
