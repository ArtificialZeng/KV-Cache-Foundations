# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
"""Exact rational checks for joint fixed-query compression and head sharing."""
from fractions import Fraction as F
from itertools import combinations, product
from math import prod


def run():
    checks=0
    def ck(x):
        nonlocal checks
        assert x
        checks+=1
    def dot(x,y):return sum((a*b for a,b in zip(x,y)),F(0))
    def dot_rows(A,B):return [[dot(a,b) for b in zip(*B)] for a in A]
    def solve(A,y):
        M=[list(map(F,row))+[F(z)] for row,z in zip(A,y)];n=len(M)
        for i in range(n):
            p=next(j for j in range(i,n) if M[j][i]);M[i],M[p]=M[p],M[i]
            c=M[i][i];M[i]=[a/c for a in M[i]]
            for j in range(n):
                if j!=i:
                    c=M[j][i];M[j]=[a-c*b for a,b in zip(M[j],M[i])]
        return [r[-1] for r in M]
    def det(A):
        M=[list(map(F,row)) for row in A];d=F(1);n=len(M)
        for i in range(n):
            p=next((j for j in range(i,n) if M[j][i]),None)
            if p is None:return F(0)
            if p!=i:M[i],M[p]=M[p],M[i];d=-d
            c=M[i][i];d*=c
            for j in range(i+1,n):
                q=M[j][i]/c;M[j]=[a-q*b for a,b in zip(M[j],M[i])]
        return d
    def sigma(x):return x/(1+x)
    def ratio(x):return 2*x/(1+x*x)
    def g(r):return r*r/(2-r*r)
    # Teacher Vandermonde and exact bounded-value alternating targets.
    for r in range(1,10):
        for t in [F(11,10),F(6,5),F(3,2),F(2)]:
            raw=[[t**(i*j) for j in range(r+1)] for i in range(r+1)]
            rows=[sum(a) for a in raw]
            P=[[x/s for x in a] for a,s in zip(raw,rows)]
            ck(all(sum(row)==1 for row in P))
            v=solve(P,[(-1)**i for i in range(r+1)])
            ck(det(P)==prod(t**j-t**i for i,j in combinations(range(r+1),2))/prod(rows))
            lam=1/max(F(1),max(map(abs,v)))
            ck(lam>0 and max(abs(lam*x) for x in v)<=1)
            ck([dot(a,[lam*x for x in v]) for a in P]==[lam*(-1)**i for i in range(r+1)])
    # Helmert construction and probability feasibility certificates.
    for r in range(2,16):
        m=r+1;U=[]
        for j in range(1,r+1):
            u=tuple([1]*j+[-j]+[0]*(r-j))
            ck(len(u)==m and sum(u)==0 and dot(u,u)==j*(j+1))
            for v in U:ck(dot(u,v)==0)
            # Normalizing by sqrt(j(j+1)) gives each coordinate |u|<=1.
            ck(all(a*a<=j*(j+1) for a in u));U.append(u)
        # Use rational scaled orthogonal columns; same factorization identities
        # as the normalized Helmert proof (normalization uses exact norm^2).
        for s in [1,r-1]:
            for c in [F(1,7),F(1,3),F(3,4)]:
                eta=c/(r*(r-1));cols=[tuple(F(a,j+1) for a in U[j-1]) for j in range(1,s+1)]
                P=[];Y=[]
                for i in range(m):
                    a=[F(1,r)+eta*u[i] for u in cols]+[F(1,r)-eta*sum(u[i] for u in cols)]+[F(1,r)]*(r-s-1)
                    P.append(a);Y.append([eta*u[i] for u in cols])
                    ck(sum(a)==1 and min(a)>0)
                    ck(max(a)/min(a)<=(1+c)/(1-c))
                V=[[F(int(i==j))-F(1,r) for j in range(s)] for i in range(r)]
                ck(all(dot(v,v)<=1 for v in V))
                ck(dot_rows(P,V)==Y)
        # Normalized Helmert concatenation has Gram identity by orthogonality
        # and the checked squared norms, so dropping one column costs eta^2.
        # Orthogonal unnormalized coordinates demonstrate the rank directly.
        G=[[dot(u,v) for v in U] for u in U]
        ck(det(G)==prod(j*(j+1) for j in range(1,r+1)))
    # Ratio identities, bounded values, and exact attainable plane-distance.
    y1=[F(0),F(1,6),F(3,10)];y2=[F(0),F(1,4),F(2,5)]
    ck([sigma(F(2)**i)-F(1,2) for i in range(3)]==y1)
    ck([sigma(F(3)**i)-F(1,2) for i in range(3)]==y2)
    def plane_fit(y,x):
        p=[sigma(x**i) for i in range(3)];r=ratio(x)
        w=[r,-(1+r),F(1)];gap=dot(w,y)
        dist=abs(gap)/(2*(1+r))
        # Subtract sign-aligned error to reach the plane exactly.
        e=[gap/(2*(1+r))*(1 if a>0 else -1) for a in w]
        fit=[a-b for a,b in zip(y,e)]
        ck(dot(w,p)==0 and dot(w,fit)==0)
        slope=(fit[1]-fit[0])/(p[1]-p[0]);v0=fit[0]-slope*p[0];v1=v0+slope
        ck([v0+slope*a for a in p]==fit)
        ck(max(abs(a-b) for a,b in zip(y,fit))==dist)
        return dist,v0,v1
    for i in range(11,81):
        x=F(i,10);r=ratio(x);s=ratio(x*x)
        ck(s==g(r) and ratio(1/x)==r)
        d1,_,_=plane_fit(y1,x);d2,_,_=plane_fit(y2,x*x)
        ck(d1==abs(5*r-4)/(60*(1+r)))
        ck(d2==abs(3-4*r*r)/40)
        ck(0<r<1)
    def poly(r):return 12*r**3+12*r*r+r-17
    lo=F(17,20);hi=F(6,7)
    ck(poly(lo)<0<poly(hi) and F(4,5)<lo<hi and hi*hi<F(3,4))
    ck((5*lo-4)/(60*(1+lo))==F(1,444))
    ck(max((5*hi-4)/(60*(1+hi)),(3-4*hi*hi)/40)==F(1,390))
    for _ in range(70):
        mid=(lo+hi)/2
        if poly(mid)<0:lo=mid
        else:hi=mid
        ck(poly(lo)<=0<=poly(hi))
        ck((5*lo-4)/(60*(1+lo))>=F(1,444))
    ck(hi-lo<F(1,2**70))
    ck((5*lo-4)/(60*(1+lo))>F(1,444))
    # The slope estimates at the root use only rational inequalities.
    ck(F(1,2)**2*(1-F(6,7))/(1+F(6,7))>F(1,8)**2)
    ck((1-F(6,7)**2)/4>F(3,14)**2)
    ck(8*(F(1,6)+F(2,390))<F(14,10))
    ck((F(1,4)+F(2,390))*F(14,3)<F(13,10))
    ck(F(1,390)+F(14,20)<1)
    # Rational near-optimal shared key exponent: independently fit each head
    # while respecting unit value norm, and verify convergence of the error.
    best=F(1)
    for i in range(17000,18501,7):
        x=F(i,10000);r=ratio(x)
        if F(17,20)<r<F(6,7):
            d1,a,b=plane_fit(y1,x);d2,c,d=plane_fit(y2,x*x)
            ck(max(abs(a),abs(b),abs(c),abs(d))<1)
            best=min(best,max(d1,d2))
    ck(best>F(1,444) and best<F(1,390))
    # Exact TV chord and likelihood-ratio bound (square to avoid radicals).
    probs=[(F(i,8),F(j,8),F(8-i-j,8)) for i in range(1,7) for j in range(1,8-i)]
    for p,q in product(probs,repeat=2):
        t=[a/b for a,b in zip(p,q)];u,v=min(t),max(t)
        tv=sum(abs(a-b) for a,b in zip(p,q))/2
        ck(dot(t,q)==1)
        if u==v:ck(tv==0);continue
        chord=(v-1)*(1-u)/(v-u)
        ck(tv<=chord)
        ck((v/u)*(1-tv)**2>=(1+tv)**2)
        ck((v/u)*(1-chord)**2>=(1+chord)**2)
    for a in range(2,20):
        p=(F(a,a+1),F(1,a+1));q=p[::-1]
        tv=sum(abs(x-y) for x,y in zip(p,q))/2
        ck(tv==F(a-1,a+1))
        ck(dot(p,(1,-1))-dot(q,(1,-1))==2*tv)
        ck(max(abs(dot(p,(1,-1))-1),abs(dot(q,(1,-1))+1))==1-tv)
    # Fixed-P unconstrained LS residual orthogonality.
    for t in range(2,8):
        P=[[F(1,1+t**i),F(t**i,1+t**i)] for i in range(5)]
        G=dot_rows(list(map(list,zip(*P))),P)
        for y in product((-1,0,1),repeat=5):
            v=solve(G,[dot(c,y) for c in zip(*P)])
            e=[a-dot(row,v) for a,row in zip(y,P)]
            ck(all(dot(c,e)==0 for c in zip(*P)))
    return checks

if __name__=='__main__':print(f'joint compression: {run():,} exact assertions')
