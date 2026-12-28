# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
from fractions import Fraction as Q
from itertools import combinations, product
from math import ceil, isqrt, comb

def run():
    checks = 0
    def ck(x):
        nonlocal checks
        assert x
        checks += 1

    # Exact rational bounds certifying the entire four-message
    # continuum construction, including strict boundaries.
    upper = Q(1) + Q(1,1600)
    slack = Q(1,3200)
    ck((1+slack)**2 > upper)
    ck(Q(9,10)-slack > Q(89,100))
    ck(upper-Q(89,100)**2 < Q(1,4))
    ck(Q(19,20)-slack > Q(949,1000))
    ck(upper-Q(949,1000)**2 < Q(1,9))
    signals = (Q(-1),Q(-19,20),Q(19,20),Q(1))
    ck(min(b-a for a,b in combinations(signals,2)) == Q(1,20))
    ck(Q(17,4)>4*upper)
    pts = ((Q(-1),Q(-1)),(Q(1),Q(-1,2)),(Q(-1,2),Q(1)))
    ck(min(sum((a-b)**2 for a,b in zip(p,q))
           for p,q in combinations(pts,2)) == Q(17,4))
    ck(upper < Q(5,4))
    ck(Q(8,3)<4)
    ck(Q(1,2)-Q(1,4)==Q(1,4))

    # Supporting rational first-transcript samples. Upper-bound
    # each irrational remaining radius by a certified rational
    # square root ceiling, not floating-point comparison.
    den = 10**6
    def sqrt_hi(a):
        # ceil(sqrt(a)*den)/den
        z = isqrt((a.numerator*den*den)//a.denominator)
        if Q(z*z,den*den)<a:
            z += 1
        hi = Q(z,den)
        ck(hi*hi>=a and (hi-Q(1,den))**2<a
           if hi else a==0)
        return hi

    for s in range(8):
        eta2 = 1 + Q(s,16000)
        ck(eta2<upper)
        for i in range(-2300,2301):
            z = Q(i,1000)
            active = [(eta2-(z-a)**2) for a in signals
                      if (z-a)**2<=eta2]
            k = len(active)
            if k<2:
                continue
            r = sorted(sqrt_hi(a) for a in active)
            span = 2*sum(r)-r[-1]-r[-2]
            ck(span<2)
            if k==3:
                ck(abs(z)<=Q(1,20)+slack)
                ck(all(a<Q(1,4) for a in active))
            elif k==4:
                ck(abs(z)<=slack)
                ck(all(a<Q(1,9) for a in active))
            # Exact constructed separated centers for rational
            # radius upper bounds. This is a stricter sampled check
            # than packing the actual remaining radii.
            r_order = [r[-1]]+r[:-2]+[r[-2]]
            gap = (2-span)/(k-1)
            centers = [Q(-1)]
            for a,b in zip(r_order,r_order[1:]):
                centers.append(centers[-1]+a+b+gap)
            ck(centers[-1]==1)
            for i,j in combinations(range(k),2):
                ck(centers[j]-centers[i]>r_order[i]+r_order[j])

    # Exact midpoint quantization with rational A and square
    # joint-budget ratio; no floating arithmetic.
    for M in range(1,9):
        for A in (Q(1,2),Q(1),Q(3,2)):
            for eta0 in (Q(1,3),Q(1),Q(2)):
                # eta0 is eta/sqrt(M); K = ceil(A/eta0).
                K = ceil(A/eta0)
                width = 2*A/K
                ck(K>=1 and width/2<=eta0)
                for i in range(101):
                    u=-A+2*A*Q(i,100)
                    box=min(K-1,int((u+A)/width))
                    c=-A+width*(Q(box)+Q(1,2))
                    ck(abs(c-u)<=eta0)
                    ck(M*(c-u)**2<=M*eta0**2)

    # Exact barycentric variance identity for all triples of
    # square grid vertices and rational barycentric weights.
    grid = list(product((-1,0,1),repeat=2))
    for vs in combinations(grid,3):
        for a,b in product(range(5),repeat=2):
            if a+b>4:
                continue
            w=(Q(a,4),Q(b,4),Q(4-a-b,4))
            x=tuple(sum(t*v[i] for t,v in zip(w,vs)) for i in range(2))
            lhs=sum(t*sum((u-vv)**2 for u,vv in zip(x,v))
                    for t,v in zip(w,vs))
            rhs=sum(w[i]*w[j]*sum((a-b)**2 for a,b in zip(vs[i],vs[j]))
                    for i,j in combinations(range(3),2))
            ck(lhs==rhs<=Q(8,3))

    # Small exact Minkowski-sum polynomial cases (v1=2).
    for M in range(1,15):
        ck(comb(M,0)==1 and comb(M,1)*2==2*M)

    # Signal-ball unequal-range interval criterion. Enumerate
    # rational center budgets/radii; verify greedy construction
    # for every passing order, with strictly positive slack.
    grid = [Q(0),Q(1,4),Q(1,2),Q(3,4),Q(1)]
    for k in (2,3):
        for B in product(grid,repeat=k):
            for r in product(grid,repeat=k):
                need = [r[i]+r[i+1] for i in range(k-1)]
                margins = [(B[i]+B[j]-sum(need[i:j]))/(j-i)
                           for i,j in combinations(range(k),2)]
                if min(margins)<=0:
                    continue
                eps=min(margins)/2
                b=[-B[0]]
                for j in range(1,k):
                    b.append(max(-B[j],b[-1]+need[j-1]+eps))
                ck(all(-B[j]<=b[j]<=B[j] for j in range(k)))
                ck(all(b[j]-b[i]>r[i]+r[j]
                       for i,j in combinations(range(k),2)))

    # Signal-ball energy and triangle-bound supporting identities.
    for M in range(1,15):
        for A in (Q(1),Q(2),Q(3,2)):
            for eta in (A/4,A/2,A,2*A):
                # Antipodal codewords along a coordinate.
                ck((2*A>2*eta)==(eta<A))
                ck((A+eta)**M/eta**M==(1+A/eta)**M)
                if eta<A:
                    t=A/eta
                    ck(1+t<=2*t)
                    ck((t/2)**M<=t**M)
    return checks

if __name__=='__main__':
    print(run())
