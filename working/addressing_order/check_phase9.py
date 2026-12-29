#!/usr/bin/env python3
"""Targeted exact certificates for the Phase 9 ReLU law.

These test discrete identities, couplings, and constants, not general proof
validity by finite enumeration. No floating point or external dependencies.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product, permutations, combinations
from math import comb


def dot(a,b):
    return sum((x*y for x,y in zip(a,b)), F(0))


def relu(x):
    return max(0,x)


def sign(x):
    return 1 if x>0 else -1  # fixed ties on the negative side


def permutations_and_exact_relu():
    # Payload-dependent keys and positive denominators; two actual permutations.
    T=3
    P=list(permutations(range(T)))
    count=0
    for pi1,pi2 in product(P,repeat=2):
        for z in product((-1,1),repeat=T):
            vals=[(F(1+pi1[t]-z[t]), F(pi2[t]+2*z[t])) for t in range(T)]
            # e^score=2^integer, including negative scores. Keys depend on z.
            w=[F(2)**(pi1[t]-pi2[t]+z[t]) for t in range(T)]
            Z=sum(w)
            O=[sum(ww*v[j] for ww,v in zip(w,vals))/Z for j in range(2)]
            gs=[(1,2),(-2,1),(3,-1)]
            theta=[F(1,2),F(-2),F(3,2)]
            Ns=[sum(ww*(dot(g,v)-th) for ww,v in zip(w,vals))
                for g,th in zip(gs,theta)]
            for a in [(1,2,1),(1,-2,3)]: # both R+ and R±
                b=F(5,3)
                original=sum(c*relu(dot(g,O)-th) for c,g,th in zip(a,gs,theta))-b
                cleared=sum(c*relu(n) for c,n in zip(a,Ns))-b*Z
                assert cleared==Z*original and sign(cleared)==sign(original)
                count+=1
    # Positive cancellation despite huge individual nuisance coefficients.
    for z in product((-1,1),repeat=5):
        Z=sum(z[1:]); B=6; delta=F(1,100)
        p=B+Z+delta*z[0]; n=B-Z+delta*z[0]
        assert p>0 and n>0
        assert p+n-2*B==2*delta*z[0]
        assert relu(z[1])+relu(-z[1])+relu(2+delta*z[0])-3==delta*z[0]
    # All hidden patterns visited by signs, including the empty support.
    assert len({tuple(x>0 for x in z) for z in product((-1,1),repeat=5)})==32
    # Scalar run bound: one sample per binary word, least-significant bit alternates.
    k=3
    pred=[sign(relu(F(x)-2)-2*relu(F(x)-7)+relu(F(x)-11)-1)
          for x in range(32)]
    runs=1+sum(a!=b for a,b in zip(pred,pred[1:]))
    assert runs<=3*k+2
    assert 2*sum(a==sign(x%2) for x,a in enumerate(pred))<=len(pred)+runs
    print("exact payload-dependent ReLU and cancellation:",count,"scores")


def exact_bin_stability():
    # Verify both the distributional identity and affine-threshold influence
    # identity in a small case; the analytic argument is for arbitrary n,J.
    n,J=3,2
    signs=list(product((-1,1),repeat=n))
    direct=Counter()
    for bins in product(range(J),repeat=n):
        for z in signs:
            for replacement in signs:
                other=tuple(replacement[t] if bins[t]==0 else z[t] for t in range(n))
                direct[(bins,z,other)]+=1
    paired=Counter()
    for bins in product(range(J),repeat=n):
        for u,v in product(signs,repeat=2):
            for xi in product((-1,1),repeat=J):
                z=tuple(u[t] if xi[bins[t]]==1 else v[t] for t in range(n))
                other=tuple((v[t] if xi[0]==1 else u[t]) if bins[t]==0 else z[t]
                            for t in range(n))
                paired[(bins,z,other)]+=1
    assert set(direct)==set(paired)
    assert all(paired[a]==2**J*direct[a] for a in direct)
    ns=0
    for weights in [(1,2,0),(-2,1,3),(1,-1,1),(0,0,0)]:
        for bias in (-1,0,1):
            p=F(sum(mult for (_,z,other),mult in direct.items()
                    if sign(dot(weights,z)-bias)!=sign(dot(weights,other)-bias)),
                sum(direct.values()))
            assert J*p*p<=1
            ns+=1
    for coeff in product((-2,-1,0,1,2),repeat=3):
        for bias in (-1,0,1):
            c=[abs(x) for x in coeff]
            total=F(0)
            for j in range(3):
                influence=F(sum(sign(dot(c,z)-bias)!=sign(dot(c,tuple(
                    -x if t==j else x for t,x in enumerate(z)))-bias)
                    for z in signs),len(signs))
                correlation=sum((sign(dot(c,z)-bias)*z[j] for z in signs),F(0))/len(signs)
                assert influence==correlation
                total+=influence
            assert total*total<=3
    print("random-bin resampling distribution:",len(direct),"atoms;",ns,"noise tests")


def independent_reference_event():
    # Exact event containment: never condition on matching actual activation.
    rows=[(F(1),F(2),F(-1)),(F(3),F(-2),F(1)),
          (F(-4),F(1),F(2)),(F(2),F(3),F(-3))]
    # Last coordinate is a positive denominator after including a fixed offset.
    offset=(F(4),F(1),F(12))
    count=0; matching_flips=0
    for outer in [(1,2),(1,-2)]:
        def vec(z):
            return tuple(offset[j]+sum(x*v[j] for x,v in zip(z,rows)) for j in range(3))
        def pattern(v):
            return tuple(x>0 for x in v[:2])
        def score(v):
            return outer[0]*relu(v[0])+outer[1]*relu(v[1])-F(3,4)*v[2]
        for S in ((),(1,),(2,3),(1,2,3)):
            for nuisance,ref in product(product((-1,1),repeat=3),repeat=2):
                plus=(1,)+nuisance; minus=(-1,)+nuisance
                reference=(1,)+tuple(ref[t-1] if t in S else nuisance[t-1]
                                      for t in range(1,4))
                p,n,r=map(vec,(plus,minus,reference))
                assert min(p[2],n[2],r[2])>0
                P=pattern(r)
                if pattern(p)==pattern(n)==P:
                    d=(outer[0]*int(P[0]),outer[1]*int(P[1]),F(-3,4))
                    assert dot(d,p)==score(p) and dot(d,n)==score(n)
                    if sign(score(p))!=sign(score(n)):
                        assert sign(dot(d,p))!=sign(dot(d,n))
                        matching_flips+=1
                count+=1
    assert matching_flips>0
    # Probability constants in the proof, with exact square roots by design.
    for k in (1,2,100,2**20):
        h=k+1
        assert F(4*h,100*h)+F(k,100*k)==F(1,20)
        assert F(3,4)-F(1,64)-F(1,32)==F(45,64)>F(2,3)
    print("reference-pattern event:",count,"cases;",matching_flips,"matching flips")


def size_biased_forcing():
    T,M=3,2
    P=list(permutations(range(T)))
    states=list(product(P,P,product((0,1),repeat=T)))
    n=len(states)
    def row(st,t):
        return (st[0][t],st[1][t],st[2][t])
    def ft(t,local):
        a,b,flag=local
        return F(flag*((a+2*b+t)%4),3)
    def X(st):
        return sum((ft(t,row(st,t)) for t in range(T)),F(0))
    def force(st,t,loc):
        outs=[]
        for axis in range(M):
            p=list(st[axis]); j=p.index(loc[axis])
            p[t],p[j]=p[j],p[t]
            outs.append(tuple(p))
        flags=list(st[2]);flags[t]=loc[2]
        return tuple(outs)+(tuple(flags),)
    # Exact preimage uniformity for every forced tuple/flag, plus exact
    # size-biased distribution after mixing over chosen positions and tuples.
    mu=sum(map(X,states),F(0))/n
    biased=defaultdict(F)
    forcings=0
    for t in range(T):
        for local in product(range(T),range(T),(0,1)):
            outputs=Counter(force(st,t,local) for st in states)
            fiber={st for st in states if row(st,t)==local}
            assert set(outputs)==fiber
            assert set(outputs.values())=={T**M*2} # two possible old flags
            mass=F(len(fiber),n)*ft(t,local)/mu
            for st in states:
                out=force(st,t,local)
                changed=sum(row(st,j)!=row(out,j) for j in range(T))
                assert changed<=M+1 and X(out)<=X(st)+M+1
            for st,count in outputs.items():
                biased[X(st)]+=mass*F(count,n)
            forcings+=1
    direct=defaultdict(F)
    for st in states:
        direct[X(st)]+=X(st)/(n*mu)
    assert {x:v for x,v in biased.items() if v}=={x:v for x,v in direct.items() if v}
    assert sum(biased.values())==1
    assert 1+1+F(1,2)+F(1,6)+F(1,24)>F(8,3)
    # Auxiliary rounding and independent flags, directly on permutations.
    for d in [(F(2,3),F(-1,4)),(F(7),F(2)),(F(0),F(0))]:
        for st in states:
            raw=[];rounded=[]
            for t in range(T):
                a,b,flag=row(st,t)
                x=flag*(a!=0)*min(F(1),dot(d,(a+1,b-t))**2)
                raw.append(x)
                rounded.append(F((T*x)//1,T))
            assert 0<=sum(raw)-sum(rounded)<=1
    print("permutation forcing:",forcings,"fibers;",n,"states; exact size-biased law")


def determinant(A):
    if len(A)==1:
        return A[0][0]
    return sum(((-1)**j*A[0][j]*determinant([r[:j]+r[j+1:] for r in A[1:]])
                for j in range(len(A))),F(0))


def max_volume_and_contrasts():
    # Finite maximum-volume directions of dimension 3; verify Cramer bounds
    # and target amplification for all candidate directions.
    D=[(F(1),F(0),F(0)),(F(0),F(1),F(0)),(F(0),F(0),F(1)),
       (F(3),F(1,2),F(-1)),(F(1),F(-2),F(2)),(F(-1),F(1),F(3,2)),
       (F(1,3),F(-1,2),F(7,3))]
    def matrix(cols):
        return [list(row) for row in zip(*cols)]
    basis=max(combinations(D,3),key=lambda B:abs(determinant(matrix(B))))
    det=determinant(matrix(basis));assert det
    for v in D:
        coeff=[]
        for j in range(3):
            cols=list(basis);cols[j]=v
            coeff.append(determinant(matrix(cols))/det)
        assert max(map(abs,coeff))<=1
        assert tuple(sum(c*b[j] for c,b in zip(coeff,basis)) for j in range(3))==v
        for target in [(F(2),F(1),F(0)),(F(-1),F(4),F(3))]:
            if dot(v,target):
                assert max(abs(3*dot(b,target)) for b in basis)>=abs(dot(v,target))
    # Local key-pair rank witness: the known exponential factors define
    # a linear map of (Vplus,Vminus,1), even under exact cancellation.
    gp=(F(3),F(-1));theta=F(4)
    Vp=(F(7),F(2));Vm=(F(3),F(-5))
    for kp,km in product(range(-2,3),repeat=2):
        ep,em=F(2)**kp,F(2)**km
        hidden=(ep*(dot(gp,Vp)-theta)-em*(dot(gp,Vm)-theta))/2
        denom=(ep-em)/2
        coeff=tuple(ep*x/2 for x in gp)+tuple(-em*x/2 for x in gp)+(theta*(em-ep)/2,)
        assert hidden==dot(coeff,Vp+Vm+(F(1),))
        assert denom==dot((0,0,0,0,(ep-em)/2),Vp+Vm+(F(1),))
    # Sampled block leverage in rank-one subspace, where target dominates.
    v=(F(2),F(1),F(1,2),F(1,2))
    norm=dot(v,v)
    trace0=(v[0]**2+v[1]**2)/norm
    trace1=(v[2]**2+v[3]**2)/norm
    assert trace0>=F(1,2) and trace0+trace1==1
    print("maximum-volume, local pair contrasts and sampled leverage: PASS")


def thresholds():
    for m in (16,17,32,96,256,512,2048,65536):
        k=4*m**4;h=k+1;J=(100*k)**2;L=(100*h)**2
        for M in (1,46,48,64,m*m,m**3):
            D=8*(M+1)*(h*(M+5)*m+64)
            U=J*(D+2*L+2); Q=h**3*U+h
            assert D<=176*m**11
            assert 2*L+2<=123*m**11
            assert U<2**26*m**19 and Q<2**34*m**31 and 384*Q<2**43*m**31
        if m>=96:
            assert 3*(20*m*m+64*m)<=62*m*m
    assert 12801**4<2**55
    assert F(29,32)-F(165,4*46)==F(7,736)
    assert F(29,32)-F(165,4*48)==F(3,64)
    assert F(29,32)-F(165,4*64)==F(67,256)>F(1,4)
    m=512
    assert 2**(m-105)>m**31*(m**4+1)
    m=65536
    assert 2**((7*m)//736)>2**43*m**31*(m**4+1)
    m=2048
    assert 2**(m//4)>2**43*m**31*(m**4+1)
    assert F(1,2)>F(35,512)
    assert F(7,1472)>F(35,65536)
    assert F(1,8)>F(35,2048)
    print("all explicit polynomial and geometric thresholds: PASS")


if __name__=="__main__":
    permutations_and_exact_relu()
    exact_bin_stability()
    independent_reference_event()
    size_biased_forcing()
    max_volume_and_contrasts()
    thresholds()
    print("Phase 9 targeted exact checks: PASS")
