#!/usr/bin/env python3
"""Exact, targeted Phase 6 arithmetic/coupling certificates.

No finite enumeration proves the general entropy or rank theorems. Those
are proved in phase6_report.md. This script checks constants and witnesses.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations, product, combinations


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def check_symmetry():
    T=3; p=(2,0,1); y=(0,1,1); u=1
    counts=Counter()
    for sigma in permutations(range(T)):
        for tau in permutations(range(T)):
            for mask in product((0,1), repeat=T):
                pp=[None]*T; yy=[None]*T
                for t in range(T):
                    pp[sigma[t]]=tau[p[t]]
                    yy[sigma[t]]=y[t]^mask[p[t]]
                assert yy[pp.index(tau[u])]^mask[u]==y[p.index(u)]
                counts[tuple(pp),tuple(yy),tau[u]]+=1
    assert len(counts)==6*8*3 and set(counts.values())=={2}
    return sum(counts.values())


def check_hidden_blocks():
    T=6; blocks=((0,1),(2,),(3,4),(5,))
    b_of={t:b for b,g in enumerate(blocks) for t in g}
    exceptions=[(),(0,),(1,3),(2,),(1,),(0,3)]
    s=2; q=F(1,s+1); g=q*(1-q)**s
    # Conditional on outside-exception target position: exact common
    # inclusion probability, including different numbers of exception blocks.
    count=0
    for u,t in product(range(T),repeat=2):
        actual=F(0)
        for mask in product((0,1),repeat=len(blocks)):
            probability=q**sum(mask)*(1-q)**(len(blocks)-sum(mask))
            if mask[b_of[t]] and all(not mask[b] for b in exceptions[u]):
                actual+=probability*(1-q)**(s-len(exceptions[u]))
        assert actual==(0 if b_of[t] in exceptions[u] else g)
        count+=1
    # Row-sparse singleton special case: good-count and error-thinning
    # identity on arbitrary permutation-dependent error pattern.
    T=4; ex=[(u,) for u in range(T)]; q=F(1,2); g=q*(1-q)
    total=F(0); weighted_error=F(0); original_error=0
    for pi in permutations(range(T)):
        for u in range(T):
            t=pi.index(u); error=int((pi[0]+u)%3==0)
            original_error+=error
            good=F(0)
            for mask in product((0,1),repeat=T):
                if mask[t] and not any(mask[i] for i in ex[u]):
                    good+=q**sum(mask)*(1-q)**(T-sum(mask))
            assert good==(0 if t==u else g)
            total+=good;weighted_error+=good*error
    assert total==24*g*(T-1)
    assert weighted_error<=g*original_error
    return count


def check_circulant():
    T=7; rho=F(T-1,T)
    c=(1-rho)/(1-rho**T)
    W=[[c*rho**((j-i)%T) for j in range(T)] for i in range(T)]
    assert all(sum(row)==1 and len(set(row))==T for row in W)
    assert all(sorted(row)==sorted(W[0]) for row in W)
    for i,j in product(range(T),repeat=2):
        assert W[i][j]-rho*W[(i+1)%T][j]==(1-rho)*(i==j)
    assert max(W[0])/min(W[0])<3
    return T*T


def check_centered_sort():
    T=4
    types=[0,0,1,1]
    c=[F(1),F(2),F(1,2),F(3)]
    W=[[F(1+((2*u+t*t+u*t)%7)) for t in range(T)] for u in range(T)]
    W=[[v/sum(row) for v in row] for row in W]
    def eta(t,a): return (-1)**(t*a+t+a)
    def mu(t,a): return (F(3*t+a,7),F(t-2*a,3))
    def d(g,a): return (F(g+a+1,2),F(2*g-a,5))
    def v(t,a,z): return tuple(x+z*c[t]*eta(t,a)*q for x,q in zip(mu(t,a),d(types[t],a)))
    count=0
    for u in range(T):
        sig=[i for g in (0,1) for i in sorted([t for t in range(T) if types[t]==g],
                                                 key=lambda t:W[u][t]*c[t])]
        assert all(types[t]==types[sig[t]] for t in range(T))
        transformed=set()
        for pi in permutations(range(T)):
            for z in product((-1,1),repeat=T):
                pp=[None]*T;zz=[None]*T
                for t,a in enumerate(pi):
                    pp[sig[t]]=a;zz[sig[t]]=eta(sig[t],a)*z[t]
                transformed.add((tuple(pp),tuple(zz)))
                orig=[sum(W[u][i]*v(i,pp[i],zz[i])[j] for i in range(T)) for j in range(2)]
                new=[sum(W[u][sig[t]]*(mu(sig[t],a)[j]+c[sig[t]]*z[t]*d(types[t],a)[j])
                         for t,a in enumerate(pi)) for j in range(2)]
                assert orig==new
                target=sig[pi.index(u)]
                assert zz[target]*eta(target,u)==z[pi.index(u)]
                count+=1
        assert len(transformed)==24*16
    return count


def check_k_blocks():
    sizes=[1,17,257,613]; T=sum(sizes)
    for K in (2,3,7):
        total_bad=0; total_blocks=0
        for n in sizes:
            B=min(n,16*K); q,r=divmod(n,B)
            blocks=[q+(j<r) for j in range(B)]
            # K distinct sorted real coefficient classes with uneven counts
            row=[F((i*K)//n+1,K) for i in range(n)]
            p=0; bad=0; nb=0
            for b in blocks:
                part=row[p:p+b];p+=b
                if len(set(part))>1:bad+=b;nb+=1
            assert p==n and nb<=K-1
            assert bad*8<=n
            total_bad+=bad;total_blocks+=B
        assert total_bad*8<=T and total_blocks<=16*K*len(sizes)
    return 3


def check_orbit_coupling():
    T=4
    # genuinely row-dependent centered directions, label-type maps,
    # baselines that can encode the label, and arbitrary full-support weights.
    def g(t,a):return (a+t*(a//2+1))%2
    def eta(t,a):return (-1)**(t+a*(t+1))
    def d(t,b):return (F(2*t+b+1,3),F(t-3*b,2))
    def mu(t,a):return (F(t+a,4),F(a*a-t,5))
    W=[[F(2+u+(t+1)**(1+u%2)) for t in range(T)] for u in range(T)]
    W=[[a/sum(row) for a in row] for row in W]
    fibers=defaultdict(list)
    for pi in permutations(range(T)):
        fibers[tuple(g(t,a) for t,a in enumerate(pi))].append(pi)
    tests=0
    for gamma,ps in fibers.items():
        for u in range(T):
            cond=defaultdict(list)
            for pi in ps:cond[pi.index(u)].append(pi)
            assert sum(map(len,cond.values()))==len(ps)
            for x in product((-1,1),repeat=T):
                signal=[sum(W[u][t]*d(t,gamma[t])[j]*x[t] for t in range(T)) for j in range(2)]
                for t,pps in cond.items():
                    for pi in pps:
                        z=[eta(i,a)*x[i] for i,a in enumerate(pi)]
                        off=[sum(W[u][i]*mu(i,a)[j] for i,a in enumerate(pi)) for j in range(2)]
                        old=[sum(W[u][i]*(mu(i,a)[j]+z[i]*eta(i,a)*d(i,g(i,a))[j])
                                 for i,a in enumerate(pi)) for j in range(2)]
                        assert old==[a+b for a,b in zip(off,signal)]
                        assert z[t]*eta(t,u)==x[t]
                        assert F(len(pps),len(ps))*F(1,len(pps))==F(1,len(ps))
                        tests+=1
    # Distinct unsigned differences can reveal all labels; no entropy upgrade
    # for free orbits. This is a genuine allowed word-sized coefficient map.
    assert len({tuple(a+1 for a in pi) for pi in permutations(range(T))})==24
    return len(fibers),tests


def check_mse_and_threshold_constants():
    # A small arbitrary rank-one coordinate; exact MSE identity on all pi,y,u.
    T=3
    W=[[F(1+u+t,3*u+6) for t in range(T)] for u in range(T)]
    assert all(sum(row)==1 for row in W)
    def d(t,a):return F((t+1)*(a+2),7)
    def C(t,u,a):return W[u][t]*F(u+1,2)*d(t,a)
    mse=F(0)
    for pi in permutations(range(T)):
        for z in product((-1,1),repeat=T):
            for u in range(T):
                out=sum(C(t,u,a)*z[t] for t,a in enumerate(pi))
                mse+=(out-z[pi.index(u)])**2
    mse/=6*8*T
    rhs=sum((C(t,u,a)-(u==a))**2 for t,u,a in product(range(T),repeat=3))/T**2
    assert mse==rhs and mse>=F(T-1,T)
    # Exact fourth moment and permutation second-moment estimates.
    coeff=[F(1,3),F(-2,5),F(7,11),F(4,3)]
    sums=[dot(coeff,z) for z in product((-1,1),repeat=len(coeff))]
    var=sum(s*s for s in sums)/len(sums)
    assert var==sum(c*c for c in coeff)
    assert sum(s**4 for s in sums)/len(sums)==3*var*var-2*sum(c**4 for c in coeff)
    A=[[F((3*i+5*j+i*j)%11,10) for j in range(4)] for i in range(4)]
    X=[sum(A[t][a] for t,a in enumerate(pi)) for pi in permutations(range(4))]
    mu=sum(X)/len(X)
    assert sum((x-mu)**2 for x in X)/len(X)<=mu+mu*mu/3
    # Check every conservative rational constant used in the proof.
    assert F(15,16)**2/6>F(7,48)
    assert 1-F(1,10)/F(7,48)-F(1,8)==F(53,280)>F(23,128)
    assert F(4,128)+F(4,2**16-1)<F(1,16)
    assert F(1,15)>F(1,32)
    assert 2048*65536==2**27
    assert F(1,4*65536)**2*65536==F(1,16*65536)
    return 6*8*T


def check_entropy_constants():
    assert 5**20<2**47       # h2(1/5)<3/4
    assert 7**35>2**96       # h2(1/8)<3/5
    assert 10**1000<2**470*9**900  # h2(1/10)<0.47
    assert (F(53,100)-F(1,20))/F(19,20)==F(48,95)>F(1,2)
    assert F(1,3)*F(7,8)*F(2,5)==F(7,60)
    assert F(7,60)/16/2==F(7,1920)
    assert 8*9==72


if __name__=="__main__":
    check_entropy_constants()
    print("PASS: symmetrization cases:",check_symmetry())
    print("PASS: exact hidden-block good-event probabilities:",check_hidden_blocks())
    print("PASS: full-rank circulant inverse-identity entries:",check_circulant())
    print("PASS: centered-type sorting coupling cases:",check_centered_sort())
    print("PASS: sorted K-value partition configurations:",check_k_blocks())
    fibers,tests=check_orbit_coupling()
    print("PASS: payload-orbit fibers and exact read couplings:",fibers,tests)
    print("PASS: exact MSE cases and threshold-converse constants:",check_mse_and_threshold_constants())
    print("Analytic proofs required; unrestricted arbitrary real W remains open.")
