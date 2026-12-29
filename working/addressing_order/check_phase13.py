#!/usr/bin/env python3
"""Focused exact certificates for Phase 13 (no float/external libraries).

Finite rational base-exponential variants check the cancellation identities;
continuous constants and all-size statements are proved in the memo.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb


def mean(xs):
    return sum(xs,F(0))/len(xs)


def dot(x,y):
    return sum((a*b for a,b in zip(x,y)),F(0))


def bank_rows(A):
    return tuple(zip(*A))


def conditional_leaveout():
    T=4;M=2;K=2;Ps=list(permutations(range(T)))
    Ss=list(combinations(range(T),K)); fibers=defaultdict(set)
    aq=Counter(); count=0
    for A in product(Ps,repeat=M):
        rows=bank_rows(A)
        for S in Ss:
            out=tuple(t for t in range(T) if t not in S)
            seed=(S,tuple(rows[t] for t in out))
            fibers[seed].add(tuple(rows[t] for t in S))
            for i in S:
                for j in range(M):
                    q=(j,A[j][i]);aq[(A,q)]+=1;count+=1
    assert len(set(aq.values()))==1 and next(iter(aq.values()))==comb(T-1,K-1)
    for (S,out),inside in fibers.items():
        U=[tuple(a for a in range(T) if a not in {row[j] for row in out}) for j in range(M)]
        expected={bank_rows(B) for B in product(*(list(permutations(a)) for a in U))}
        assert inside==expected and len(inside)==4
    print('conditional missing-set law:',count,'exact query/subset atoms;',len(fibers),'independent-bijection fibers')


def deletion_and_multihead():
    T=4; Ps=list(permutations(range(T))); cases=0
    for pi in Ps:
        b=[F(2)**(a-t) for t,a in enumerate(pi)]
        cand=[F((t+1)*(a+2)-5,3) for t,a in enumerate(pi)]
        c=[x*y for x,y in zip(b,cand)];Z=sum(b);q=sum(c)/Z;w=[x/Z for x in b]
        # Nonconstant local balanced baselines, full sums independent of pi.
        b0=[F(t+1,3)+F(a,4) for t,a in enumerate(pi)]
        c0=[F(t-2,5)-F(a,2) for t,a in enumerate(pi)]
        B0=sum(F(t+1,3) for t in range(T))+F(sum(range(T)),4)
        C0=sum(F(t-2,5) for t in range(T))-F(sum(range(T)),2)
        assert sum(b0)==B0 and sum(c0)==C0
        db=[x-y for x,y in zip(b,b0)];dc=[x-y for x,y in zip(c,c0)]
        e=[(abs(x)+abs(y-q*x))/Z for x,y in zip(db,dc)]
        for S in combinations(range(T),2):
            out=[t for t in range(T) if t not in S]
            qb=sum(c[t] for t in out)/sum(b[t] for t in out)
            assert q-qb==sum(w[t]*(cand[t]-q) for t in S)/(1-sum(w[t] for t in S))
            Zh=B0+sum(db[t] for t in out);Nh=C0+sum(dc[t] for t in out)
            assert Zh==Z-sum(db[t] for t in S)
            if Zh>0:
                assert q-Nh/Zh==sum(dc[t]-q*db[t] for t in S)/Zh
            if sum(e[t] for t in S)<=F(1,2):assert Zh>=Z/2 and abs(q-Nh/Zh)<=1
            cases+=1
        for i in range(T):
            subsets=[S for S in combinations(range(T),2) if i in S]
            assert mean([sum(e[t] for t in S if t!=i) for S in subsets])==(sum(e)-e[i])/3
    # Multihead difference with independent exact positive denominators.
    for S in combinations(range(4),2):
        ws=[(F(1,10),F(2,10),F(3,10),F(4,10)),(F(4,10),F(1,10),F(3,10),F(2,10))]
        Q=[(1,2,-3,4),(-4,3,2,1)];out=[t for t in range(4) if t not in S]
        mu=[dot(w,v) for w,v in zip(ws,Q)];muout=sum(sum(w[t]*v[t] for t in out)/sum(w[t] for t in out) for w,v in zip(ws,Q))
        rhs=sum(sum(w[t]*(v[t]-a) for t in S)/(1-sum(w[t] for t in S)) for w,v,a in zip(ws,Q,mu))
        assert sum(mu)-muout==rhs
    # Arbitrarily small individual score difference creates a nonzero
    # contrast in a mixed-head linear feature, deleted feature = zero.
    for T in (4,16,65536):
        base=1+F(1,T*T)
        c=base/(T-1+base)-F(1,T)
        assert c>0 and F(1,T)-F(1,T)==0
    # Max-volume basis weight bound, simple 2-D bank with both coordinates.
    keys=[(1,0),(0,1),(1,1),(-1,1)]
    for x in product(range(-3,4),repeat=2):assert max(abs(dot(x,k)) for k in keys)<=abs(x[0])+abs(x[1])
    # A centered spike has bounded row l1 and small first target weight,
    # yet deletion forced to include it changes steering by one.
    for T in (4,16,65536):
        target=F(T-1,T); other=-F(1,T)
        assert target+(T-1)*other==0
        assert target+(T-1)*abs(other)==2*target
        assert target>F(1,4) and F(1,T)<=F(1,4)
    print('leave-out ratios, fixed control variates, target nuisance expectation:',cases,'exact cases; multihead cancellation and raw target spike preserved')


def all_query_huge_gain():
    # Rational log-base variant of (13) with genuinely content-dependent
    # first weights B_q^(4t+h); use 4T(B_q-1) as candidate scale. We check
    # bounds by rational arithmetic, not approximated exponential signs.
    T=4;M=2;Ps=list(permutations(range(T)));queries=list(product(range(M),range(T)))
    base=1+F(1,64*T**3*len(queries));checked=0;seen_changes=[set() for _ in queries]
    for A in product(Ps[:8],Ps[::5]):
        rows=bank_rows(A);h=[1 if a[0]&1==0 else -1 for a in rows]
        expo=[4*(t+1)+h[t] for t in range(T)]
        assert len(set(expo))==T
        for n,(j,u) in enumerate(queries,1):
            z=base**n; delta=4*T*(z-1)
            assert 0<delta<F(2,T*T)
            b=[z**x for x in expo];Z=sum(b)
            # bit 2 (zero-based bit 1), independent of bit used for h
            sig=[(-1)**(((a[j]>>1)^(u>>1))&1) for a in rows]
            assert sum(sig)==0
            q2=sum(b[t]*sig[t]/delta for t in range(T))/Z
            seen_changes[n-1].add(q2)
            assert abs(q2)<=3 and all(1<=x<=1+3*delta for x in b)
            i=A[j].index(u)
            assert sig[i]==1 and b[i]/Z/delta>=F(T,4)
            assert sum(b[t]/Z/delta for t in range(T))>=F(T*T,2)
            # Balanced control variate gives exact bounded residual and
            # a legal target-containing all-positive deletion witness.
            e=[(abs(b[t]-1)+abs((b[t]-1)*(sig[t]/delta-q2)))/Z for t in range(T)]
            assert sum(e)<=4
            S=[t for t in range(T) if sig[t]==1];out=[t for t in range(T) if t not in S]
            qout=sum(b[t]*sig[t]/delta for t in out)/sum(b[t] for t in out)
            assert abs(qout)>=F(T,8)
            checked+=1
    assert all(len(s)>1 for s in seen_changes)
    # Exact Vandermonde on first T query indices has distinct positive bases.
    bases=[base**e for e in (3,9,11,17)]
    assert len(set(bases))==T and all(bases[i]<bases[j] for i,j in combinations(range(T),2))
    print('all-query huge-gain exact rational variants:',checked,'capped label-sensitive routes; every raw spike large, balanced residual small')


def rare_nonbalanced():
    # Rational variant of (14a), T=4, M=2. First weights B^t L^bad,
    # candidate scales L/B^t on allowed rows; all-input cap exactly verified.
    T=4; L=T*T; B=F(10001,10000); Ps=list(permutations(range(T)))
    low=0; totals=0; residuals={}
    for A in product(Ps,repeat=2):
        rows=bank_rows(A);allow=[t<2 and a[0]<2 and a[1]<2 for t,a in enumerate(rows)]
        bad=[t<2 and not allow[t] for t in range(T)]
        b=[B**(t+1)*L**bad[t] for t in range(T)]
        c=[L*(-1)**(t+sum(a)) if allow[t] else 0 for t,a in enumerate(rows)]
        Z=sum(b);q2=sum(c)/Z;assert abs(q2)<=1
        if all(allow[:2]):
            low+=1;assert q2==0 and Z<=2*T
            a=rows[0];residuals[a]=c[0]
        totals+=1
    assert F(low,totals)==F(1,comb(T,2)**2)
    assert residuals[0,0]-residuals[0,1]-residuals[1,0]+residuals[1,1]==4*L
    for u,v in product((F(-L),F(0),F(L)),repeat=2):
        g={a:x-u*a[0]-v*a[1] for a,x in residuals.items()}
        assert max(abs(x) for x in g.values())>=L
    print('rare optimized-innovation obstruction:',totals,'permutation banks,',low,'low-denominator completions, exact checkerboard difference')


def approximate_balanced():
    T=4;M=2; tuples=list(product(range(T),repeat=M));Ps=list(permutations(range(T)))
    # Deliberately enormous balanced offsets, modest nonbalanced local interaction.
    f={(t,a):F(10**8*(t-1)+10**7*(a[0]-a[1])+((3*t+2*a[0]+a[1])%7)*(a[0]-a[1]),3) for t in range(T) for a in tuples}
    # Remove deterministic full sum so A0 measures only actual range.
    sums=[sum(f[t,a] for t,a in enumerate(bank_rows(A))) for A in product(Ps,repeat=M)]
    mid=(max(sums)+min(sums))/2;A0=(max(sums)-min(sums))/2
    f={x:v-mid/T for x,v in f.items()}
    r=[mean([f[t,a] for a in tuples]) for t in range(T)];globalmean=mean(r)
    u=[[mean([f[t,a] for t in range(T) for a in tuples if a[j]==x])-globalmean for x in range(T)] for j in range(M)]
    g={(t,a):f[t,a]-r[t]-sum(u[j][a[j]] for j in range(M)) for t,a in f}
    assert all(mean([g[t,a] for a in tuples])==0 for t in range(T))
    assert max(map(abs,g.values()))<=4*A0*M
    assert sum(map(abs,g.values()))/len(tuples)<=8*A0*M
    # Exact disjoint-swap-cube range equals sum of pairwise differences.
    cases=0
    for A in product(Ps[:8],Ps[::5]):
        for j in range(M):
            base=bank_rows(A);dif=[];vals=[]
            pairs=((0,1),(2,3))
            for t,s in pairs:
                a=list(base[t]);b=list(base[s]);a[j],b[j]=b[j],a[j]
                dif.append(f[t,base[t]]+f[s,base[s]]-f[t,tuple(a)]-f[s,tuple(b)])
            for flags in product((0,1),repeat=2):
                rows=[list(a) for a in base]
                for flag,(t,s) in zip(flags,pairs):
                    if flag: rows[t][j],rows[s][j]=rows[s][j],rows[t][j]
                vals.append(sum(f[t,tuple(a)] for t,a in enumerate(rows)))
            assert max(vals)-min(vals)==sum(map(abs,dif))<=2*A0
            cases+=1
    # Independent-context bridge: exact edge marginals for rows and one
    # other-axis coordinate; product gives the M-axis law.
    bridge=defaultdict(F);contexts=list(product(range(T),repeat=2));mass=F(1,len(contexts)**2)
    for (t,b),(s,c) in product(contexts,repeat=2):
        rows=[x for x in range(T) if x not in (t,s)];labels=[x for x in range(T) if x not in (b,c)]
        for a,l in product(rows,labels):bridge[(t,b,a,l)]+=mass/F(len(rows)*len(labels))
    assert len(bridge)==(T*(T-1))**2 and set(bridge.values())=={F(1,(T*(T-1))**2)}
    # Balanced-canceling estimator, exact unbiasedness at selected local rows.
    checks=0
    for t,a in ((0,(0,0)),(1,(1,3)),(3,(2,2)),(2,(3,1))):
        vals=[]
        for b,ss in product(tuples,product(range(T),repeat=M)):
            h=f[t,a]-f[t,b];v=g[t,a]-g[t,b]
            for j,s in enumerate(ss):
                hybrid=list(b);hybrid[j]=a[j];hybrid=tuple(hybrid)
                h-=f[s,hybrid]-f[s,b];v-=g[s,hybrid]-g[s,b]
            assert h==v and abs(h)<=8*A0*M*(M+1)
            vals.append(h);checks+=1
        assert mean(vals)==g[t,a]
    print('balanced range and estimator:',cases,'swap cubes;',len(bridge),'exact bridge margins;',checks,'unbiased estimator atoms')


def exact_rank(rows):
    piv={}
    for row in rows:
        v=list(map(F,row))
        for i in sorted(piv):
            c=v[i]
            if c:v=[x-c*y for x,y in zip(v,piv[i])]
        if any(v):
            i=next(i for i,x in enumerate(v) if x)
            piv[i]=[x/v[i] for x in v]
    return len(piv)


def local_difference_rank():
    T=4;M=2;dv=1;qs=list(product(range(M),range(T)))
    tuples=list(product(range(T),repeat=M));t=1;b=(2,0);ss=(0,3)
    def V(t,a):return F((t+1)*(a[0]+1)*(a[1]+2),7)
    rows=[]
    for a in tuples:
        line=[]
        for i,q in enumerate(qs):
            w=[F(i+2)**u for u in range(T)];Z=sum(w)
            def f(t,a):return w[t]*(F(i+1,19)*V(t,a)+q[1])/Z
            h=f(t,a)-f(t,b)
            for j,s in enumerate(ss):
                k=list(b);k[j]=a[j]
                h-=f(s,tuple(k))-f(s,b)
            line.append(h)
        rows.append(line)
    assert exact_rank(rows)<=(M+1)*dv+1
    # Synthetic XOR key marks can reveal all axes despite the original
    # word's hiding every single label under uniform independent tuples.
    a=(0,3,2,1);b=(1,2,0,3)
    from functools import reduce
    from operator import xor
    z=reduce(xor,b,0); rec=[]
    for j in range(len(a)):
        h=list(b);h[j]=a[j];rec.append(reduce(xor,h,0)^z^b[j])
    assert tuple(rec)==a
    print('synthetic local rank and XOR key-mark information trap: exact')


def ceil_log(x):return (x-1).bit_length()


def finite_constants():
    assert 12801**4<2**55
    # Marked-transfer probability ledger.
    assert F(3,4)-F(1,16)-F(1,256)-F(2,4096)-F(1,64)>F(2,3)
    assert (25600**2)*8*102400*3<=2**51
    for m in (16,17,64,512,1024,2048,4096,8192):
        T=2**m;h=4*m**4+1;L0=(100*(8*m**4+1))**2;P=(800*m**4)**4
        for M in (1,1024,m*m,m**3):
            if M>m**3:continue
            for kappa in (m//8,m//2,m-1):
                K=2**kappa
                Ds=8*(M+1)*(ceil_log(M*K)+h*(M+5)*kappa+64)
                U=P*(Ds+162*L0+2)
                Up=max(h*h*U,4*(M+1)*(ceil_log(M*K*h)+64));Q=h*(2*Up+1)
                assert Ds<=2**8*m**11 and U<=2**68*m**27 and Up<=2**74*m**35 and Q<=2**78*m**39
        if m>=512:
            assert F(2**51*m**35,T)<=F(1,1024)
            assert F(12800*m**5,2**(m//2))<=F(1,32)
        if m>=1024:
            assert (F(5,2)+F(55*m,2*1024))/F(45*m,64)<F(1,16)
            assert F(1+200*m,2**(m//4))<=F(1,4)
            assert F((2**(m//2)-1)*(1+200*m),T-1)<=F(1,1024)
        if m>=2048:
            assert F(106,m)<F(1,16)
            assert F(3*m*m*2**((5*m+7)//8),2**((3*m)//4))<=F(1,4)
            assert F(6*m*m,2**(m//4))<=F(1,1024)
    for m in range(8192,8200):assert 2**(m//8-126)>m**43
    assert F(13,32)-F(165,4*1024)>F(1,3)
    for m in range(4096,4099):assert 2**(m//3-91)>m**43
    for m in (2048,2049):assert 2**(m//2-90)>m**43
    # Monotonicity even under conservative integer floors by residue class.
    assert F(1,8)*8192*F(2,3)>43 and F(1,3)*4096*F(2,3)>43 and F(1,2)*2048*F(2,3)>43
    print('fixed-axis geometry, multihead gain, spike and finite thresholds: PASS')


if __name__=='__main__':
    conditional_leaveout()
    deletion_and_multihead()
    all_query_huge_gain()
    rare_nonbalanced()
    approximate_balanced()
    local_difference_rank()
    finite_constants()
    print('Phase 13 targeted exact certificates: PASS')
