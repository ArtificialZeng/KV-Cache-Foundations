"""Lean exact certificates for Phase 20; standard library only."""
from collections import defaultdict, Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import isqrt
import random


def round_grid(x,step=F(1),tie_up=True):
    q=x/step
    n=q.numerator//q.denominator
    d=q-n
    return step*(n+int(d>F(1,2) or (d==F(1,2) and tie_up)))


def colors(T,b,raw,endpoints,Fcap,prefix=None):
    G=T//b
    if prefix is None:
        prefix=T
    I=[set() for _ in range(G)]
    for t in range(T):
        # positions numbered 0..T-1; endpoint e is prefix length
        groups={t//b}|{s//b for s in raw[t]}|{(e-1)//b for e in endpoints[t] if e}
        assert len(groups)<=Fcap
        for g in groups:
            I[g].add(t)
    assert sum(map(len,I))<=T*Fcap
    high={g for g in range(G) if len(I[g])>8*b*Fcap}
    assert len(high)*8<=G
    low=[g for g in range(G) if g not in high]
    adj={g:{h for h in low if h!=g and I[g]&I[h]} for g in low}
    assert all(len(n)<=8*b*Fcap*(Fcap-1) for n in adj.values())
    q0=8*b*Fcap*(Fcap-1)+1
    c={}
    groups=defaultdict(list)
    for g in low:
        bad={c[h] for h in adj[g] if h in c}
        color=next(k for k in range(q0) if k not in bad)
        c[g]=color
        if (g+1)*b<=prefix:
            groups[color].append(g)
    retained=[s for s in groups.values() if 8*q0*len(s)>=G]
    if prefix//b>=7*G/8:
        assert 8*sum(map(len,retained))>=5*G
    for group in retained:
        assert all(not I[g]&I[h] for g,h in combinations(group,2))
    return I,retained


def graph_tests():
    rng=random.Random(2020)
    cases=0
    for T in (32,64):
        for b in (1,2,4):
            for D,J in ((0,0),(1,0),(3,0),(1,2),(3,2)):
                raw=[rng.sample(list(range(t+1)),min(D,t+1)) for t in range(T)]
                ends=[rng.sample(list(range(t+2)),min(J,t+2)) for t in range(T)]
                for prefix in (T,7*T//8):
                    colors(T,b,raw,ends,D+J+1,prefix)
                    cases+=1
    # Actual star hub plus copy/past-state conflicts.
    T=64;b=4
    raw=[[0] if t else [] for t in range(T)]
    ends=[[t+1, max(0,t-4)] for t in range(T)]
    I,ret=colors(T,b,raw,ends,4)
    assert len(I[0])==T
    # pure user-suggested 4D hub threshold, exact edge/self count
    D=1
    I=[{s}|{t for t in range(T) if t!=s and s in raw[t]} for s in range(T)]
    low=[s for s in range(T) if len(I[s])-1<=4*D]
    assert len(low)>3*T//4
    assert all(sum(bool(I[s]&I[u]) for u in low if u!=s)<=(4*D+1)*D for s in low)
    print(f"Hub pruning, block coloring, prefix retention: {cases+1} cases PASS")


def weighted_selection():
    T=8
    classes=[[(0,1,2),(3,4,5)],[(0,2,4,6),(1,3,5)]]
    direct=defaultdict(F)
    elig=sum(len(c) for cs in classes for c in cs)
    for R,cs in enumerate(classes):
        for j,c in enumerate(cs):
            for t in c:
                direct[(R,j,t)]+=F(1,elig)
    staged=defaultdict(F)
    for R,cs in enumerate(classes):
        count=sum(map(len,cs))
        for j,c in enumerate(cs):
            for t in c:
                staged[R,j,t]+=F(count,elig)*F(len(c),count)*F(1,len(c))
    assert direct==staged and sum(direct.values())==1
    # Seed-dependent selected-failure set: all inputs have error 1/T,
    # conditioning on selected target makes error 1.
    p_error=F(1,T)
    p_selected=F(1,T)
    assert p_error/p_selected==1
    # Conditional eligibility budget: 5/8 fraction, two flips + disagreement.
    assert F(99,100)-2*F(8,5)*F(1,10)==F(67,100)
    assert F(64,100)-F(1,4)-F(4,128)>F(1,4)
    print("Seed-weighted selection, per-input error pitfall and good-event budget PASS")


def hybrid_states():
    # Four contiguous blocks, two state coordinates, and copy edges to
    # preceding group. Color the *groups*, not individual source positions.
    T,b=16,4
    raw=[[t-4] if t>=4 else [] for t in range(T)]
    ends=[[t+1,max(0,t-3)] for t in range(T)]
    I,ret=colors(T,b,raw,ends,4)
    assert any(len(c)>=2 for c in ret)
    cases=0
    for chosen in ret:
        observed={}
        for orient in product((0,1),repeat=len(chosen)):
            bits=[]
            choice=dict(zip(chosen,orient))
            for g in range(T//b):
                x=(0,0,1,1) if choice.get(g,0)==0 else (1,1,0,0)
                bits.extend(x)
            S=[(0,0)]
            for s,x in enumerate(bits):
                u,v=S[-1]
                S.append((u+x,v+(s%2)*x))
            assert all(S[e]==(e//2,e//4) for e in range(0,T+1,b))
            for t in range(T):
                deps=[g for g in chosen if t in I[g]]
                assert len(deps)<=1
                ref=sum(bits[s] for s in raw[t])
                u,v=S[ends[t][0]];a,c=S[ends[t][1]]
                # arbitrary nonlinear writer of mixed observations.
                value=(ref+bits[t]+u-a)**2+3*(v-c)
                key=(t,tuple(choice[g] for g in deps))
                assert key not in observed or observed[key]==value
                observed[key]=value
                cases+=1
    # Coloring individual sources first is insufficient:
    # same row could receive a copy from A and partial state from B.
    xor={(x,y):x^y for x,y in product((0,1),repeat=2)}
    assert xor[0,0]+xor[1,1]!=xor[0,1]+xor[1,0]
    print(f"Sparse+state endpoint orientation reset: {cases} local row checks; naive hybrid overlap counterexample PASS")


def rank(A):
    C=[list(map(F,row)) for row in A];r=0
    for j in range(len(C[0])):
        i=next((i for i in range(r,len(C)) if C[i][j]),None)
        if i is None: continue
        C[r],C[i]=C[i],C[r]
        p=C[r][j]; C[r]=[x/p for x in C[r]]
        for i in range(r+1,len(C)):
            p=C[i][j]
            if p: C[i]=[x-p*y for x,y in zip(C[i],C[r])]
        r+=1
        if r==len(C):break
    return r


def odd_windows():
    cases=0
    for l in (3,5):
        B=2
        big=F(2**16)
        weights=[big]*l+[F(1)]*3
        Z=sum(weights)
        tail=3/Z
        assert 2*B*tail<F(1,2*l)
        for vals in product((-B,0,B),repeat=l):
            mean=F(sum(vals),l)
            gap=abs(mean-(mean.numerator//mean.denominator+F(1,2)))
            assert gap>=F(1,2*l)
            for outside in (-B,B):
                exact=(big*sum(vals)+3*outside)/Z
                assert round_grid(exact)==round_grid(mean)
                cases+=1
        # Three distinct window codes with rational large score gaps.
        A=[[big if i==j else F(1) for j in range(3)] for i in range(3)]
        assert rank(A)==3
    # Exact rational analogue of a tiny positional Vandermonde
    # perturbation times a fixed heavy-window column factor.
    T,N,l=12,6,3
    bases=[1+F(t,T**12) for t in range(N+1,T+1)]
    C=[F(2**24) if s<l else F(1) for s in range(T)]
    W=[]
    for t,base in zip(range(N+1,T+1),bases):
        un=[C[s]*base**s for s in range(t)]
        weights=[v/sum(un) for v in un]
        W.append(weights[:N])
        for vals in product((-2,0,2),repeat=l):
            for outside in (-2,2):
                y=sum(weights[s]*(vals[s] if s<l else outside) for s in range(t))
                assert round_grid(y)==round_grid(F(sum(vals),l))
    assert rank(W)==N
    for k in (1,2,3):
        for rr in combinations(range(N),k):
            for cc in combinations(range(N),k):
                assert rank([[W[i][j] for j in cc] for i in rr])==k
    # Tiny tails (two high equal weights) select opposite half-grid cells.
    T=8
    big=2**40
    tail=F(1,2*big+T-2)
    assert tail<F(1,2*T*4)
    o0=F(big,2*big+T-2)
    o1=F(big+T-2,2*big+T-2)
    assert o0<F(1,2)<o1 and round_grid(o0)==0 and round_grid(o1)==1
    print(f"Dense odd-window rounding: {cases} extremal cases; full-rank perturbed odd window and exact tiny-tail tie PASS")


def vandermonde_rigidity():
    minors=0
    for N in (4,5):
        T=2*N
        bases=[1+F(t,T**4) for t in range(N+1,T+1)]
        W=[[b**s/sum(b**i for i in range(1,t+1)) for s in range(1,N+1)]
           for t,b in zip(range(N+1,T+1),bases)]
        for k in range(1,N+1):
            for rows in combinations(range(N),k):
                for cols in combinations(range(N),k):
                    assert rank([[W[i][j] for j in cols] for i in rows])==k
                    minors+=1
    rng=random.Random(21)
    runs=0
    for N,D,J in ((32,1,1),(64,2,2),(128,2,3)):
        k=isqrt(N//(2*(D+J+1)))
        assert k>=2
        for trial in range(8):
            excluded=set();cuts=set()
            for _ in range(k):
                excluded.update(rng.sample(list(range(N)),D))
                cuts.update(rng.sample(list(range(1,N)),J))
            seg=[];segments=[]
            for c in range(N):
                if c in cuts or c in excluded:
                    if seg:segments.append(seg);seg=[]
                if c not in excluded:seg.append(c)
            if seg:segments.append(seg)
            S=max(segments,key=len)
            assert len(S)>=k and not set(S)&excluded
            assert all(all((s<c)==(S[0]<c) for s in S) for c in cuts)
            bases=[1+F(t,(2*N)**4) for t in range(N+1,N+k+1)]
            assert rank([[b**s for s in S[:k]] for b in bases])==k
            runs+=1
    # Actual midpoint sign using positive distinct powers.
    T=16;a=T//4;b=1+F(1,T**3)
    w=[b**s for s in range(1,T+1)]
    Z=sum(w)
    suffix=[i%2 for i in range(T//2)]
    lo=[1]*a+[0]*a+suffix
    hi=[0]*a+[1]*a+suffix
    assert sum(lo)==sum(hi)==T//2
    assert sum(v*x for v,x in zip(w,lo))/Z<F(1,2)
    assert sum(v*x for v,x in zip(w,hi))/Z>F(1,2)
    print(f"Vandermonde rigidity: {minors} nonsingular minors, {runs} sparse/snapshot-free runs; midpoint PASS")


def constants():
    assert 3**22<2**35
    for m in (96,97,512,8192,16384,32768):
        T,p=2**m,10*m+32
        # Raw-copy and odd-window margin: 2^(32-9m/2)<1/(2 sqrt(T)).
        assert 2**33 < 2**(4*m)
        assert 2**68 < 2**(7*m)
        C=1<<((m**6-1).bit_length())
        bp=1<<(m.bit_length()-1)
        Cbal=1<<(m//2)
        M=m**3
        Ppage=64*M*m
        K=1+M+isqrt(Ppage)+(isqrt(Ppage)**2<Ppage)
        wpage=m+(M-1).bit_length()+2
        dv=M*(m+1)+m*K*wpage
        assert K<=2*m**3 and wpage<=2*m and dv<=5*m**5
        assert C<=2*m**6 and C%bp==0 and Cbal%bp==0
        assert T-m*C>=3*bp and T-m*Cbal>=3*bp
        assert F(m*Cbal+2*bp,T)<F(1,64)
        HpreA=C+2*m;HpreP=bp+2*m
        HdecA=2*C+2*m;HdecP=3*m+m*C+2*bp
        assert HpreA<=3*m**6 and HpreP<=3*m
        assert HdecA<=5*m**6 and HdecP<=3*m**7
        assert dv<C and dv<T//C and dv<Cbal and dv<T//Cbal
        assert 64*(max(HdecA,HdecP)*dv+(3*m*K+m*C+2*bp+2*C)*(wpage+1)+1)<m**30
        assert 64*(3*m*dv+3*m*K*(wpage+1)+1)<m**30
        if m<512:
            continue
        b=1<<((2**24*m**9-1).bit_length())
        assert b<=2**25*m**9 and b.bit_length()+1<=m
        B0=m*m*5*m**5*(2*p+b.bit_length()+1)
        assert B0<=115*m**8 and b>=2**16*B0
        Fcap=8*m**7
        Rin=8*b*Fcap
        q0=8*b*Fcap*(Fcap-1)+1
        assert Rin<=2**31*m**16 and q0<=2**35*m**23
        H,k1,l=8*m**7,m**30,4
        h=H*k1+1;P=(200*l*k1)**(2*l)
        L=(200*(l*k1+1))**2
        assert h<=9*m**37 and P<=2**80*m**240 and L<=2**22*m**60
        nmin=F(T,8*b*q0*P)
        Dstar=2*M*b*L+1
        assert nmin>=F(T,2**143*m**272)
        assert Dstar<=2**49*m**72
        assert 2*Rin*5*m**5+1<=2**35*m**21
        if m>=8192:
            assert nmin>=max(128,32*Dstar)
            n=(nmin.numerator+2*nmin.denominator-1)//(2*nmin.denominator)
            k=n//(8*Dstar)
            assert k>=F(T,2**197*m**344) and F(n,k)<=2**53*m**72
            assert T>2**715*m**534
        assert F(2*m*p,m*m)<=24
        assert F(2*8*4*m*2*m*p,m**3)<=1536
        if m>=32768:
            assert T>2**12619*m**534
    assert 8193**534<2*8192**534
    assert 32769**534<2*32768**534
    # prefix-uncovered bounds decrease along parity subsequences
    assert F(98*2**49+2*64,2**98)<F(96*2**48+2*64,2**96)
    print("Matched Phase 15 resources/full-prefix horizons and explicit width constants PASS")


if __name__=="__main__":
    graph_tests()
    weighted_selection()
    hybrid_states()
    odd_windows()
    vandermonde_rigidity()
    constants()
    print("Phase 20: all targeted exact certificates PASS")
