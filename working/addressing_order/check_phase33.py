#!/usr/bin/env python3
"""Exact standard-library certificates for Phase 33 (no approximate rank tests)."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial, isqrt
from random import Random


def nearest(x):
    return (2*x.numerator+x.denominator)//(2*x.denominator)


def feedback_countermodels():
    mux=lambda x,a,b:(1-x)*a+x*b
    assert mux(1,0,1)-mux(1,0,0)-mux(0,0,1)+mux(0,0,0)==1
    # Exact rational dense softmax analogue: selecting a different query
    # changes coefficients of the second observation.
    weights=((4,1,1,1),(1,4,1,1))
    second=lambda x,a,b:Q(weights[x][0]*a+weights[x][1]*b,sum(weights[x]))
    assert second(1,0,1)-second(1,0,0)-second(0,0,1)+second(0,0,0)==Q(3,7)
    fiber=[(x,y) for x,y in product((0,1),repeat=2) if x+y==1]
    assert fiber==[(0,1),(1,0)]
    assert Q(sum(x*y for x,y in fiber),len(fiber))-Q(1,2)**2==-Q(1,4)
    # Dense-first can predict WITHOUT ever selecting the target row in
    # its later copy: first sum and one exact nuisance copy suffice.
    for x,y in product(range(2),repeat=2):
        read1=x+y; read2=y
        assert read1-read2==x
    # Genuine payload-dependent key countermodel to 'both executions must
    # hit target': target bit 1 selects itself, bit 0 selects sentinel.
    hits=[]
    for x in (0,1):
        ks=[2*x,1,0,0]; vals=[x,0,0,0]
        winner=max(range(4),key=lambda t:(ks[t],-t))
        assert vals[winner]==x
        hits.append(winner==0)
    assert hits==[False,True]
    # Exact physical gap and score cap for this two-key witness.
    for m in (16,96,2048,8192):
        q=isqrt((16*m)**2*2*m)
        assert (15*m)**2*2*m<q*q<=(16*m)**2*2*m
        assert 2*16*m<100*m


def analog_and_pointer_screen():
    # Rational powers cleared onto a single integer denominator.
    for T in (4,8,16):
        a,b=2*T+1,2*T
        weights=[a**j*b**(T-1-j) for j in range(T)]
        sums={sum(w*x for w,x in zip(weights,bits))
              for bits in product(range(2),repeat=T)}
        assert len(sums)==2**T
        if T==16:
            den=sum(weights)
            rounded={nearest(Q(s*T**4,den)) for s in sums}
            assert len(rounded)<len(sums)
        assert (0+sum(weights)) in sums
    # Inverse permutation pointer chase: exact uniform cycle lengths.
    T=7
    counts=Counter()
    for p in permutations(range(T)):
        u=0;cur=u;k=0
        while True:
            k+=1
            if p[cur]==u:break
            cur=p[cur]
            assert k<T
        assert cur==p.index(u)
        counts[k]+=1
    assert set(counts.values())=={factorial(T-1)}
    for k in range(1,T+1):
        assert Q(sum(counts[j] for j in range(1,k+1)),factorial(T))==Q(k,T)
    # Independent hash bucket collision exact formula.
    for r,N in ((2,4),(3,3),(4,4)):
        empty=sum(0 not in s for s in product(range(r),repeat=N))
        assert Q(empty,r**N)==Q(r-1,r)**N
    for m in (16,96,128,2048):
        assert (5*(2*m-1))>8*m
        assert 94*Q(2*m-1,16)>11*m
        assert 2**m>4*m+1


def rounds(T,C,L):
    for start in range(0,T,C):
        for e in range(1,L+1):
            yield [(t,e) for t in range(start,start+C)]


def graph(T,C,L,labels=None,adaptive=False):
    """Public or label-only copy graph; all parent refs are actual."""
    refs={}
    for layer in rounds(T,C,L):
        for t,e in layer:
            own=(t,e-1)
            start=(t//C)*C
            cand=[(s,e-1 if s//C==t//C else L) for s in range(t+1)]
            if adaptive:
                # A label-selected reference; payload never affects refs.
                pick=cand[(labels[t][0]+e+t)%len(cand)]
            else:
                # Sparse public paths, including old committed refs at seams.
                s=t-(1 if t%3==1 else 0)
                if t==start and start and e==1:s=t-1
                pick=(s,e-1 if s//C==t//C else L)
            refs[t,e]=(own,pick)
    return refs


def dependencies(T,C,L,refs,target):
    D={(t,0):({t} if t in target else set()) for t in range(T)}
    R={(t,0):{t} for t in range(T)}
    for layer in rounds(T,C,L):
        for v in layer:
            D[v]=set().union(*(D[p] for p in refs[v]))
            R[v]=set().union(*(R[p] for p in refs[v]))
    G=[D[t,L] for t in range(T)]
    I={s:{t for t,d in enumerate(G) if s in d} for s in target}
    return G,I,[R[t,L] for t in range(T)]


def make_words(labels,bits,raw_deps):
    return [tuple((s,labels[s],bits[s]) for s in sorted(D)) for D in raw_deps]


def value_feature(word):
    return (sum((t+1)*x[0] for t,x,b in word)%17,
            sum((t+1)*b for t,x,b in word)%19,
            sum(sum(x)+b for t,x,b in word)%23)


def make_keys(words,mode):
    if mode=='pos':
        return [(t,0) for t in range(len(words))]
    if mode=='label':
        return [(sum(l[0] for _,l,_ in W)%17,t) for t,W in enumerate(words)]
    return [(sum(l[0]+2*b for _,l,b in W)%17,t) for t,W in enumerate(words)]


def rank_query(keys,q):
    # Actual finite scores with deterministic tie. Feedback can choose q
    # based on all prior words, not restricted to fixed query list.
    a,b=q
    return max(range(len(keys)),key=lambda t:(a*keys[t][0]+b*keys[t][1],-t))


def adaptive_copy(keys,words,j,u,steps,initial=0):
    """Toy arbitrary signed queries on shared bank, retaining prior words."""
    T=len(keys); read=[]; state=(u+initial)%31
    pred=initial%2
    for r in range(steps):
        q=((state%5)-2,((state//3)%5)-2)
        t=rank_query(keys,q)
        W=words[t];read.append(t)
        match=[b for _,a,b in W if a[j]==u]
        if match:return match[0],read
        state=(state+sum(a[j]+2*b+t0 for t0,a,b in W)+7*r)%31
        pred=(pred+sum(b for _,_,b in W))%2
    return pred,read


def erasure_sim(keys,public_words,D,S,good,j,u,steps,initial=0):
    """Identical actual key bank, unknown values never read."""
    state=(u+initial)%31;pred=initial%2;read=[]
    for r in range(steps):
        q=((state%5)-2,((state//3)%5)-2)
        t=rank_query(keys,q);read.append(t)
        er=D[t]&S
        if er:
            if len(er)==1 and next(iter(er)) in good:
                return ('loc',next(iter(er))),read
            return ('fail',None),read
        W=public_words[t]
        assert W is not None
        match=[b for _,a,b in W if a[j]==u]
        if match:return ('pred',match[0]),read
        state=(state+sum(a[j]+2*b+t0 for t0,a,b in W)+7*r)%31
        pred=(pred+sum(b for _,_,b in W))%2
    return ('pred',pred),read


def first_erasure_check():
    rng=Random(330)
    T=8
    exercised=Counter()
    for C,L in ((8,0),(4,1),(8,2),(4,2)):
        for mode in ('pos','label','payload'):
            for _ in range(25):
                labels=list(zip(rng.sample(range(T),T),rng.sample(range(T),T)))
                bits=[rng.randrange(2) for _ in range(T)]
                target=set(range(T-C,T)) if L else set(range(T))
                refs=graph(T,C,L,labels,adaptive=bool(L and mode!='pos'))
                D,I,R=dependencies(T,C,L,refs,target)
                words=make_words(labels,bits,R);keys=make_keys(words,mode)
                G=max(1,2**L)
                assert all(len(d)<=G for d in D)
                for j in range(2):
                    for g in target:
                        u=labels[g][j]; K=3
                        pred,path=adaptive_copy(keys,words,j,u,K)
                        # Both-correct opposite-target worlds imply one actual hit.
                        flip=list(bits);flip[g]^=1
                        W2=make_words(labels,flip,R);K2=make_keys(W2,mode)
                        p2,path2=adaptive_copy(K2,W2,j,u,K)
                        hit=bool(set(path)&I[g]);hit2=bool(set(path2)&I[g])
                        if pred==bits[g] and p2==flip[g]:
                            assert hit or hit2
                            if mode!='payload':assert hit and hit2
                        for S0 in combinations(target,min(2,len(target))):
                            S=set(S0)
                            if g not in S:continue
                            good={v for v in S if all(not(I[v]&I[w]) for w in S-{v})}
                            public=[W if not(D[t]&S) else None for t,W in enumerate(words)]
                            ans,sp=erasure_sim(keys,public,D,S,good,j,u,K)
                            assert sp==path[:len(sp)]
                            detour=any(D[t]&(S-{g}) for t in path)
                            if hit and g in good and not detour:
                                assert ans==('loc',g)
                                exercised[mode]+=1
                            if not any(D[t]&S for t in path):
                                assert ans==('pred',pred)
                        # Exact target-conditioned detour probability bound.
                        other=target-{g}
                        Qset=set().union(*(D[t] for t in path))-{g}
                        if other:
                            failures=sum(v in Qset for v in other)
                            assert Q(failures,len(other))<=Q(K*G,len(other))
    assert all(exercised[t]>0 for t in ('pos','label','payload'))


def pair_orientation_distribution():
    # Full two-axis permutation bank + fair payload marginals. Two
    # disjoint ordered pairs; label-swapping AND associated-bit flipping.
    T=4;pairs=((0,1),(2,3))
    counts=Counter()
    for axes in product(permutations(range(T)),repeat=2):
        A=list(zip(*axes))
        for y in product((0,1),repeat=T):
            for x in product((0,1),repeat=2):
                B=list(A);z=list(y)
                for g,(p,q) in enumerate(pairs):
                    for b,s in enumerate((p,q)):
                        dest=(p,q)[b^x[g]]
                        B[dest]=A[s];z[dest]=y[s]^x[g]
                        for j in range(2):
                            assert B[dest][j]==A[s][j]
                assert all(sorted(B[t][j] for t in range(T))==list(range(T)) for j in range(2))
                counts[(tuple(B),tuple(z))]+=1
    assert len(counts)==factorial(T)**2*2**T and set(counts.values())=={4}
    # One good + one bad pair keeps the same distribution; bad unused coin.
    # Verify by permutation of records and independent XOR operation.
    for p in permutations(range(4)):
        for y in product(range(2),repeat=4):
            B=(p[1],p[0],p[2],p[3]);z=(1-y[1],1-y[0],y[2],y[3])
            assert (B[1],B[0],B[2],B[3])==p
            assert (1-z[1],1-z[0],z[2],z[3])==y


def dense_menu(words):
    """One public fixed dense integer basis on positional keys.
    include some payload-sensitive features."""
    feat=[value_feature(W) for W in words]
    return tuple(sum((t+1)*f[j] for t,f in enumerate(feat)) for j in range(3))


def mixed_actual(words,keys,menu,j,u,steps):
    # Dense vector influences query AND final payload; if found, correct.
    initial=sum(menu)%31
    return adaptive_copy(keys,words,j,u,steps,initial)


def mixed_sim(keys,words,D,S,menu,j,u,steps):
    # stop on any erased raw ancestry, even a bad pair. The public
    # simulator never guesses an unknown word.
    public=[W if not(D[t]&S) else None for t,W in enumerate(words)]
    # Unlike Theorem B, raw locator (not pair ownership) needed. Use every
    # sampled raw slot as eligible for a singleton label.
    return erasure_sim(keys,public,D,S,S,j,u,steps,sum(menu)%31)


def mixed_pair_checks():
    rng=Random(331)
    exercised=Counter()
    T=8
    for C,L in ((8,0),(4,1),(8,2)):
        refs=graph(T,C,L)
        target=set(range(T))
        D,I,R=dependencies(T,C,L,refs,target)
        for _ in range(10):
            A=list(zip(rng.sample(range(T),T),rng.sample(range(T),T)))
            y=[rng.randrange(2) for _ in range(T)]
            for S0 in combinations(range(T),4):
                S=set(S0)
                pairs=(S0[:2],S0[2:])
                good_raw={g for g in S if all(not(I[g]&I[h]) for h in S-{g})}
                good=[k for k,p in enumerate(pairs) if set(p)<=good_raw]
                # Orient good pairs only, bad fixed.
                menus={}
                for x in product((0,1),repeat=len(good)):
                    B=list(A);z=list(y);ori=dict(zip(good,x))
                    for k,p in enumerate(pairs):
                        s=ori.get(k,0)
                        for b,t in enumerate(p):
                            dest=p[b^s];B[dest]=A[t];z[dest]=y[t]^s
                    W=make_words(B,z,R);keys=make_keys(W,'pos')
                    mn=dense_menu(W);menus[x]=mn
                    for k,p in enumerate(pairs):
                        if k not in good:continue
                        for b,t in enumerate(p):
                            g=p[b^ori[k]]
                            for j in (0,1):
                                u=A[t][j]
                                assert B[g][j]==u and z[g]==(y[t]^ori[k])
                                pred,path=mixed_actual(W,keys,mn,j,u,3)
                                ans,sp=mixed_sim(keys,W,D,S,mn,j,u,3)
                                assert sp==path[:len(sp)]
                                detour=any(D[v]&(S-{g}) for v in path)
                                if not detour and pred==z[g]:
                                    if ans[0]=='pred':
                                        assert ans[1]==z[g]
                                        est=ans[1]^y[t]
                                    else:
                                        assert ans==('loc',g)
                                        est=p.index(ans[1])^b
                                    assert est==ori[k]
                                    exercised[ans[0]]+=1
                # Fixed dense menu is additive over GOOD pair coins, even
                # with nonlinear local feature extraction per archive row.
                base=menus[(0,)*len(good)]
                diff=[tuple(a-b for a,b in zip(menus[tuple(int(i==k) for i in range(len(good)))],base))
                      for k in range(len(good))]
                for x,mn in menus.items():
                    recon=tuple(base[r]+sum(x[k]*diff[k][r] for k in range(len(good))) for r in range(len(base)))
                    assert recon==mn
    assert sum(exercised.values())>0 and exercised['loc']>0
    # Explicit dense-only payload-success branch: no copy intersects sample.
    # One dense sum of a target bit and an outside bit; known outside fetch
    # yields target, while location is never selected.
    for x,y in product(range(2),repeat=2):
        assert (x+y)-y==x


def menu_unroll():
    # Exact rational dense weights for two fixed candidate scores with
    # payload-dependent key words. Both denominators differ along x.
    T=4
    for bits in product(range(2),repeat=T):
        keys=[2*t+bits[t] for t in range(T)]
        vals=[b+t for t,b in enumerate(bits)]
        def obs(q):
            weights=[Q(2)**(q*k) for k in keys]
            return sum(w*v for w,v in zip(weights,vals))/sum(weights)
        first=obs(0)
        q1=1 if first>=Q(2) else -1
        second=obs(q1)
        q2=-q1 if second>=first else 0
        third=obs(q2)
        # Fixed public menu contains exactly the candidate readings.
        menu={q:obs(q) for q in (-1,0,1)}
        a=menu[0];b=menu[1 if a>=2 else -1]
        q1p=1 if a>=2 else -1
        c=menu[-q1p if b>=a else 0]
        assert (a,b,c)==(first,second,third)


def key_fiber_and_partition():
    # Tiny representative fiber: two axes, each permutation of four slots,
    # per-position key equal to parity of sum of the two labels.
    b=4; fibers=defaultdict(list)
    for a0,a1 in product(permutations(range(b)),repeat=2):
        A=tuple(zip(a0,a1))
        key=tuple((x+y)%2 for x,y in A)
        fibers[key].append(A)
    # Exact two-draw coupling has uniformly weighted each marginal;
    # keys preserved and target-position collision = sum p_i^2.
    for key,F in fibers.items():
        for j,u in product(range(2),range(b)):
            loc=Counter(next(t for t in range(b) if A[t][j]==u) for A in F)
            col=sum(Q(v,len(F))**2 for v in loc.values())
            assert col<=Q(max(loc.values()),len(F))
        for A in F[:2]:
            for B in F[-2:]:
                assert tuple((x+y)%2 for x,y in A)==tuple((x+y)%2 for x,y in B)
                for y,x in product(range(2),repeat=2):
                    actual=A if x==0 else B
                    bits=[y^x]*b
                    for j,u in product(range(2),range(b)):
                        p0=next(t for t in range(b) if A[t][j]==u)
                        p1=next(t for t in range(b) if B[t][j]==u)
                        target=next(t for t in range(b) if actual[t][j]==u)
                        assert target==(p0,p1)[x]
                        assert bits[target]^y==x
                        if p0!=p1:assert (p0,p1).index(target)==x
    # Uniform partition posterior conditioned on balanced actual bit
    # vector. Ordered partitions induced by permutations; group-bit vector
    # each equally likely, same probability of a compatible partition.
    N=8;b=2;g=0;patterns=[]
    for p in permutations(range(N)):
        if any((p[i]<N//2)!=(p[i+1]<N//2) for i in range(0,N,2)):continue
        groups=tuple(p[i:i+2] for i in range(0,N,2))
        patterns.append(groups)
    assert patterns
    for t in range(1,N):
        hit=sum(any(g in group and t in group for group in P) for P in patterns)
        assert Q(hit,len(patterns))==(Q(1,3) if t<N//2 else Q(0))
    # Conditioning on sampled target group has same likelihood per partition;
    # every distinct outside group chosen with exact probability (h-1)/(G-1).
    P=patterns[0];G=len(P);ig=next(i for i,v in enumerate(P) if g in v)
    for h in (1,2,3):
        samples=[S for S in combinations(range(G),h) if ig in S]
        for j in range(G):
            if j==ig:continue
            assert Q(sum(j in S for S in samples),len(samples))==Q(h-1,G-1)


def threshold_checks():
    assert Q(17,16)**8<2 and Q(8,3)**11>2**11
    # Copy target hit, sample bad and detour loss; exact strict constants.
    assert Q(2,5)-Q(1,32)-Q(1,64)-Q(1,128)>Q(1,3)
    p=1-Q(1,10)-Q(1,16)-Q(1,64)
    assert 2*p-1>Q(64,100)
    assert (2*p-1-Q(1,4))/Q(3,4)>Q(42,100)
    assert Q(29,32)-Q(1,5)-Q(4,100)>Q(64,100)
    assert Q(15,16)-2*(Q(1,10)+Q(1,32))>Q(67,100)
    for G,K in product((1,2,8,32),(1,2,15,100)):
        D=2**14*G*G+2**8*K*G
        R=128*G
        assert Q(4*G,R)<=Q(1,32)
        assert Q(2*R*G,D)<=Q(1,64)
        assert Q(2*K*G,D)<=Q(1,128)
        assert D<=2**14*G*(G+K)
        D1=2**15*G*G+2**8*K*G;R1=256*G
        assert Q(4*G,R1)<=Q(1,64)
        assert Q(2*R1*G,D1)<=Q(1,64)
        assert Q(2*K*G,D1)<=Q(1,64)
        assert 4*D1<=2**18*G*(G+K)
    # Static and mixed threshold exponent products.
    assert 27*128<4096
    assert 9+64+217+2==292
    assert 292+8192+12+9+7==8512
    assert 2*(1-Q(1,10)-Q(4,128))-1>Q(73,100)
    assert 24+3*25==99
    assert 18+64+11+25<=120
    assert 120+12+9+7==148
    assert 28+15+3+3+14==63
    assert 87+609+27==723
    assert 42+15+3+3==63
    assert 13+22+6+21+11+28+14<=120
    assert 17+12+14+5+17==65
    for m in (96,2048,8192,32768):
        pword=10*m+32;F=8*m**7;dv=5*m**5
        assert pword<=12*m and 2*m*pword<=24*m*m
        if m>=2048:
            U=8*m**7;Kc=8*m**7;ell=(100*Kc)**2
            D=2*m**3*ell+1
            assert D<=2**22*m**17 and 1+ell<=2**21*m**14
            assert U*dv+1<=2**6*m**12
        for M in (m*m,m**3):
            for L in (0,1,2,16):
                w=1+(L+2)*2*m*pword
                assert 3*Q(w,M)<=147+72*L
                wstar=1+(L+3)*2*m*pword
                beta=1+Q(wstar,M)
                assert beta<=2+24*(L+3)
                assert 9+8*(2+24*(L+3)+1)==609+192*L
                assert Q(M+wstar,(M+7)//8)<=592+192*L
        r=m.bit_length()-1;R=2**r;q=(m-3+r-1)//r
        assert q<=m//2 and R*q<=m*m
        # Batching threshold (4) suffices for total read work.
        base=8+5*R*q+3*R
        for L,tau in product((1,2,4),(0,1,3)):
            if q<=(tau+1)*L:continue
            powr=R**((tau+1)*L)
            work=2*base+10
            C=Q(work*powr,2*R*q*q)
            assert base+Q(R*q*q*C,powr)<=work
    # All logarithms evaluated at powers of 2; derivative monotonicity
    # certified using ln2>1/2 as in report.
    def endpoint(m,A,B,rho,target=Q(1,2),slack=0):
        ell=m.bit_length()-1;assert 2**ell==m
        assert A+B*ell+rho*m<target*m-slack
        assert (target-rho)*m>2*B
    endpoint(2048,106,14,Q(0))
    endpoint(2048,148,63,Q(0))
    endpoint(32768,8512,63,Q(0),Q(1),slack=1)
    endpoint(8192,723,63,Q(72,400)+Q(1,8),slack=1)
    endpoint(8192,148,63,Q(24,400),slack=1)
    endpoint(8192,180,14,Q(34,400),slack=1)
    endpoint(8192,712,65,Q(78,400),slack=1)
    endpoint(8192,37,22,Q(9,128),slack=1)
    for m in (8192,32768):
        M=m**3;F=m*m//4096; pword=10*m+32
        w=1+4*F*2*m*pword+2*m+2+2*m*pword
        assert Q(w,M)<=2+Q(3*m,128)


if __name__=='__main__':
    feedback_countermodels()
    analog_and_pointer_screen()
    first_erasure_check()
    pair_orientation_distribution()
    mixed_pair_checks()
    menu_unroll()
    key_fiber_and_partition()
    threshold_checks()
    print('Phase 33: PASS — adaptive mux, exact channel, first-erasure search, mixed pair orientation, fixed-menu unroll, joint thresholds')
