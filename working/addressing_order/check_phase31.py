#!/usr/bin/env python3
"""Exact certificates for Phase 31. No numerical simulation dependencies."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial, isqrt
from random import Random


def ceil_sqrt(n):
    r = isqrt(n)
    return r + (r*r != n)


def round_frac(x):
    return (2*x.numerator + x.denominator) // (2*x.denominator)


def leakage():
    # Tier 2: fixed unordered suffix label set, pointer sequence injective
    # when residues are distinct. General residue fibers have size <= 2^N.
    T, N = 8, 4
    for U in combinations(range(T), N):
        fibers = Counter(tuple(u % N for u in p) for p in permutations(U))
        assert sum(fibers.values()) == factorial(N)
        assert max(fibers.values()) <= 2**N
        if U == tuple(range(N)):
            assert len(fibers) == factorial(N)
    # Tier 1: all match positions for queried first-half labels are encoded,
    # sentinel 0 if no nonsentinel causal match.
    for U in combinations(range(T), N-1):
        k = sum(u < N for u in U)
        enc = set()
        remaining = [u for u in range(T) if u not in U]
        for perm in permutations(U):
            prefix = (remaining[0],) + perm
            for suf in permutations(remaining[1:]):
                labels = prefix+suf
                ptr = tuple(next((s for s in range(1,N+u+1)
                                  if labels[s] == u), 0) for u in range(N))
                injection = tuple(ptr[u] for u in U if u < N)
                assert injection == tuple(labels.index(u) for u in U if u < N)
                enc.add(injection)
        assert len(enc) == factorial(N-1)//factorial(N-1-k)
    assert sum(sum(u<N for u in U) for U in combinations(range(T),N-1)) == (N-1)*comb(T,N-1)//2

    # Direct-page screen: local positional guesses, fixed independent other axis.
    for choices in combinations(range(N),2):
        hit=sum(p.index(0) in choices for p in permutations(range(N)))
        assert hit==2*factorial(N-1)==12
    assert sum(p.index(0)==0 for p in permutations(range(N)))==6
    # Same F=2, but a label-dependent hub of degree Theta(T).
    for p in permutations(range(4)):
        hub = p.index(0)
        refs = [(t,hub) for t in range(4,8)]
        assert sum(hub in r for r in refs)==4
    # Worst-case mark is per slot F*(m+1)/M; not per record.
    for m in (16,32,128):
        assert Q(m*(m+1),m**3) <= Q(2,m)
        assert 1 < Q(m*(m+1),m**2) < 2
        assert m*m < Q(m**4*(m+1),m**3)


def hash_int(key, masks, bias):
    return sum((((key & a).bit_count() & 1) ^ ((bias >> i)&1)) << i
               for i,a in enumerate(masks))


def hash_family():
    # Actual 3-wise binary-affine uniformity, 3 input bits -> 2 output bits.
    hs = [(a,b,c) for a in range(8) for b in range(8) for c in range(4)]
    for triple in combinations(range(8),3):
        counts = Counter(tuple(hash_int(x,(a,b),c) for x in triple)
                         for a,b,c in hs)
        assert len(counts)==4**3 and set(counts.values())=={4}
    # Conditional collision mean/variance for a target in a two-bin block.
    # Conditional probability is exact, including pairwise independence.
    for target in range(8):
        others = [x for x in range(8) if x != target]
        for bit in (0,1):
            vals = []
            for a,c in product(range(8),range(2)):
                if hash_int(target,(a,),c)==bit:
                    vals.append(sum(hash_int(x,(a,),c)==bit for x in others))
            mean = Q(sum(vals),len(vals))
            var = Q(sum((v-mean)**2 for v in vals),len(vals))
            assert mean==Q(7,2) and var==Q(7,4)


def intervals(T):
    m=T.bit_length()-1
    assert T==2**m
    out=[range(T-2**(m-j),T-2**(m-j-1)) for j in range(m)]
    out.append(range(T-1,T))
    assert [t for I in out for t in I]==list(range(T))
    return out


def oracle_directory(axes, payload, masks, bias, cap, J):
    # Simulates exact rounded bit copies and arbitrary fixed half-blend.
    # Position belongs to the raw field, and that field is never modified.
    M,T=len(axes),len(axes[0])
    m=T.bit_length()-1
    C=T//J
    blocks=intervals(T)
    raw=[(t,tuple((j,axes[j][t],payload[j][t]) for j in range(M))) for t in range(T)]
    arc=[None]*T
    pointers=[None]*T
    def h(j,u):return hash_int((j<<m)|u,masks,bias)
    for j,B in enumerate(blocks):
        for t in B:
            if j==0:
                page=[]
                ptr=[]
            else:
                prev=blocks[j-1]
                bb=len(B); v=t-B.start
                ptr=[s for s in prev if any(h(ax,u)%bb==v for ax,u,_ in raw[s][1])][:cap]
                # Padding was a real self read but its raw source is not in prev.
                copied=[]
                for s in ptr+[t]*(cap-len(ptr)):
                    if s//C < t//C:
                        assert arc[s][0] == raw[s]
                        # Blending equal raw fields is exact.
                        copied.append(arc[s][0])
                    else:
                        assert s<=t
                        copied.append(raw[s])
                page=[packet for s,ps in copied if s in prev for packet in ps
                      if h(packet[0],packet[1])%bb==v][:cap]
                assert len(page)==len(set(page))
            pointers[t]=tuple(ptr)
            arc[t]=(raw[t],tuple(page))
    # Every directory packet is real and no false label is ever created.
    for t,row in enumerate(arc):
        assert row[0]==raw[t]
        assert all(packet in {pp for _,ps in raw for pp in ps} for packet in row[1])
    for ax,u in product(range(M),range(T)):
        s=axes[ax].index(u)
        js=next(j for j,I in enumerate(blocks) if s in I)
        seen=[packet for B in blocks[1:] for packet in arc[B.start+h(ax,u)%len(B)][1]
              if packet[:2]==(ax,u)]
        seen.extend(packet for packet in raw[-1][1] if packet[:2]==(ax,u))
        assert len(seen)<=1
        if seen: assert seen[0][2]==payload[ax][s]
        if js==len(blocks)-1:
            assert seen
        else:
            B=blocks[js]; B2=blocks[js+1]
            true_load=sum(h(a,v)%len(B2)==h(ax,u)%len(B2)
                          for t in B for a,v,_ in raw[t][1])
            if true_load<=cap: assert seen
    return pointers,arc


def escape_screen():
    payload=((0,1,0,1),(1,0,1,0))
    # Exhaust independent permutations, including poor routing seeds.
    for axes in product(permutations(range(4)),repeat=2):
        for cap in (1,4):
            p1,a1=oracle_directory(axes,payload,(3,5),1,cap,1)
            p2,a2=oracle_directory(axes,payload,(3,5),1,cap,2)
            assert p1==p2 and a1==a2
    rng=Random(31)
    for _ in range(40):
        axes=tuple(tuple(rng.sample(range(8),8)) for _ in range(3))
        payload=tuple(tuple(rng.randrange(2) for _ in range(8)) for _ in axes)
        masks=tuple(rng.randrange(32) for _ in range(3))
        bias=rng.randrange(8)
        for cap in (2,12):
            p1,a1=oracle_directory(axes,payload,masks,bias,cap,1)
            for J in (2,4):
                p2,a2=oracle_directory(axes,payload,masks,bias,cap,J)
                assert p1==p2 and a1==a2


# refs carry type R (raw), A (committed); a seam uses both if wanted.
def refs_for(t,C,s):
    if s//C==t//C:
        return [('R',s)]
    if s//C==t//C-1:
        return [('R',s),('A',s)]
    return [('A',s)]


def graph(labels,C,H=2,k=2,mode='both',frontier=None):
    T=len(labels)
    lists=[]
    allrefs=[]
    for t in range(T):
        # exact small integer scores, many ties, position tie-break fixed
        heads=[]
        r=[('R',t)]
        for h in range(H):
            q=(t+h*3 if mode=='key' else labels[t]+h*3)
            order=sorted(range(t+1),key=lambda s: (abs((s if mode=='query' else labels[s])-q),s))
            heads.append(order)
            count=k if frontier is None else min(len(order),frontier)
            for s in order[:count]: r.extend(refs_for(t,C,s))
        lists.append(heads)
        allrefs.append(tuple(r))
    return allrefs,lists


def deps(refs,target):
    # target maps raw positions to group IDs; all other raw positions frozen.
    D=[]
    for t,rs in enumerate(refs):
        d=set()
        for ty,s in rs:
            if ty=='R':
                if s in target:d.add(target[s])
            else:
                assert s<t
                d.update(D[s])
        D.append(d)
    I={g:{t for t,d in enumerate(D) if g in d} for g in set(target.values())}
    return D,I


def skeleton(refs,active):
    return [(('R',t),) if t in active else rs for t,rs in enumerate(refs)]


def envelope(rank,C,active,group,k):
    out=[]
    for t,heads in enumerate(rank):
        r=[('R',t)]
        if t not in active:
            for order in heads:
                outside=[s for s in order if s not in active][:k]
                r.extend(z for s in outside for z in refs_for(t,C,s))
                for s in order:
                    if s not in group: continue
                    if sum(v not in active for v in order[:order.index(s)])<k:
                        r.extend(refs_for(t,C,s))
        out.append(tuple(r))
    return out


def values(refs,C,labels,bits,marked=None):
    # Exact arbitrary nonlinear writer, with raw labels and payload.
    # Selected raw fields and committed data used; no intra-chunk commit reads.
    vals=[]
    for t,rs in enumerate(refs):
        if marked is not None and t not in marked:
            vals.append(None); continue
        inputs=[]
        for ty,s in rs:
            if ty=='R':
                assert labels[s] is not None and bits[s] is not None
                inputs.append(3*labels[s]+bits[s])
            else:
                assert s//C<t//C and vals[s] is not None
                inputs.append(vals[s])
        vals.append((sum((j+1)*v for j,v in enumerate(inputs))**2+7*t)%997)
    return vals


def closure(refs,rows):
    seen=set(rows); todo=list(rows)
    while todo:
        t=todo.pop()
        for ty,s in refs[t]:
            if ty=='A' and s not in seen:
                seen.add(s);todo.append(s)
    return seen


def adaptive_isolation():
    rng=Random(88)
    exercised=Counter()
    # Exact finite test, both scalar and block samples, all lag choices.
    T=16
    for C in (4,8,16):
        for b in (1,2):
            for kchunk in range(T//C):
                start=kchunk*C
                target={s:(s-start)//b for s in range(start,start+C)}
                group_ids=sorted(set(target.values()))
                for trial in range(12):
                    labels=tuple(rng.sample(range(T),T))
                    for mode in ('query','key','both'):
                        refs,rank=graph(labels,C,H=1,k=1,mode=mode)
                        D,I=deps(refs,target)
                        F=3 # own + raw/committed seam
                        a=T//C-kchunk
                        assert all(len(v)<=F**a for v in D)
                        assert sum(map(len,I.values()))<=a*C*F**a
                        for S in combinations(group_ids,min(2,len(group_ids))):
                            active={s for s,g in target.items() if g in S}
                            sk=skeleton(refs,active)
                            _,Is=deps(sk,target)
                            good=[g for g in S if all(not I[g]&I[j] for j in S if j!=g)]
                            for g in good:
                                exercised[(mode,b,C)] += 1
                                assert Is[g]==I[g]
                                group={s for s in active if target[s]==g}
                                env=envelope(rank,C,active,group,1)
                                _,Ie=deps(env,target)
                                assert I[g]<=Ie[g]
                                # Any selected actual pointer after deleting
                                # competitors remains in the outside/solo rank.
                                assert all(not set(rs)&{('R',s) for s in active-group}
                                           for t,rs in enumerate(env) if t in Ie[g])
                                # Prefix event: use small test expansion length 5.
                                prefix_ok=all(len(order)<=5 or any(s not in active for s in order[:5])
                                              for heads in rank for order in heads)
                                if prefix_ok:
                                    ex,_=graph(labels,C,H=1,k=1,mode=mode,frontier=5)
                                    _,Ix=deps(ex,target)
                                    assert Ie[g]<=Ix[g]
                                # Independent counterfactual local reconstruction;
                                # hidden sampled labels/payloads must not be read.
                                needed=closure(refs,I[g])
                                Btree=sum(F**j for j in range(a))
                                # Earlier frozen writers may also occur in this
                                # closure, so only charge nodes from target/later.
                                assert sum(t>=start for t in needed)<=len(I[g])*Btree
                                for z in (0,1):
                                    bits=[(s+trial)%2 for s in range(T)]
                                    for s in group:bits[s]=z
                                    full=values(refs,C,labels,bits)
                                    lm=[v if s not in active-group else None for s,v in enumerate(labels)]
                                    bm=[v if s not in active-group else None for s,v in enumerate(bits)]
                                    part=values(refs,C,lm,bm,needed)
                                    assert all(full[t]==part[t] for t in I[g])
                                # Alter every other sampled label (synthetic test,
                                # not requiring permutation): local envelope fixed
                                # since it excludes all those competitors.
                                alt=tuple((labels[s]+19) if s in active-group else labels[s] for s in range(T))
                                _,rank2=graph(alt,C,H=1,k=1,mode=mode)
                                env2=envelope(rank2,C,active,group,1)
                                _,Ie2=deps(env2,target)
                                assert Ie2[g]==Ie[g]
                            # Good clusters do not share a writer at all.
                            assert all(not I[g]&I[j] for g,j in combinations(good,2))
    assert all(exercised[(mode,b,C)]>0 for mode in ('query','key','both')
               for b in (1,2) for C in (4,8,16))

    # A clean sample counterexample to conditioning a graph-selected class:
    # actual graph with broadcast hub selected by label. Compute precise
    # expected isolation probability for every sample; compare union bound.
    N=8
    for hub in range(N):
        I=[{g} for g in range(N)]
        I[hub].update(range(N))
        for n in (2,3):
            for g in range(N):
                nb={h for h in range(N) if h!=g and I[h]&I[g]}
                samples=[S for S in combinations(range(N),n) if g in S]
                fail=sum(any(h in nb for h in S) for S in samples)
                assert Q(fail,len(samples))<=Q((n-1)*len(nb),N-1)

    # Exact without-replacement rank-prefix inclusion bound for grouped
    # positions (block sampling, not falsely independent row sampling).
    for G in range(3,9):
        for n in range(1,G):
            for r in range(1,n+1):
                inc=Q(comb(G-r,n-r),comb(G,n))
                assert inc<=Q(n,G)**r


def hybrid_rectangle():
    # Two good groups, one frozen bad group. State requests are public
    # and a second contribution may use the previous global summary.
    # Bad offset is not supplied by the good individual contributions.
    cubes=list(product(range(2),repeat=3))
    def trace(x,y,bad):
        raw=(sum(x),sum(y),bad)
        msg1=(x[0],y[0])
        S=bad+sum(msg1)
        msg2=((x[1]+S*x[2])%3,(y[2]+S*y[1])%3)
        U=bad*2+sum(msg2)
        return raw,msg1,S,msg2,U
    assert trace((0,0,0),(0,0,0),0)[1]==trace((0,0,0),(0,0,0),1)[1]
    assert trace((0,0,0),(0,0,0),0)[2]!=trace((0,0,0),(0,0,0),1)[2]
    # Small exact entropy-deficit check with a nontrivial 2-bit transcript
    # per 4-bit cube; aggregate state may include the frozen bad offset.
    four=list(product(range(2),repeat=4))
    for bad in (0,1):
        fibers=defaultdict(set)
        for x,y in product(four,repeat=2):
            m0=(sum(x)%2,sum(y)%2)
            state=bad+sum(m0)
            m1=((x[0]+state*x[1])%2,(y[2]+state*y[3])%2)
            fibers[(m0,state,m1)].add((x,y))
        # H(X|transcript)>=b-Bmsg by exact product of fiber sizes;
        # a uniformly weighted world contributes log2 |F_g|.
        products=[1,1]
        for pairs in fibers.values():
            X={x for x,_ in pairs}; Y={y for _,y in pairs}
            assert pairs==set(product(X,Y))
            for g,n in enumerate((len(X),len(Y))):
                products[g]*=n**len(pairs)
        for v in products: assert v>=2**((4-2)*len(four)**2)
    for bad in (0,1,2):
        fibers=defaultdict(set)
        for x,y in product(cubes,repeat=2):fibers[trace(x,y,bad)].add((x,y))
        for tr,pairs in fibers.items():
            X={x for x,_ in pairs};Y={y for _,y in pairs}
            assert pairs==set(product(X,Y))
            # Independent local reconstruction of the local transcript fibers
            raw,msg1,S,msg2,U=tr
            assert X=={x for x in cubes if sum(x)==raw[0] and x[0]==msg1[0] and (x[1]+S*x[2])%3==msg2[0]}
            assert Y=={y for y in cubes if sum(y)==raw[1] and y[0]==msg1[1] and (y[2]+S*y[1])%3==msg2[1]}


def augmented():
    # Two good groups, each with multiple affected rows; one fixed offset
    # row with a score level that need not appear in either marked cluster.
    # Both counterfactual key/score choices depend on the group orientation.
    outside=((7,3),(11,5))
    bank=((((1,2),(2,-1)),((2,4),(3,6))),
          (((3,5),),((1,-2),)))
    levels=(1,2,3)
    for x in product(range(2),repeat=2):
        rows=sum((bank[g][x[g]] for g in range(2)),())
        counts={a:sum(1 for s,v in rows if s==a) for a in levels}
        vals={a:sum(v for s,v in rows if s==a) for a in levels}
        Z=sum(s for s,v in outside)+sum(a*counts[a] for a in levels)
        N=sum(s*v for s,v in outside)+sum(a*vals[a] for a in levels)
        direct=outside+rows
        assert Q(N,Z)==Q(sum(a*v for a,v in direct),sum(a for a,v in direct))
        Qgrid=256
        quant=lambda s:round_frac(Q(s*Qgrid,Z))
        assert sum(quant(a)*v for a,v in direct)==sum(quant(a)*v for a,v in outside)+sum(quant(a)*vals[a] for a in levels)


def thresholds():
    # Positional/sentinel code existence, scores and rounding margins.
    assert Q(17,16)**8<2
    assert Q(8,3)**4>48
    for m in (96,128,2048,8192,32768,262144):
        assert 5*(2*m-1)>8*m
        assert 47*Q(m,8)>4*m
        assert 47*Q(2*m,8)>11*m
        assert 47*(Q(2*m-1,8)-(m+7)//8)>4*m
        assert Q(8,3)**11>2**11
        for M in (m*m,m**3):
            K=2*M+1+ceil_sqrt(128*M)
            assert K<=3*M and K+1<=4*M
            assert m+(M-1).bit_length()+2<=2*m
            assert M*(m+1)+m+K*2*m<=9*M*m
            assert 9*M*m<=5*m**5
            assert 2*M*64<=128*M
        assert 10*m+32<=12*m
        assert 2*m*(10*m+32)<=24*m*m
        assert m*m*(5*m**5+2*m)*(2*(10*m+32)+m+4)<2**8*m**8
    # Exact bit-length resource inequalities: no floating logarithms.
    for m in (2048,8192,32768):
        F=8*m**7
        H=L=F
        dv=5*m**5
        b=2**29*m**15
        assert F<=2**m
        assert 2**25*(F+1)*m**8<=b
        assert 16*b*m*F==2**36*m**23
        assert H*H*L*L*(dv+1)**3<=2**21*m**43
        assert (200*4*m**30)**8<=2**80*m**240
        assert 1+(200*(1+4*m**30))**2<=2**23*m**60
        assert 2*m**3*b*(200*(1+4*m**30))**2+1<=2**24*b*m**63
        assert H*dv+1<=2**4*m**37
        assert Q(1+4*b*2*m*(10*m+32),m*m*b)+Q(1,32768)+1<=98
        assert 9+8*(98+1)==801
        # Sample floor and arbitrary-pointer mark budget (small explicit sizes).
        for a,f,B in product((1,2,3),(2,3,8),(1,4)):
            G=f**a; R=32*a*B*G
            tree=sum(f**j for j in range(a))
            assert tree<=2*f**(a-1)
            assert 1+R*(m+1)+R*tree*(f+1)*(m+3)<=2**8*a*B*f**(2*a)*m
            sample_den=2048*a*B*B*G*G
            assert sample_den==64*R*G*B
            for n in (1,128,1000):
                C=(n+1)*sample_den-1
                assert C//sample_den==n and C<=2*sample_den*n
    # All thresholds compare A+B log2 m + rho*m < m/2 or m-log2 m.
    # At these powers of two all log computations are exact.
    def endpoint(m,A,B,ratio,target=Q(1,2),subtract_log=0):
        log=m.bit_length()-1
        assert m==2**log
        assert A+(B+subtract_log)*log+ratio*m<target*m
        # Monotone for all larger m, ln2>1/2.
        assert (target-ratio)*m>2*(B+subtract_log)
    endpoint(8192,905+2+18+87,49+42+45,Q(0)) # finite hybrid a=2
    endpoint(32768,1000+2+5*29+6*36,468+5*15+6*23,Q(0)) # exact hybrid a=2
    endpoint(32768,1145,623,Q(39,400),Q(1),1) # first half
    endpoint(8192,2201,52,Q(0)) # arbitrary DAG M=m^3,F<=m
    endpoint(8192,530,52,Q(1,8)) # arbitrary DAG M=m^2,F<=m/128
    endpoint(32768,1108,471,Q(0)) # arbitrary DAG exact F<=m
    endpoint(32768,596,477,Q(1,8)) # matched oracle fan-in Theta(M)
    endpoint(32768,599,477,Q(1,8)) # half-region variant
    for M in (32768**2,32768**3):
        m=32768; F=M//4096
        w=1+32*F*(m+1)+2*2*m*(10*m+32)
        assert Q(M+w,(M+7)//8)<=400+Q(m,8)
        assert F<M

    endpoint(262144,83+49217+21+6,52,Q(0)) # general affected keys, finite basis F<=4m
    endpoint(262144,196+49200+6,471,Q(0)) # exact affected keys
    assert Q(99,100)*Q(29,32)-Q(1,5)-Q(25,1000)>Q(64,100)
    assert (Q(99,100)*Q(15,16)-Q(1,5)-Q(1,4))/Q(3,4)>Q(42,100)
    assert (Q(64,100)-Q(1,4)-Q(4,64))/2>Q(1,8)
    # 1/32 high, 1/32 collision, 1/32 rank failure.
    assert 1-Q(3,32)==Q(29,32)


if __name__ == '__main__':
    leakage()
    hash_family()
    escape_screen()
    adaptive_isolation()
    hybrid_rectangle()
    augmented()
    thresholds()
    print('Phase 31: PASS — adaptive leakage, causal oracle directory, sample isolation, local rank envelopes, transcript, capacity thresholds')
