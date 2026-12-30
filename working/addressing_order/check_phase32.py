#!/usr/bin/env python3
"""Phase 32 exact standard-library certificates; no approximate matrix arithmetic."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import factorial, isqrt, comb
from random import Random


def countermodels():
    # Shared scalar bank, padded with zeros, actual rank scale alpha in (15m,16m].
    # Delete a nonselected competitor's earlier source, not the actual winner.
    raw_keys=[3,0,2,0]
    raw_bits=[0,0,1,0]
    win=lambda ks,ids:max(ids,key=lambda s:(ks[s],-s))
    assert win(raw_keys,range(3))==0
    assert win(raw_keys,(1,2))==2
    actual=[0,2,4*raw_bits[win(raw_keys,range(3))],0]
    deleted=[0,2,4*raw_bits[win(raw_keys,(1,2))],0]
    assert win(actual,range(4))==1
    assert win(deleted,(1,2,3))==2
    # Change a label predicate, or a payload, without deleting any candidate.
    changed=[0,2,4,0]
    assert win(changed,range(4))==2
    for m in (16,96,128,32768):
        q=isqrt((16*m)**2*(2*m))
        # q/sqrt(2m) strictly >15m and <=16m, exact square inequalities.
        assert q*q>(15*m)**2*(2*m) and q*q<=(16*m)**2*(2*m)
        assert 4*16*m<=100*m
    assert Q(8,3)**15>2**5+1

    # Nonlocal pair-tag replication, tiny exact independent permutations.
    T=8; M=2; N=2
    assert (M+1)*N<=T and M*(T//2)+T//2>T
    rng=Random(320)
    for _ in range(60):
        axes=[rng.sample(range(T),T) for _ in range(M)]
        bits=[rng.randrange(2) for _ in range(T)]
        keys=[None]*T; vals=[None]*T
        for s,j in product(range(N),range(M)):
            t=N+s*M+j
            assert s<t
            keys[t]=(j,axes[j][s]); vals[t]=bits[s]
        for s,j in product(range(N),range(M)):
            q=(j,axes[j][s])
            hits=[i for i,k in enumerate(keys) if k==q]
            assert len(hits)==1 and vals[hits[0]]==bits[s]
        # A round-2 public wanted tag can read its unique helper (if past).
        q=(0,axes[0][0])
        assert keys.index(q)<T-1 and vals[keys.index(q)]==bits[0]


def lengths(T,R):
    top=T//8
    arr=[R]
    while arr[-1]<top: arr.append(min(top,R*arr[-1]))
    assert arr[-1]==top
    return arr


def service(B,j,u,v,C,L):
    return u+2*B[j]+C*(j//L)+v, 1+j%L


def ready_partition(T,C,L,B,P):
    b=B[0]; R=B[0]
    P0=b*((P-2*b)//b) if P>=3*b else 0
    tau=Q(T-P,C)
    out=[]
    for j in reversed(range(len(B))):
        sz=B[j]
        for u in range(0,P0-sz+1,sz):
            if any(v<=u and u+sz<=v+B[k] for k,v in out):
                continue
            if u+3*sz+C*(j//L)<=T:
                out.append((j,u))
    covered=[t for j,u in out for t in range(u,u+B[j])]
    assert sorted(covered)==list(range(P0))
    assert P-P0<=3*b
    if tau.denominator==1:
        tau=int(tau)
        q=len(B); delayed=(tau+1)*L<q
        bound=Q(8+5*R*q+3*b)
        if delayed: bound+=Q(R*q*q*C,R**((tau+1)*L))
        assert len(out)+P-P0<=bound
    return out,P0


def schedule_checks():
    for m in range(6,11):
        T=2**m
        for R in (2,4,8):
            if R>T//8:continue
            B=lengths(T,R)
            for c in range(1,m+1): # no C=1
                C=2**c; J=T//C
                for L in range(1,len(B)+3):
                    for j in range(1,len(B)):
                        gap=2*B[j]+C*(j//L)-B[j]-(2*B[j-1]+C*((j-1)//L))+1
                        assert gap==B[j]-2*B[j-1]+1+C*(j%L==0)
                        assert gap>=1
                        if j%L==0:assert gap>C
                        for u in range(0,T,B[j]):
                            first,ell=service(B,j,u,0,C,L)
                            last,childell=service(B,j-1,u+B[j]-B[j-1],B[j-1]-1,C,L)
                            assert first-last==gap
                            assert last<first
                            if first//C==last//C: assert childell<ell
                    for tau in (0,1,J//2):
                        if tau<J:
                            ready_partition(T,C,L,B,T-tau*C)
                    if J==1:ready_partition(T,C,L,B,T//2)
    # Real half-grid spline restores all exact bit/half-bit states
    # with tiny signed perturbations, both ordinary and seam copies.
    relu=lambda x:max(Q(0),x)
    rec=lambda y:4*relu(y-Q(1,8))-4*relu(y-Q(3,8))
    for v in (Q(0),Q(1,2),Q(1)):
        for e in (-Q(1,100),Q(0),Q(1,100)):
            assert rec(v+e)==int(v!=0)


def hh(j,u,m,masks,bias):
    x=(j<<m)|u
    return sum((((x&a).bit_count()%2)^((bias>>k)&1))<<k for k,a in enumerate(masks))


def page_sim(T,C,L,R,M,axes,bits,masks,bias,cap):
    """Actual rounds: current previous states only, past final archive only."""
    m=T.bit_length()-1; B=lengths(T,R); q=len(B)
    raw=[tuple((j,axes[j][t],bits[j][t]) for j in range(M)) for t in range(T)]
    final={}
    for start in range(0,T,C):
        prev={t:{} for t in range(start,start+C)}
        for ell in range(1,L+1):
            new={t:dict(prev[t]) for t in prev}
            for t in prev:
                for j,sz in enumerate(B):
                    if 1+j%L!=ell:continue
                    offset=t-2*sz-C*(j//L)
                    if offset<0:continue
                    u=offset//sz*sz; v=offset%sz
                    if u+sz>T:continue
                    assert service(B,j,u,v,C,L)==(t,ell)
                    if j==0:
                        assert u+sz-1<t
                        candidates=[p for s in range(u,u+sz) for p in raw[s]]
                    else:
                        candidates=[]
                        for z in range(u,u+sz,B[j-1]):
                            child,ce=service(B,j-1,z,v%B[j-1],C,L)
                            assert child<t
                            if child<start:
                                # only final field accessible, no intermediate read
                                source=final[child]
                            else:
                                assert ce<ell
                                source=prev[child]
                            assert j-1 in source
                            candidates.extend(source[j-1])
                    page=tuple(p for p in candidates if hh(p[0],p[1],m,masks,bias)%sz==v)[:cap]
                    assert all(p in {p0 for s in range(u,u+sz) for p0 in raw[s]} for p in page)
                    new[t][j]=page
            prev=new
        final.update(prev) # intermediate prev discarded by next chunk init
    for tau in (0,1,(T//C)//2):
        if tau>=T//C:continue
        P=T-tau*C
        selected,P0=ready_partition(T,C,L,B,P)
        for s in range(P):
            for ax in range(M):
                u0=axes[ax][s]; target=(ax,u0,bits[ax][s])
                if s>=P0:assert target in raw[s];continue
                j,u=next((j,u) for j,u in selected if u<=s<u+B[j])
                v=hh(ax,u0,m,masks,bias)%B[j]
                t,ell=service(B,j,u,v,C,L)
                assert t<T and j in final[t]
                success=all(sum(hh(p[0],p[1],m,masks,bias)%B[k]==hh(ax,u0,m,masks,bias)%B[k]
                                for s1 in range(s//B[k]*B[k],s//B[k]*B[k]+B[k]) for p in raw[s1])<=cap
                            for k in range(j+1))
                if success:assert target in final[t][j]


def directory():
    rng=Random(321)
    T=64; M=3
    for _ in range(3):
        axes=[rng.sample(range(T),T) for _ in range(M)]
        bits=[[rng.randrange(2) for _ in range(T)] for _ in axes]
        masks=[rng.randrange(256) for _ in range(6)]
        bias=rng.randrange(64)
        for C,L in product((4,16,32,64),(1,2,3,4)):
            for cap in (3,20):
                page_sim(T,C,L,2,M,axes,bits,masks,bias,cap)
    # Single-hash conditional pairwise independence, exact enumeration.
    for target in range(8):
        for bit in (0,1):
            counts=[]
            for a,b in product(range(8),range(2)):
                h=lambda x:((a&x).bit_count()%2)^b
                if h(target)==bit:
                    counts.append(sum(h(x)==bit for x in range(8) if x!=target))
            mu=Q(sum(counts),len(counts))
            assert mu==Q(7,2) and Q(sum((v-mu)**2 for v in counts),len(counts))==Q(7,4)


# Raw state node (t,0), layer output (t,e); each node key shared across next-use heads.
def rounds(T,C,L):
    for start in range(0,T,C):
        for e in range(1,L+1):
            yield [(t,e) for t in range(start,start+C)]


def sources(t,e,C,L):
    return [(s,e-1 if s//C==t//C else L) for s in range(t+1)]


def key(v,state,mode,labels=None):
    t,e=v
    if mode=='P':return t*3+e
    if mode=='O':return (labels[t]*7+e*11)%89
    return (state[0]*7+e*11)%89


def query(v,own,mode,labels=None):
    t,e=v
    return (labels[t]*11+e*5)%89 if mode=='OQ' else (own[0]*11+e*5)%89


def rank(v,own,keys,C,L,qmode,labels=None):
    t,e=v
    q=query(v,own,qmode,labels)
    return sorted(sources(t,e,C,L),key=lambda s:(abs(keys[s]-q),s))


def writer(v,vals):
    # nonlinear local label and payload fields; route depends on label state only.
    t,e=v
    a=sum((i+1)*s[0] for i,s in enumerate(vals))
    b=sum((i+1)*s[1] for i,s in enumerate(vals))
    return ((a*a+t+3*e)%97,(b*b+a+t+e)%101)


def actual(labels,bits,C,L,k,kmode,qmode,target):
    T=len(labels)
    state={(t,0):(labels[t],bits[t]) for t in range(T)}
    keys={v:key(v,s,kmode,labels) for v,s in state.items()}
    D={(t,0):({t} if t in target else set()) for t in range(T)}
    refs={}; ranks={}
    for layer in rounds(T,C,L):
        for v in layer:
            t,e=v; own=(t,e-1)
            order=rank(v,state[own],keys,C,L,qmode,labels)
            parents=[own]+order[:k]
            ranks[v]=order; refs[v]=parents
            state[v]=writer(v,[state[s] for s in parents])
            D[v]=set().union(*(D[s] for s in parents))
        for v in layer:keys[v]=key(v,state[v],kmode,labels)
    I={g:{(t,L) for t in range(T) if g in D[t,L]} for g in target}
    return state,keys,refs,ranks,D,I


def good_status(d,S,good):
    tags=d&S
    if not tags:return None
    known_good=tags&good
    if known_good:
        assert len(tags)==1
        return next(iter(tags))
    return -1


def replay(labels,C,L,k,kmode,qmode,S,good,actual_data,partial=False):
    T=len(labels)
    st,ak,refs,ranks,D,I=actual_data
    outside=[label if t not in S else None for t,label in enumerate(labels)]
    # Only actual canonical keys of erased states, including bad ones,
    # required for nonlocal routing; no intermediate value/row IDs.
    stream=(
        [ak[t,0] for t in sorted(S)]
        +[ak[v] for layer in list(rounds(T,C,L))[:-1] for v in layer if D[v]&S]
    ) if kmode=='N' else []
    it=iter(stream)
    states={}; keys={}; tags={}; unknown=set()
    layers=list(rounds(T,C,L))
    for t in range(T):
        v=(t,0)
        if t in S:
            unknown.add(v)
            tags[v]={t} if partial else (t if t in good else -1)
            if kmode=='N':keys[v]=next(it)
            elif kmode=='P':keys[v]=key(v,None,kmode)
            else:keys[v]=ak[v] # active own record key word mark
        else:
            states[v]=(outside[t],0); keys[v]=key(v,states[v],kmode,outside)
            tags[v]=set() if partial else None
    for r,layer in enumerate(layers):
        for v in layer:
            t,e=v; own=(t,e-1)
            if own in unknown:
                unknown.add(v);tags[v]=tags[own]
            else:
                order=rank(v,states[own],keys,C,L,qmode,outside)
                parents=[own]+order[:k]
                assert parents==refs[v]
                un=[p for p in parents if p in unknown]
                if un:
                    unknown.add(v)
                    if partial:tags[v]=set().union(*(tags[p] for p in un))
                    else:
                        ts={tags[p] for p in un}
                        assert len(ts)==1
                        tags[v]=next(iter(ts))
                else:
                    states[v]=writer(v,[states[s] for s in parents])
                    assert states[v]==st[v]
                    tags[v]=set() if partial else None
            assert (v in unknown)==bool(D[v]&S)
            if partial:
                assert tags[v]<=D[v]&S
                for g in good:
                    assert (g in tags[v])==(g in D[v])
            else:
                assert tags[v]==good_status(D[v],S,good)
        for v in layer:
            if r==len(layers)-1:continue
            t,e=v
            if kmode=='N' and v in unknown:keys[v]=next(it)
            elif kmode=='O' and t in S:keys[v]=ak[v]
            else:keys[v]=key(v,states.get(v),kmode,outside)
            assert keys[v]==ak[v]
    assert next(it,None) is None
    return states,keys,tags,unknown,len(stream)


def replay_checks():
    rng=Random(322)
    exercised=Counter()
    T=12 # abstract finite DAG certificate; physical powers-of-two in schedule screen
    for C,L in product((3,6,12),(1,2,3)):
        for target_chunk in range(T//C):
            target=set(range(target_chunk*C,(target_chunk+1)*C))
            for z in range(6):
                labels=list(rng.sample(range(T),T))
                for kmode in ('N','P','O'):
                    data=actual(labels,[0]*T,C,L,1,kmode,'state',target)
                    st,ak,refs,ranks,D,I=data
                    a=L*(T//C-target_chunk); F=2
                    assert sum(map(len,I.values()))<=2*C*F**a
                    for n in (1,min(2,C)):
                        sizes=[]
                        allS=list(combinations(target,n))
                        for S0 in allS:
                            S=set(S0)
                            good={g for g in S if all(not(I[g]&I[h]) for h in S-{g})}
                            base,keys,tags,unknown,K=replay(labels,C,L,1,kmode,'state',S,good,data)
                            sizes.append(K)
                            if kmode=='P':
                                replay(labels,C,L,1,kmode,'state',S,good,data,partial=True)
                            for g in good:
                                exercised[kmode]+=1
                                assert {v for v in I[g] if tags[v]==g}==I[g]
                                assert {v for v in tags if v[1]==L and tags[v]==g}==I[g]
                                # Actual local canonical evaluation given only g + replay.
                                local=dict(base); local[g,0]=(labels[g],0)
                                localrefs={}
                                for layer in rounds(T,C,L):
                                    for v in layer:
                                        if tags[v]!=g:continue
                                        t,e=v; own=(t,e-1)
                                        order=rank(v,local[own],keys,C,L,'state')
                                        ps=[own]+order[:1]
                                        assert ps==refs[v] and all(s in local for s in ps)
                                        localrefs[v]=ps
                                        local[v]=writer(v,[local[s] for s in ps])
                                        assert local[v]==st[v]
                                # Fix outside actual payloads, reconstruct both group
                                # endpoints from same refs; other sample payloads irrelevant.
                                for x in (0,1):
                                    bits=[(s+z)%2 for s in range(T)]
                                    bits[g]=x
                                    full=actual(labels,bits,C,L,1,kmode,'state',target)
                                    assert full[2]==refs
                                    loc={(s,0):(labels[s],bits[s]) for s in range(T) if s not in S-{g}}
                                    for layer in rounds(T,C,L):
                                        for v in layer:
                                            if tags[v] not in (None,g):continue
                                            ps=refs[v] if tags[v] is None else localrefs[v]
                                            assert all(s in loc for s in ps)
                                            loc[v]=writer(v,[loc[s] for s in ps])
                                            assert loc[v]==full[0][v]
                        if kmode=='N':
                            assert Q(sum(sizes),len(sizes))<=2*n*F**(a-1)
    assert all(exercised[v]>0 for v in ('N','P','O'))


def oq_envelope():
    rng=Random(333)
    T=12
    for C,L in product((3,6,12),(1,2,3)):
        for _ in range(8):
            labels=rng.sample(range(T),T)
            target=set(range(C))
            st,ak,refs,ranks,D,I=actual(labels,[0]*T,C,L,1,'O','OQ',target)
            for S0 in combinations(target,min(2,C)):
                S=set(S0)
                for g in S:
                    if any(I[g]&I[h] for h in S-{g}):continue
                    def env(labs):
                        d={(t,0):{t} if t==g else set() for t in range(T)}
                        for layer in rounds(T,C,L):
                            for v in layer:
                                t,e=v; own=(t,e-1)
                                parents=[own]
                                if t not in S:
                                    order=sorted(sources(t,e,C,L),
                                        key=lambda s:(abs(key(s,None,'O',labs)-query(v,None,'OQ',labs)),s))
                                    outside=[s for s in order if s[0] not in S][:1]
                                    parents+=outside
                                    for s in order:
                                        if s[0]==g and not any(h[0] not in S for h in order[:order.index(s)]):
                                            parents.append(s)
                                d[v]=set().union(*(d[s] for s in parents))
                        return {v for v in d if v[1]==L and g in d[v]}
                    E=env(labels)
                    assert I[g]<=E
                    alt=[v+100 if t in S-{g} else v for t,v in enumerate(labels)]
                    assert env(alt)==E
                    # Fixed rank expansion on successful small prefix event.
                    ok=all(len(order)<=5 or any(s[0] not in S for s in order[:5])
                           for order in ranks.values())
                    if ok:
                        ex={(t,0):{t} if t in target else set() for t in range(T)}
                        for layer in rounds(T,C,L):
                            for v in layer:
                                ps=[(v[0],v[1]-1)]+ranks[v][:5]
                                ex[v]=set().union(*(ex[s] for s in ps))
                        assert E<={v for v in ex if v[1]==L and g in ex[v]}


def entropy_and_augmentation():
    # Sample one source in each pair, XOR key slices reveal all residual
    # independent axis permutations. Exact injectivity certificate.
    outside=(7,6,5)
    remaining=(1,2,3)
    enc=set()
    for axes in product(permutations(remaining),repeat=2):
        stream=tuple(tuple(x^y for x,y in zip(axis,outside)) for axis in axes)
        assert tuple(tuple(x^y for x,y in zip(row,outside)) for row in stream)==axes
        enc.add(stream)
    assert len(enc)==factorial(3)**2
    # Affine multi-denominator additive statistics with fixed offset,
    # two active clusters, all 4 orientation combinations.
    banks=((((1,2),(2,-1)),((2,4),(3,6))),(((3,5),),((1,-2),)))
    off=((7,3),(11,5))
    for x in product(range(2),repeat=2):
        rows=sum((banks[g][x[g]] for g in range(2)),())
        counts={a:sum(s==a for s,v in rows) for a in (1,2,3)}
        values={a:sum(v for s,v in rows if s==a) for a in (1,2,3)}
        for scale in (1,2):
            Z=sum(s**scale for s,v in off)+sum(a**scale*counts[a] for a in counts)
            N=sum(s**scale*v for s,v in off)+sum(a**scale*values[a] for a in values)
            direct=off+rows
            assert Q(N,Z)==Q(sum(s**scale*v for s,v in direct),sum(s**scale for s,v in direct))


def threshold_checks():
    assert Q(17,16)**8<2 and Q(8,3)**11>2**11
    assert 195*Q(1,1000)<Q(1,2)
    for m in (96,128,2048,8192,32768):
        r=m.bit_length()-1; R=2**r
        q=(m-3+r-1)//r
        assert q<=m//2
        if m>=128:assert m+(m**3).bit_length()<5*m//4
        for M in (m*m,m**3):
            n=64*M*q; root=isqrt(n);K=M+1+root+(root*root!=n)
            assert K<=2*m**3
            assert M*(m+1)+q*K*2*m<=5*m**5
            assert m+(M-1).bit_length()+2<=2*m
            assert R*q<=m*m
        assert 10*m+32<=12*m
        assert 2*m*(10*m+32)<=24*m*m
        assert 47*Q(2*m,8)>11*m
        if m>=2048:
            F=8*m**7;dv=5*m**5;H=L_s=F
            assert H*H*L_s*L_s*(dv+1)**3<=2**21*m**43
            assert H*dv+1<=2**4*m**37
            assert (200*4*m**30)**8<=2**80*m**240
            assert 1+(200*(1+4*m**30))**2<=2**23*m**60
            assert 2*m**3*(200*(1+4*m**30))**2+1<=2**24*m**63
        for f,a in product((2,3,8),(1,2,4,6)):
            G=f**a
            assert sum(f**j for j in range(1,a+1))<=2*G
            assert 1+sum(f**j for j in range(1,a))<=2*f**(a-1)
            assert 64*(64*G)*G==4096*G*G
            assert 2*64*G*(5*m**5)+1<=2**11*G*m**5
    # All comparison logs evaluated at powers of two, with exact monotonicity:
    def endpoint(m,A,B,rho,target=Q(1,2)):
        log=m.bit_length()-1;assert m==2**log
        assert A+B*log+rho*m<target*m
        assert (target-rho)*m>2*B
    endpoint(32768,803,468,Q(78,400))
    # For c>=m/2 this also handles a<=m/(400 log m).
    endpoint(8192,715+384+3+18,49+42,Q(0)) # two own-key rounds finite basis
    endpoint(8192,151,61,Q(3,16)) # two-layer nonlocal M=m^3, F<=m^2/4096
    endpoint(8192,535,55,Q(3,16)) # M=m^2 F<=m/4096
    endpoint(8192,942,55,Q(0)) # nonlocal M=m^3 F<=m
    endpoint(32768,1251,474,Q(0)) # exact ReLU row-ID F<=m
    for m in (8192,32768):
        length=2*m+2
        for M,F in ((m**3,m*m//4096),(m*m,m//4096),(m**3,m)):
            w=1+4*F*(2*m)*(10*m+32)+length+2*(2*m)*(10*m+32)
            beta=1+Q(w,M)
            if M==m**3 and F==m:assert beta<=102
            elif M==m**3:assert beta<=3+Q(3*m,128)
            else:assert beta<=51+Q(3*m,128)
        M=m**3; F=m; w=1+128*F*F*(m+1)+2*(2*m)*(10*m+32)
        assert Q(M+w,(M+7)//8)<=1050
    assert (Q(15,16)-Q(1,5)-Q(1,4))/Q(3,4)>Q(42,100)
    assert Q(29,32)-Q(1,5)-Q(25,1000)>Q(64,100)
    assert (Q(64,100)-Q(1,4)-Q(4,64))/2>Q(1,8)


if __name__=='__main__':
    countermodels()
    schedule_checks()
    directory()
    replay_checks()
    oq_envelope()
    entropy_and_augmentation()
    threshold_checks()
    print('Phase 32: PASS — vertical service, rank deletion trap, causal erasure tags/keys, rank envelopes, joint thresholds')
