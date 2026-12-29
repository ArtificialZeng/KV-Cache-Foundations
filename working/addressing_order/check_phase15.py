#!/usr/bin/env python3
"""Phase 15 exact certificates. No floating arithmetic or external dependencies.

Small contexts test schedule, attention, bit recovery, circuit compaction,
truncation and decode end to end. Large-regime resource bounds are analytic
with integer boundary checks. The rational attention test uses base 2^16
with a repeated binary positional code (min distance 2 on the small grids);
the manuscript's integer-query/positive-relative-mass bound is also checked.
"""
from fractions import Fraction as F
from itertools import product, combinations, permutations
from math import isqrt
from random import Random

def relu(x):
    return max(x, 0)

def bits(x,n):
    return tuple((x>>i)&1 for i in range(n))

def number(x):
    return sum(v<<i for i,v in enumerate(x))

def affine(x,mat,offset):
    return sum((((x&row).bit_count()&1)^((offset>>i)&1))<<i
               for i,row in enumerate(mat))

def parity_spline(s,n):
    return s+2*sum((-1)**r*relu(s-r) for r in range(1,n))

def hash_circuit(qbits,mat,offset):
    a=tuple(parity_spline(sum(b*((row>>i)&1) for i,b in enumerate(qbits)),
                          len(qbits)) ^ ((offset>>j)&1)
            for j,row in enumerate(mat))
    assert number(a)==affine(number(qbits),mat,offset)
    return a

def cap_for(M,m):
    n=64*M*m
    return M+1+isqrt(n)+(isqrt(n)**2<n)

def clip_bit(x):
    return 2*(relu(x-F(1,4))-relu(x-F(3,4)))

def encode(j,u,y,a,m):
    return bits(u,m)+bits(j,a)+(y,1)

def check_hash_and_gates():
    triples=0
    for xs in combinations(range(8),3):
        cnt={}
        for rows in product(range(8),repeat=2):
            for off in range(4):
                key=tuple(affine(x,rows,off) for x in xs)
                cnt[key]=cnt.get(key,0)+1
        assert len(cnt)==64 and set(cnt.values())=={4}
        triples+=1
    for n in range(1,25):
        for s in range(n+1):
            assert parity_spline(s,n)==s%2
    for r in range(12):
        for ell in range(1,12):
            e=relu(r-ell+1)-2*relu(r-ell)+relu(r-ell-1)
            assert e==(r==ell)
            for f,b in product((0,1),repeat=2):
                assert relu(f+e+b-2)==f*e*b
    for b in (0,1):
        for sign in (-1,1):
            assert clip_bit(F(b)+sign*F(1,8))==b
    print(f"Affine three-wise independence: {triples} triples; parity, rank and bit gates PASS")

def compact(rows,bucket,k,mat,offset,a,m,K):
    # Exact ReLU compaction; candidate fields are already recovered bits.
    w=m+a+2
    flags=[]
    for row in rows:
        assert len(row)==w and all(v in (0,1) for v in row)
        v=hash_circuit(row[:m+a],mat,offset)
        flag=relu(1-sum(x!=y for x,y in zip(v[:k],bits(bucket,k)))-(1-row[-1]))
        flags.append(flag)
    ranks=[]; r=0
    for f in flags:
        r+=f;ranks.append(r)
    out=[]
    for ell in range(1,K+1):
        v=[0]*w
        for row,f,r in zip(rows,flags,ranks):
            e=relu(r-ell+1)-2*relu(r-ell)+relu(r-ell-1)
            for j,b in enumerate(row):
                v[j]+=relu(f+e+b-2)
        assert all(b in (0,1) for b in v)
        out.append(tuple(v))
    expect=[r for r,f in zip(rows,flags) if f][:K]
    expect += [(0,)*w]*(K-len(expect))
    assert out==expect
    return tuple(out)

def levels(T,C,base=None):
    assert C>=2 and T%C==0
    if base is None:
        J=T//C; s=J.bit_length()-1
        assert J==1<<s and s>=2
        return tuple(C<<l for l in range(s-1))
    horizon=T-(T.bit_length()-1)*C
    assert C%base==0 and horizon>=3*base
    bs=[];B=base
    while 3*B<=horizon:
        bs.append(B);B*=2
    return tuple(bs)

def delay(B,l,C,base):
    return 2*B+((l+1)*C if base is not None else 0)

def ready_intervals(T,C,base=None):
    bs=levels(T,C,base)
    out=[]
    horizon=T-(T.bit_length()-1)*C if base is not None else T
    old=0
    for l in range(len(bs)-1,-1,-1):
        B=bs[l];new=B*(horizon//B-2)
        assert old%B==0 and 0<new-old<=3*B
        out.extend((l,u,B) for u in range(old,new,B))
        old=new
    assert [t for _,u,B in out for t in range(u,u+B)]==list(range(horizon-2*bs[0]))
    for l,u,B in out:
        assert u%B==0 and u+delay(B,l,C,base)+B<=T
    return out

def code(t,m):
    # Small-grid exact rational kernel calibration.
    return bits(t,m)*2

def recovered_head(target,visible,bank,scale,rounded,T,m,marks=None):
    """Compute every visible row's exact relative weight, only consumed
    output coordinates. bank[t] is the bit field or half-bit blend."""
    key=code(target,m)
    assert target in visible
    weights=[1 << (32*(2*m-sum(x!=y for x,y in zip(key,code(t,m))))+
                       (0 if marks is None else 1+(1-2*key[0])*marks[t]))
             for t in visible]
    Z=sum(weights)
    assert sum(w for t,w in zip(visible,weights) if t!=target)*8<Z
    fields=[bank(t) for t in visible]
    # Integer weights and fields stored in half-bit units, to keep exact.
    d=len(fields[0]); num=[0]*d
    for w,row in zip(weights,fields):
        assert len(row)==d
        for i,x in enumerate(row):
            num[i]+=w*x
    got=[]
    for v in num:
        o=F(v,2*Z)
        if rounded:
            o=F(round(o*T**4),T**4)
        b=clip_bit(scale*o)
        assert b in (0,1)
        got.append(int(b))
    expect=tuple(F(scale*x,2) for x in bank(target))
    assert tuple(got)==expect
    return tuple(got)

def simulate(T,C,M,K,seed,rounded,blend_decode,shared,base=None,content=False):
    rng=Random(seed); m=T.bit_length()-1; a=(M-1).bit_length(); w=m+a+2
    bs=levels(T,C,base); raw=[]
    labels=[rng.sample(range(T),T) for _ in range(M)]
    yy=[[rng.randrange(2) for _ in range(T)] for _ in range(M)]
    if shared:
        yy=[yy[0][:] for _ in range(M)]
    mat=[rng.randrange(1<<(m+a)) for _ in range(m)]; offset=rng.randrange(T)
    marks=[1-2*(u&1) for u in labels[0]] if content else None
    for t in range(T):
        raw.append(tuple(b for j in range(M) for b in bits(labels[j][t],m)+(yy[j][t],)))
    zero=(0,)*(K*w)
    page={}
    def rawfield(t):
        return tuple(2*x for x in raw[t])
    def readpage(target,t,l,late=False):
        cur=t//C
        def fld(r):
            if r//C==cur and not late:
                return zero # within own chunk raw page bank is zero
            if r//C==cur-1 and (not late or blend_decode):
                return page.get((r,l),zero) # half-bit units
            return tuple(2*x for x in page.get((r,l),zero))
        scale=2 if target//C==cur-1 and (not late or blend_decode) else 1
        return recovered_head(target,range(T if late else t+1),fld,scale,rounded,T,m,marks)
    for t in range(T):
        for l,B in enumerate(bs):
            D=delay(B,l,C,base); u=((t-D)//B)*B
            if u<0:
                continue
            v=(t-D)%B; k=B.bit_length()-1
            assert u+D+v==t and u+B<=t
            cand=[]
            if l==0:
                for r in range(u,u+B):
                    assert r//C<t//C
                    packet=recovered_head(r,range(t+1),rawfield,1,rounded,T,m,marks)
                    for j in range(M):
                        ab=packet[j*(m+1):(j+1)*(m+1)]
                        cand.append(ab[:m]+bits(j,a)+(ab[-1],1))
            else:
                b=B//2; v1=v%b
                D1=delay(b,l-1,C,base)
                for target in (u+D1+v1,u+b+D1+v1):
                    assert target//C<t//C
                    assert (target,l-1) in page
                    packet=readpage(target,t,l-1)
                    cand.extend(packet[i*w:(i+1)*w] for i in range(K))
            out=compact(cand,v,k,mat,offset,a,m,K)
            # Every valid output is a real member of exactly this source.
            true={(j,labels[j][r],yy[j][r]) for r in range(u,u+B) for j in range(M)
                  if affine((j<<m)|labels[j][r],mat,offset)%B==v}
            actual=[(number(x[m:m+a]),number(x[:m]),x[-2]) for x in out if x[-1]]
            assert len(actual)==len(set(actual)) and set(actual)<=true
            page[t,l]=sum(out,())
    cover=ready_intervals(T,C,base)
    boundary=cover[-1][1]+cover[-1][2]
    # Cache the genuinely read packet for each distinct physical head address.
    cache={}
    def frozen_page(target,l):
        key=target,l
        if key not in cache:
            cache[key]=readpage(target,T,l,late=True)
        return cache[key]
    tail={r:recovered_head(r,range(T),rawfield,1,rounded,T,m,marks) for r in range(boundary,T)}
    hits=miss=0; certified=0
    for j in range(M):
        for u in range(T):
            q=(j<<m)|u; h=affine(q,mat,offset); target=labels[j].index(u)
            entries=[]
            for l,beg,B in cover:
                b=h%B
                targetrow=beg+delay(B,l,C,base)+b
                packet=frozen_page(targetrow,l)
                entries.extend(packet[i*w:(i+1)*w] for i in range(K))
            for r,p in tail.items():
                b=p[j*(m+1):(j+1)*(m+1)]
                entries.append(b[:m]+bits(j,a)+(b[-1],1))
            score=0
            for x in entries:
                f=relu(1-sum(a0!=b0 for a0,b0 in zip(x[:m+a],bits(q,m+a)))-(1-x[-1]))
                score+=2*relu(f+x[-2]-1)-f
            assert score in (-1,0,1)
            if score:
                assert score==2*yy[j][target]-1
                hits+=1
            else:
                miss+=1
            safe=True
            if target<boundary:
                l,beg,B=next(x for x in cover if x[1]<=target<x[1]+x[2])
                for b in bs[:l+1]:
                    u0=(target//b)*b
                    load=sum(affine((jj<<m)|labels[jj][r],mat,offset)%b==h%b
                             for r in range(u0,u0+b) for jj in range(M))
                    safe &= load<=K
            if safe:
                certified+=1
                assert score==2*yy[j][target]-1
    return hits,miss,certified

def verify_schedule_and_network():
    for m in range(4,11):
        T=1<<m
        for c in range(1,m-1):
            C=1<<c; bs=levels(T,C)
            for l,B in enumerate(bs):
                for u in range(0,T-3*B+1,B):
                    for v in (0,B-1):
                        t=u+2*B+v
                        assert (u+B-1)//C<t//C
                        if l:
                            b=B//2
                            assert (u+3*b+v%b)//C<t//C
            assert len(ready_intervals(T,C))==2*len(bs)
    hits=miss=cert=0; cases=0
    # Production cap and deliberately overflowing stress tests. This verifies
    # execution on tiny contexts, not asymptotic resource applicability.
    for T,C in ((16,2),(16,4),(32,4),(32,8)):
        for M in (2,3):
            for K in (2,cap_for(M,T.bit_length()-1)):
                for rounded in (False,True):
                    for blend in (False,True):
                        # Include each payload variant without multiplying cases.
                        shared=(T+C+M+K+int(blend))%2==0
                        a,b,d=simulate(T,C,M,K,43+T+C+M,rounded,blend,shared,content=(K+int(rounded))%2==0)
                        hits+=a;miss+=b;cert+=d;cases+=1
    for T,C,b in ((32,4,2),(64,4,2),(64,8,2)):
        for rounded in (False,True):
            for blend in (False,True):
                a,bb,d=simulate(T,C,2,4,27+T+C,rounded,blend,True,b,content=blend)
                hits+=a;miss+=bb;cert+=d;cases+=1
    # Long-delay cover and strict earlier-chunk dependency across a range
    # of chunk/base ratios without enumerating all rows at large T.
    for m in range(5,13):
        T=1<<m
        for c in range(1,m):
            C=1<<c
            for j in range(1,c+1):
                b=1<<j
                if T-m*C<3*b: continue
                bs=levels(T,C,b); cover=ready_intervals(T,C,b)
                assert len(cover)<=3*m
                for l,B in enumerate(bs):
                    D=delay(B,l,C,b)
                    if l:
                        D1=delay(B//2,l-1,C,b)
                        assert D-B-D1+1==C+1
                    else:
                        assert D-B+1>C
    assert hits>0 and miss>0 and cert>0
    print(f"Horizontal actual attention/compaction: {cases} cases, {hits} hits, "
          f"{miss} overflow misses, {cert} safe-path guarantees PASS")

def test_parity():
    for N in (2,4):
        T=2*N
        for x in product((0,1),repeat=N):
            S=sum(x)
            for rounding in (False,True):
                score=F(0)
                for i in range(N):
                    t=N+1+i
                    o=F(S,t)
                    if rounding:
                        o=F(round(o*T**4),T**4)
                    score+=(1 if i==0 else 2*(-1)**i)*relu(t*o-i)
                assert (score>F(1,2))==bool(S%2)
            for mask in product((0,1),repeat=N):
                S1=sum(b^v for b,v in zip(x,mask))
                assert sum((S>i)!=(S1>i) for i in range(N))==abs(S-S1)
        for Jb in (2,3,5):
            p=F(1,2*Jb); var=F(0); flip=F(0); bad=F(0)
            for x in product((0,1),repeat=N):
                for mask in product((0,1),repeat=N):
                    k=sum(mask); pr=F(1,2**N)*p**k*(1-p)**(N-k)
                    S=sum(x); S1=sum(b^v for b,v in zip(x,mask))
                    var+=pr*(S-S1)**2
                    bad+=pr*abs(S-S1)/T
                    flip+=pr*(k%2)
            assert var==F(N,2*Jb)
            assert bad*bad<=var/T**2
            assert flip==(1-(1-F(1,Jb))**N)/2
    # Exact label-swap embedding in the first half, with no payload changes.
    for swaps in product((0,1),repeat=3):
        pi=sum(((2*i+b,2*i+1-b) for i,b in enumerate(swaps)),())+tuple(range(6,12))
        assert sorted(pi)==list(range(12))
        assert sum(pi[2*i]-2*i for i in range(3))==sum(swaps)
    print("Exact distributed parity and label-swap stability obstruction PASS")

def verify_dependency():
    rng=Random(187)
    cases=0
    for T in (8,16,32):
        for b in (1,2,3,4):
            for _ in range(6):
                D=[set(rng.sample(range(T),rng.randrange(b+1))) for t in range(T)]
                degrees=[sum(i in d for d in D) for i in range(T)]
                low={i for i in range(T) if degrees[i]<=2*b}
                assert len(low)*2>=T
                conflict={i:set().union(*(d-{i} for d in D if i in d))&low for i in low}
                assert all(len(x)<=2*b*(b-1) for x in conflict.values())
                independent=[]
                while low:
                    i=min(low); independent.append(i)
                    low-=conflict[i]|{i}
                K=1<<(len(independent).bit_length()-1)
                S=set(independent[:K])
                assert K*4*(2*b*(b-1)+1)>=T
                assert all(len(d&S)<=1 for d in D)
                assert all(degrees[i]<=2*b for i in S)
                cases+=1
    # Uniform missing-label fibers; independent axes are a product of
    # these exact conditional fibers, no conditional key assumption.
    T=4; inside=(0,2); outside=(1,3); counts={}
    for perm in permutations(range(T)):
        exterior=tuple(perm[i] for i in outside)
        interior=tuple(perm[i] for i in inside)
        counts.setdefault(exterior,[]).append(interior)
    for ext,ints in counts.items():
        missing=set(range(T))-set(ext)
        assert sorted(ints)==sorted(permutations(missing))
    for m in (16,32,96,1024):
        M=m**3; h=5*m**6; P=(800*m**4)**4
        D=8*(M+1)*(h*(M+5)*m+64)
        Q=h**3*P*(D+2*(100*(8*m**4+1))**2+2)+h
        assert D<=2**8*m**13 and Q<=2**70*m**47
        assert F(3*2*m*(2*m)*(10*m+32),M)<=144
    assert 2**1024>2**230*1024**55
    assert 1025**55<2*1024**55
    print(f"Exact dependency hypergraph independent sets: {cases} cases; missing-label fibers and width constants PASS")

def verify_resource_bounds():
    assert F(17,16)**8<2
    assert F(3,8)<F(1,2) and 2*F(3,8)**11<F(1,2**10)
    assert sum(F(1,d) for d in (1,1,2,6,24))>F(8,3)
    for m in (16,17,96,97,128,256):
        T=1<<m
        assert 2*(F(1,T**10)+F(1,2*T**4))<F(1,8)
        assert F(47*m,4)-6>11*m and 96*m+3<100*m
        for M in (1,m*m,m**3):
            K=cap_for(M,m); w=m+(M-1).bit_length()+2
            assert K<=2*m**3 and w<=2*m
            assert (K-M-1)**2>=64*M*m
            if m>=96:
                C=1<<(m**6-1).bit_length(); J=T//C; s=J.bit_length()-1
                dv=M*(m+1)+(s-1)*K*w
                Hp=C+2*m; Hd=2*C+2*m
                N= C*M+2*m*K
                kp=64*(Hp*dv+N*(m*m+K*(w+1)+w)+dv)
                assert C*J==T and J>=4
                assert dv<=5*m**5 and dv<min(C,J)
                assert kp<T**10 and (kp.bit_length()<10*m+32)
                assert Hp>=C+2*(s-2) and Hd>=2*C+2*(s-1)
        if m>=96:
            assert 10*m**11<T
            b=1<<(m.bit_length()-1)
            cb=1<<(m//2)
            assert cb%b==0 and T-m*cb>=3*b
            assert 5*m**5 < cb and (m+2)**5 < 2*m**5
            assert (m+1)**11<2*m**11
    print("Analytic score, word, width and overflow constants at declared thresholds PASS")

if __name__=="__main__":
    check_hash_and_gates()
    verify_schedule_and_network()
    test_parity()
    verify_resource_bounds()
    verify_dependency()
    print("Phase 15: all targeted exact certificates PASS")
