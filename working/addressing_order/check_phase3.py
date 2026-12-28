#!/usr/bin/env python3
"""Targeted exact certificates for the Phase 3 causal directory.

Toy simulations check the logical page schedule and all late answers. The
finite-word softmax error envelopes are checked separately using rational
bounds, not asserted on the strength of the toy simulation.
"""
from fractions import Fraction as F
from itertools import combinations
from math import isqrt
from random import Random


def ceildiv(a, b):
    return (a+b-1)//b


def gf2_rank(rows):
    basis = {}
    for x in rows:
        while x:
            p = x.bit_length()-1
            if p in basis:
                x ^= basis[p]
            else:
                basis[p] = x
                break
    return len(basis)


def fixed_code(m):
    n = 2*m-1
    t = n//16
    rng = Random(20261229+m)
    for _ in range(20):
        rows = [rng.getrandbits(m) for __ in range(n)]
        # No nonzero message can have code support contained in deleted set.
        if all(gf2_rank(row for i, row in enumerate(rows) if i not in D) == m
               for D in map(set, combinations(range(n), t))):
            return rows
    raise AssertionError("good binary code not found")


def code(a, rows):
    return tuple(1 if (a&r).bit_count()%2 == 0 else -1 for r in rows)


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def half(a,b):
    assert all((x+y)%2==0 for x,y in zip(a,b))
    return tuple((x+y)//2 for x,y in zip(a,b))


def local_key(t,b,C,rows,kind):
    c = code(t//b,rows)
    pos = code(t,rows)
    sig = (-1)**(t//C)
    if kind=="current":
        return c+(2*sig,)
    return tuple(2*x-y for x,y in zip(c,pos))+(2*sig,)


def old_key(t,rows):
    return code(t,rows)+(0,)


def blend_geometry():
    for m in (16,20,24):
        rows=fixed_code(m)
        n=2*m-1
        d=2*m
        s=isqrt(121*d)
        tag=isqrt((17*m)**2*d)
        s_pos=isqrt(48**2*d)
        assert s*s>F(43,4)**2*d
        assert s_pos*s_pos>F(191,4)**2*d
        assert tag*tag<= (17*m)**2*d
        # Toy geometry with fixed certified codebook (not the asymptotic
        # chunk sizes): inspect every mixture case in two adjacent chunks.
        C,b=8,2
        for kind in ("current","previous"):
            for worker in range(C,3*C):
                cq=worker//C
                if kind=="current" and worker%C<b:
                    continue
                if kind=="previous" and worker%C>=b:
                    continue
                block=worker//b-1
                sig=(-1)**(block*b//C)
                Q=tuple(s*x for x in code(block,rows))+(tag*sig,)
                target=[]
                other=[]
                for t in range(worker+1):
                    old=old_key(t,rows)
                    loc=local_key(t,b,C,rows,kind)
                    if t//C<cq-1:
                        K=old
                    elif t//C==cq-1:
                        K=half(old,loc)
                    else:
                        K=loc
                    score=dot(Q,K)  # divide by sqrt(d), only after this exact integer.
                    assert score*score<=(100*m)**2*d
                    (target if t//b==block else other).append(score)
                assert len(target)==b and len(set(target))==1
                delta=target[0]-max(other)
                assert delta>0 and delta*delta>F(43*n,32)**2*d
        # Shared position addresses, with one unique target.
        for t in range(12):
            q=tuple(s_pos*x for x in old_key(t,rows))
            target=dot(q,old_key(t,rows))
            assert target*target<(100*m)**2*d
            for u in range(12):
                if u!=t:
                    diff=target-dot(q,old_key(u,rows))
                    assert diff>0 and diff*diff>F(191*n,32)**2*d
        print(f"m={m}: binary distance certificate + blend/position geometry PASS")


def page_addr(u,B,group,bucket,b):
    Q=B//b
    p=group*Q+bucket
    assert 0<=group<b and 0<=bucket<Q
    if B==b:
        return u+B+p, 0
    return u+B+B//2+p//2, p%2


def ready_cover(T,b):
    B=T//2
    while B>=b:
        yield T-2*B,B
        B//=2


def word(a,y):
    return 2*(a-1)+1+y


def split_word(z):
    assert z>0
    return (z-1)//2+1,(z-1)%2


def pack(lst,K,radix):
    assert len(lst)<=K
    padded=lst+[0]*(K-len(lst))
    padded += [0]*((-len(padded))%8)
    return [2*sum(x*radix**j for j,x in enumerate(padded[i:i+8]))
            for i in range(0,len(padded),8)]


def unpack(ws,K,radix):
    out=[]
    for w in ws:
        assert w%2==0
        w//=2
        for i in range(8):
            w,x=divmod(w,radix)
            out.append(x)
        assert w==0
    return [x for x in out[:K] if x]


def poly_rem(a,b):
    while a.bit_length()>=b.bit_length():
        a ^= b << (a.bit_length()-b.bit_length())
    return a


def field_hash(T,rng):
    m=T.bit_length()-1
    assert T==1<<m
    # Toy irreducible search, no external database; public parameters.
    for top in range(T+1,2*T,2):
        if all(poly_rem(top, f) != 0
               for k in range(1,m//2+1)
               for f in range((1<<k)+1,1<<(k+1),2)):
            modulus=top
            break
    else:
        raise AssertionError("irreducible polynomial missing")
    def mul(a,b):
        x=0
        while b:
            if b&1:
                x^=a
            a<<=1
            if a&T:
                a^=modulus
            b>>=1
        return x
    # Directly certify invertibility of each nonzero toy field element.
    assert all(any(mul(a,b)==1 for b in range(1,T)) for a in range(1,T))
    coeff=[rng.randrange(T) for _ in range(4*m)]
    def evaluate(a):
        v=0
        for c in reversed(coeff):
            v=mul(v,a)^c
        return v
    return [evaluate(a) for a in range(T)]


def small_fixture(T,C,b,M,axis_specific,seed):
    """Simulate every causal page write, including a partial service window.
    Actual public polynomial evaluation in a toy binary field is used for buckets."""
    g=ceildiv(M,b)
    K=2*b+16
    radix=4*T
    rng=Random(seed)
    H=field_hash(T,rng)
    data=[list(range(1,T+1)) for _ in range(M)]
    for j in range(M):
        rng.shuffle(data[j])
    shared=[rng.randrange(2) for _ in range(T)]
    bits=[[rng.randrange(2) for _ in range(T)] if axis_specific else shared
          for j in range(M)]
    raw=[[word(data[j][t],bits[j][t]) for j in range(M)] for t in range(T)]
    # Schedule obligations, including levels whose last service is partial.
    obligations=[[] for _ in range(T)]
    B=b
    lev=0
    while B<=T//2:
        Q=B//b
        for u in range(0,T,B):
            for a in range(b):
                for v in range(Q):
                    slot,bank=page_addr(u,B,a,v,b)
                    if slot<T:
                        obligations[slot].append((lev,bank,u,B,a,v))
        B*=2
        lev+=1
    # Stage order inside each chunk, and chronological order between chunks.
    # This permits earlier same-chunk positions at lower level only.
    pages={}
    copies=0
    for start in range(0,T,C):
        for level in range(lev):
            for slot in range(start,start+C):
                items=[x for x in obligations[slot] if x[0]==level]
                assert len(items)<=(1 if level==0 else 2)
                for _,bank,u,B,a,v in items:
                    axes=range(a*g,min((a+1)*g,M))
                    if level==0:
                        assert u+b<=slot<u+2*b
                        assert u//C==(u+b-1)//C
                        assert slot//C-u//C in (0,1)
                        # Exact target-only scatter with actual blend 1/2.
                        scale=1 if slot//C!=u//C else 2
                        lists=[]
                        for j in axes:
                            target=[]
                            for offset in range(b):
                                numerator=sum(
                                    2*b*raw[t][j] if t%b==offset else 0
                                    for t in range(u,u+b))
                                if scale==1:
                                    assert numerator%2==0
                                    numerator//=2
                                assert numerator%b==0
                                out=numerator//b
                                assert out%scale==0
                                target.append(out//scale)
                            lists.append(sorted(target))
                    else:
                        Q=B//b
                        children=[]
                        for start_child in (u,u+B//2):
                            p,k=page_addr(start_child,B//2,a,v%(Q//2),b)
                            assert p<slot
                            assert (p,level-1,k) in pages
                            children.append(pages[p,level-1,k])
                        lists=[]
                        for left,right in zip(*children):
                            joined=sorted(z for z in left+right
                                          if H[split_word(z)[0]-1]%Q==v)
                            # In the toy fixture grow K or abort if it is bad;
                            # these seeds are chosen to exercise good inputs.
                            assert len(joined)<=K
                            lists.append(joined)
                        copies+=2
                    # Exact field packing, zero padding including empty group.
                    for j,entry in zip(axes,lists):
                        assert entry==sorted(raw[t][j] for t in range(u,u+B)
                                             if H[data[j][t]-1]%(B//b)==v)
                        assert unpack(pack(entry,K,radix),K,radix)==entry
                    pages[slot,level,bank]=lists
    # All late queries: no scan except the final b raw records.
    for j in range(M):
        group,within=divmod(j,g)
        for a in range(1,T+1):
            found=[]
            for u,B in ready_cover(T,b):
                level=(B//b).bit_length()-1
                slot,bank=page_addr(u,B,group,H[a-1]%(B//b),b)
                assert slot<T and (slot,level,bank) in pages
                found.extend(split_word(z)[1] for z in pages[slot,level,bank][within]
                             if split_word(z)[0]==a)
            found.extend(split_word(raw[t][j])[1] for t in range(T-b,T)
                         if split_word(raw[t][j])[0]==a)
            assert found==[bits[j][data[j].index(a)]]
    print(f"toy T={T}, C={C}, base={b}, M={M}, axis_specific={axis_specific}: "
          f"{len(pages)} pages, {copies} child reads, {M*T} answers PASS")


def budgets():
    # Universal geometric induction constants.
    assert 32*F(10,27)**5<1
    assert (1<<18)*F(10,27)**23<1
    for m in (16,18,24,28,30,32,34,36,40,64,128):
        T=1<<m
        C=1<<(m//2)
        M=m*m
        if M>C:
            continue
        b=1<<((4*m).bit_length()-1)
        g=ceildiv(M,b)
        K=2*b+8*m
        h=m-(b.bit_length()-1)
        W=g*ceildiv(K,8)
        V=(2*h-1)*W+4*g*b+M
        raw_layers=2*ceildiv(b,4)
        merges=4*(h-1)
        assert b<=C and C%b==0 and raw_layers+merges+1<=M
        assert raw_layers+merges+h+b<=M
        assert ceildiv(b,4)+merges<=M//2 and h+b<=M-M//2
        assert raw_layers+merges+h+b<=11*m
        assert ceildiv(b,4)+merges<=5*m and h+b<=5*m
        assert K>=2*b+8*m
        assert F(m+1,1<<((5*m)//2))<F(1,10**6)
        gap=43*(2*m-1)//32
        gap_pos=191*(2*m-1)//32
        assert 4*(1<<(5*m//2))*F(10,27)**gap<F(1,2)
        assert (1<<(9*m+17))*F(10,27)**gap_pos<F(1,2)
        assert 2*(4*T)**8<=T**10
        assert 2*(4*T)**8<1<<(10*m+31)
        assert V<=F(3,2)*m**3+12*m*m+18*m
        if m>=32:
            assert V<C and F(3,2)*m**3+12*m*m+18*m<C
        print(f"m={m}: M={M}, base={b}, value_width={V}, C={C}, "
              f"position_reads={h+b}: exact budget PASS")


def main():
    blend_geometry()
    for payload in (False,True):
        small_fixture(64,8,2,13,payload,23)
        small_fixture(128,8,4,19,payload,72)
    budgets()
    print("Phase 3 targeted certificates: ALL PASS")


if __name__=="__main__":
    main()
