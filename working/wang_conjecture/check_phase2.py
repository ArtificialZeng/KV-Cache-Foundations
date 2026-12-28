#!/usr/bin/env python3
"""Small exact checks for dense-trace block proof and charged-side shortcut.
Not a learned-model or general optimum simulator.
"""
from fractions import Fraction as F
from itertools import permutations, product
from math import factorial
from random import Random

def cycle_len(p):
    z=p[0]; l=1
    while z:
        z=p[z]; l+=1
        assert l<=len(p)
    return l

def sign(p):
    return (-1)**sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))

def embed(blocks,k,n):
    h=len(blocks[0]); w=len(blocks); m=w*h
    assert m<=k and n>=4*k
    out=[]
    for i,p in enumerate(blocks):
        assert len(p)==h
        # Row-local mapping: relabel the edge into entry 0 to next block entry.
        out.extend((i+1)*h if v==0 else i*h+v for v in p)
    out.extend(i+1 if i+1<n else 0 for i in range(m,n))
    assert sorted(out)==list(range(n))
    return out

def end(p,k):
    curr=0
    for _ in range(k): curr=p[curr]
    return curr

def embed_test():
    h=3; k=7; n=28
    ps=list(permutations(range(h)))
    ncases=0
    for blocks in product(ps,repeat=2):
        p=embed(blocks,k,n)
        length=sum(cycle_len(q) for q in blocks)
        assert end(p,k)==len(blocks)*h+k-length
        ncases+=1
    print(f"Block embedding, including short cycles and remainder: {ncases} cases PASS")

def det(A):
    return sum(sign(p)*prod(A[i][p[i]] for i in range(len(A)))
               for p in permutations(range(len(A))))

def prod(x):
    y=1
    for z in x: y*=z
    return y

def counts(A):
    h=len(A)
    feasible=[p for p in permutations(range(h)) if all(A[i][p[i]] for i in range(h))]
    cyc=sum(cycle_len(p)==h for p in feasible)
    opp=sum(sign(p)!=(-1)**(h-1) for p in feasible)
    return cyc,opp

def determinant_test():
    rng=Random(91)
    for h in (3,4,5):
        for j in range(10):
            A=[[rng.randrange(2) for _ in range(h)] for _ in range(h)]
            c,d=counts(A)
            assert d>=c-abs(det(A))
            assert det(A)**2<=h**h
            if c*c>=4*h**h:
                assert 2*d>=c
    # Verify constants exactly, for h=32 and larger powers of two.
    for h in (32,64,128,256):
        q0=h*(h.bit_length()-1)//8
        rare=F(2**(q0+2)*h**(h//2),factorial(h-1))
        assert rare<F(1,128)
        w=8*h
        assert 1-F(9,w)-F(1,16)>F(7,8)
    print("Signed row-fiber and explicit rarity constants: PASS")

def fiber_test():
    from collections import defaultdict
    h=3
    ps=[p for p in permutations(range(h)) if cycle_len(p)==h or sign(p)!=(-1)**(h-1)]
    def transcript(left,right):
        # Adapt addresses and row predicates to earlier broadcasts. Any
        # token can retain its raw record and the common broadcast history.
        a=left[0]%2
        b=(right[a]+a)%2
        c=(left[1+b]+a+b)%2
        return (a,b,c)
    buckets=defaultdict(list)
    for l,r in product(ps,repeat=2):
        buckets[transcript(l,r)].append((l,r))
    for tr,entries in buckets.items():
        al={l for l,r in entries}; ar={r for l,r in entries}
        assert set(entries)==set(product(al,ar))
        # The nonuniform independent mixture: positive half uniform cycles,
        # negative half uniform opposite sign. Check conditional convolution.
        weights={p:F(1,2*factorial(h-1)) if cycle_len(p)==h else F(1,factorial(h)) for p in ps}
        wl=sum(weights[p] for p in al); wr=sum(weights[p] for p in ar)
        total=sum(weights[l]*weights[r] for l,r in entries)
        assert total==wl*wr
        for z in range(2,2*h+1):
            joint=sum(weights[l]*weights[r] for l,r in entries if cycle_len(l)+cycle_len(r)==z)/total
            conv=sum(sum(weights[l] for l in al if cycle_len(l)==a0)/wl *
                     sum(weights[r] for r in ar if cycle_len(r)==z-a0)/wr
                     for a0 in range(1,h+1))
            assert joint==conv
    # Probability constants in the proof (no Monte Carlo).
    w,h=256,32
    assert 1-F(9,w)-F(1,16)>F(7,8)
    assert F(7,8)*F(15,32)>F(1,3)
    print("Adaptive row-fiber factorization, posterior convolution and failure constants: PASS")

def nonrectangular_test():
    # s=2; keys/queries 0; values 0 or 2; rounded mean is exact 0,1,2.
    # Row projection is 2 if successor is even (1-based), 0 otherwise.
    # For transcript mean 1, cross-combinations are excluded even when
    # every combination of the two individual feasible row sets is legal.
    feasible=[]
    observed=[]
    for p in permutations(range(4)):
        if p[0] in (0,1) and p[1] in (2,3):
            feasible.append(p[:2])
            if ((p[0]+1)%2)==((p[1]+1)%2): continue
            observed.append(p[:2])
    assert (0,3) in observed and (1,2) in observed
    assert (0,2) in feasible and (0,2) not in observed
    assert (1,3) in feasible and (1,3) not in observed
    print("Two-row mean fiber genuinely nonrectangular: PASS")

def divceil(a,b):
    return (a+b-1)//b

def side_scan(pi,k,s,b,c):
    assert c>=1
    n=len(pi); a=(n-1).bit_length()
    history={}; rounds=0
    # Fixed schedule; columns not selected have no effect on the controller.
    for start in range(0,n,s):
        for i in range(start,min(n,start+s)):
            history[i]=pi[i]
        rounds+=1
    # Trace-local helper (not query-only controller) computes predecessor.
    pred=0
    for _ in range(k-1): pred=history[pred]
    # Side channel supplies its bits at fixed rounds, not raw controller access.
    decoded=0
    for j in range(divceil(a,c)):
        msg=(pred>>(j*c))&((1<<c)-1)
        decoded|=msg<<(j*c)
        rounds+=1
    assert decoded==pred and decoded in history
    # Query receives the raw successor only through on-chain singleton values
    # at public fixed times. All selected rows were exposed in discovery.
    v=0
    for j in range(divceil(a,b)):
        msg=(history[decoded]>>(j*b))&((1<<b)-1)
        v|=msg<<(j*b)
        rounds+=1
    assert v==end(pi,k)
    assert rounds==divceil(n,s)+divceil(a,c)+divceil(a,b)
    return rounds

def dense_side_test():
    rng=Random(93)
    for n in (16,64,256):
        p=list(range(n));rng.shuffle(p);k=n//4
        for s in (1,4,16):
            rounds=side_scan(p,k,s,4,1)
            print(f"Charged dense scan n={n}, k={k}, s={s}, b=4,c=1: {rounds} layers")
    for e in (16,20,24,32):
        n=1<<e;k=n//4
        print(f"Formula n=2^{e}, s=1,b=4,c=1: scan={n+e+divceil(e,4)}, serial query-only={k*divceil(e,4)}")

def main():
    embed_test()
    determinant_test()
    fiber_test()
    nonrectangular_test()
    dense_side_test()
    print("PASS: targeted arithmetic and model reductions; analytic lower bound is in memo.")
if __name__=="__main__":
    main()
