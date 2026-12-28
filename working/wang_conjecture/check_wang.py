#!/usr/bin/env python3
"""Targeted, standard-library checks for the model audit and controller bounds.

This is an exact finite message/row-access simulator, not a trained Transformer
or a substitute for the asymptotic proofs in phase1_report.md.
"""
from fractions import Fraction as F
from itertools import permutations
from random import Random

def a_bits(n):
    return (n-1).bit_length()

def divceil(a,b):
    return (a+b-1)//b

def end(pi,k):
    z=0
    for _ in range(k):
        z=pi[z]
    return z

class Access:
    def __init__(self,pi,s):
        self._pi=tuple(pi)  # Only access() exposes input rows.
        self.s=s
        self.rounds=0
        self.trace={}
    def access(self,indices):
        assert len(indices)<=self.s
        self.rounds+=1
        result={i:self._pi[i] for i in indices}
        self.trace.update(result)
        return result

def digit(x,r,width):
    return (x>>(r*width))&((1<<width)-1)

def on_chain_to_query(bus,pred,b,B):
    # Fixed public readout layers, singleton is already touched.
    assert pred in bus.trace
    output=0
    for r in range(B):
        payload=bus.access([pred])[pred]  # local value projector only
        query_message=digit(payload,r,b)
        assert query_message.bit_length()<=b
        output|=query_message<<(r*b)
    return output

def full_controller(pi,k,s,b):
    n=len(pi); bus=Access(pi,s); B=divceil(a_bits(n),b)
    discovery=min(k,divceil(n,s))
    if divceil(n,s)<=k:
        for i in range(0,n,s):
            bus.access(list(range(i,min(n,i+s))))
    z=0; pred=None
    for _ in range(k):
        # Trace-local controller reads previously exposed raw records.
        pred=z
        if z not in bus.trace:
            bus.access([z])
        z=bus.trace[z]
    # Pad discovery even on short cycles. Query ignores all discovery messages.
    assert pred is not None and bus.rounds<=discovery
    while bus.rounds<discovery:
        bus.access([pred])
    assert bus.rounds==discovery
    result=on_chain_to_query(bus,pred,b,B)
    assert result==end(pi,k)
    assert bus.rounds==discovery+B
    return result,bus.rounds

def query_only_serial(pi,k,b):
    # No side observation of bus.trace or complete row values by the controller.
    # A row's local value projection emits one fixed digit per layer, modelled
    # here after selection; only the emitted b-bit digit updates the query.
    n=len(pi); bus=Access(pi,1); B=divceil(a_bits(n),b)
    def emit(address,r):
        record=bus.access([address])[address]  # local value projector only
        return digit(record,r,b)
    z=0
    for _ in range(k):
        x=0
        for r in range(B):
            query_message=emit(z,r)
            x|=query_message<<(r*b)
        z=x
    assert z==end(pi,k)
    assert bus.rounds==k*B
    return z,bus.rounds

def side_controller(pi,k,b,c):
    # The helper sees only the accessed row and supplies <=c bits after a round.
    # The controller knows the query digits and the side transcript.
    n=len(pi); bus=Access(pi,1)
    B=divceil(a_bits(n),b); R=divceil(a_bits(n),b+c)
    z=0; pred=None
    for _ in range(k):
        pred=z
        x=0
        for r in range(R):
            record=bus.access([z])[z]
            shift=r*(b+c)
            a=(record>>shift)&((1<<b)-1)
            side=(bus.trace[z]>>(shift+b))&((1<<c)-1)
            x|=a<<shift
            x|=side<<(shift+b)
        z=x
    assert pred is not None
    result=on_chain_to_query(bus,pred,b,B)
    assert result==end(pi,k) and bus.rounds==k*R+B
    return result,bus.rounds

def cycles(n):
    for tail in permutations(range(1,n)):
        path=(0,)+tail
        pi=[0]*n
        for i,x in enumerate(path): pi[x]=path[(i+1)%n]
        yield tuple(pi)

def prefix(pi,known):
    z=0; length=0
    # For the n-cycle cases below, length<n.
    while z in known and length<len(pi):
        z=pi[z]; length+=1
    return length

def component_check():
    n=8; all_cycles=list(cycles(n))
    # Few partial histories, including backward extension into the seed and
    # a disconnected long path, to test the contraction/insertion claims.
    histories=[{}, {0:2}, {7:0,0:2}, {1:3,3:5}, {0:2,2:4,6:0}]
    for history in histories:
        completions=[pi for pi in all_cycles if all(pi[i]==j for i,j in history.items())]
        r=len(history)
        assert len(completions)>0
        # A partial n-cycle graph has n-r components; completions=(n-r-1)!.
        from math import factorial
        assert len(completions)==factorial(n-r-1)
        for extra in ({0},{2,5},{1,4},{7}):
            S=extra-set(history)
            if r+len(S)>n//2: continue
            gain=sum(prefix(pi,set(history)|S)-prefix(pi,set(history)) for pi in completions)
            assert F(gain,len(completions))<=F(n,n-r-len(S))
        for k in (1,2):
            if prefix(completions[0],history)>=k: continue
            hist=[0]*n
            for pi in completions: hist[end(pi,k)]+=1
            assert F(max(hist),len(completions))<=F(1,n-r-1)
    print("Random-cycle contraction and insertion: five partial histories PASS")

def synthetic_check():
    n=4096; k=64; s=1; b=4; B=divceil(a_bits(n),b); L=k+B
    posterior=F(1,n-L*s-1)
    union=F(1<<(b*L))*F(L*s,n)**(k-1)
    cap=union+posterior
    assert cap<F(1,4000)
    # First depth not ruled out by the explicit bound (not asserted sufficient).
    minimum=next(t for t in range(1,n//2+1)
                 if F(1<<(b*t))*F(t,n)**(k-1)+F(1,n-t-1)>=F(2,3))
    print(f"Synthetic n={n}, k={k}, s={s}, b={b}: full depth {L}; "
          f"query-only success at L={L} < 1/4000; necessary L >= {minimum}")
    return minimum

def main():
    component_check()
    rng=Random(2026)
    # Non-cycle and single-cycle instances; fixed seed 0 is label 1 in the memo.
    for n,k in ((16,4),(32,8),(256,16)):
        for mode in ("uniform","cycle"):
            if mode=="uniform":
                pi=list(range(n)); rng.shuffle(pi)
            else:
                tail=list(range(1,n)); rng.shuffle(tail); path=[0]+tail
                pi=[0]*n
                for i,x in enumerate(path): pi[x]=path[(i+1)%n]
            x1,l1=full_controller(pi,k,1,4)
            x2,l2=full_controller(pi,k,4,4)
            x3,l3=query_only_serial(pi,k,4)
            x4,l4=side_controller(pi,k,4,2)
            assert x1==x2==x3==x4
            print(f"{mode} n={n}, k={k}: full={l1}, full(s=4)={l2}, query-only={l3}, side(c=2)={l4}")
    for r in (2,3,4,6,8):
        n=1<<(4*r); k=1<<r; B=r
        assert n>=4*k and n>=16
        assert k*B<=1<<(2*r)          # sparse regime, exact arithmetic
        print(f"Refuting family r={r}: n={n}, k={k}, s=1, H=m=1,p=4; "
              f"full upper={k+B}, alleged product={k*B}")
    synthetic_check()
    print("PASS: targeted checks; no general query-only optimum claimed.")

if __name__=="__main__":
    main()
