#!/usr/bin/env python3
"""Small, deterministic witnesses for Phase 1. No learned-model benchmark.

Implements explicit row-address scans and exact B0=1 value blending, with the
winner of a separated softmax score rounded to an integral payload (proof in
memo). No function-table oracle is called by the chunk reader. The reference
function composition at the end is used only to check outputs.
"""
from dataclasses import dataclass
from fractions import Fraction
from random import Random

@dataclass(frozen=True)
class State:
    j: int
    y: int
    hops: int

@dataclass(frozen=True)
class Token:
    addr: tuple | None   # None = unique global miss sentinel
    raw: State
    live: bool = True

def pack(v):
    return (v.j, v.j*v.j, v.y, v.y*v.y, v.hops)

def unpack(v):
    j,j2,y,y2,hops = v
    assert j*j==j2 and y*y==y2
    return State(j,y,hops)

def slots(raw, a=None, b=None):
    """Invariant raw slot; separately marked first/post-layer summaries."""
    def one(v,scale):
        return (0,0,0,0,0,0) if v is None else (scale,*(scale*x for x in pack(v)))
    return one(raw,1)+one(a,2)+one(b,2)

def blend(a,b):
    v=tuple(Fraction(x+y,2) for x,y in zip(a,b))
    assert all(x.denominator==1 for x in v)
    return tuple(int(x) for x in v)

def score(q, addr, M):
    # q·k/sqrt(d_h) = -2M[(j-i)^2+(y-x)^2]; sentinel scores -M.
    if addr is None:
        return -M
    i,x=addr
    j,y=q.j,q.y
    return 2*M*(2*j*i-i*i-j*j+2*y*x-x*x-y*y)

def decode(payload):
    for start in (12,6,0):
        m=payload[start]
        if m:
            assert m in (1,2)
            v=payload[start+1:start+6]
            assert all(x%m==0 for x in v)
            return unpack(tuple(x//m for x in v))
    return None

def run(tokens,C,variant):
    """Forward pass of the marked two-block reader, no raw table replays."""
    M=20*(len(tokens)+2).bit_length()
    history=[]                         # commits and the previous local slots
    outputs=[]
    for offset in range(0,len(tokens),C):
        batch=tokens[offset:offset+C]
        x=[v.raw for v in batch]
        local=[]
        for layer in (0,1):
            values=[slots(v.raw if v.live else None,
                          x[i] if layer==1 and v.live else None)
                    for i,v in enumerate(batch)]
            local.append(values)
            new=[]
            for pos,source in enumerate(x):
                visible=[]
                for addr, deep, prev0, prev1, chunk_id in history:
                    value=blend(deep, (prev0,prev1)[layer]) if chunk_id==offset//C-1 else deep
                    visible.append((score(source,addr,M),value))
                for i in range(pos+1):
                    visible.append((score(source,batch[i].addr,M),values[i]))
                best=max(s for s,_ in visible)
                assert best in (0,-M)
                winners=[p for s,p in visible if s==best]
                assert len(winners)==1
                assert all(s<=best-M for s,_ in visible if s!=best)
                target=decode(winners[0])
                # The selected row starts at the target state. A seed's
                # raw/summary is a copied start, not an extra function step.
                if target is None:
                    new.append(source)
                else:
                    new.append(State(target.j,target.y,source.hops+target.hops))
            x=new
        for i,v in enumerate(batch):
            deep=local[1][i] if variant=='reusekv' else slots(v.raw if v.live else None,
                                                            b=x[i] if v.live else None)
            history.append((v.addr,deep,local[0][i],local[1][i],offset//C))
        outputs.extend(x)
    return outputs

def sentinel(k):
    return Token(None,State(k+1,0,0),False)
def delimiter(k,x):
    return Token((k+2+x,0),State(k+1,0,0),False)
def row(i,x,f):
    return Token((i,x),State(i+1,f[x-1],1))
def seed(x):
    return Token((0,0),State(1,x,0))
def suffix(k,i):
    # No seed is embedded in the suffix; it must read the seed address.
    return Token((k+100+i,0),State(0,0,0),False)

def aligned(N,J,q,last,maps,x0,pad=0,reverse=True):
    k=(J-1)*q+last
    assert len(maps)==k
    tables=list(range(k,0,-1)) if reverse else list(range(1,k+1))
    tok=[]
    cursor=0
    for ch in range(J):
        count= q if ch<J-1 else last
        if ch==0: tok.append(sentinel(k))
        elif ch<J-1: tok.append(delimiter(k,ch))
        for i in tables[cursor:cursor+count]:
            tok.extend(row(i,x,maps[i-1]) for x in range(1,N+1))
        cursor+=count
    tok.append(seed(x0))
    tok.extend(suffix(k,i) for i in range(pad))
    return tok,q*N+1

def target(maps,x):
    for f in maps: x=f[x-1]
    return x

def report(label,tok,C,variants=('reusekv','sharekv')):
    results=[]
    for v in variants:
        z=run(tok,C,v)[-1]
        results.append(f'{v}: j={z.j}, y={z.y}, hops={z.hops}')
    print(f'{label}: n={len(tok)}, C={C}, J={(len(tok)+C-1)//C}; '+' | '.join(results))

def maps_for(N,k,seedval):
    rng=Random(seedval)
    return [tuple(rng.randrange(1,N+1) for _ in range(N)) for _ in range(k)]

def forward_small(maps,x0,variant):
    """Finite full-table prefix witness, N small, one table per chunk.
    Simulates N raw-read heads and N prior-component heads at the last
    row of each table. Values obtained by explicit scans, not a lookup
    into the reference map by the late query. Commit is after block 1
    for reusekv and after block 2 (identity on the prefix) for sharekv.
    The input layout is N rows plus a header, except final rows + seed.
    """
    N=len(maps[0])
    committed=None
    for i,f in enumerate(maps,1):
        visible=[(a,v) for a,v in enumerate(f,1)]  # explicit current row tokens
        # Each head's raw key match is exactly one token.
        raw=[]
        for a in range(1,N+1):
            hits=[v for b,v in visible if b==a]
            assert len(hits)==1
            raw.append(hits[0])
        if committed is None:
            prefix=list(range(1,N+1))
        else:
            # prev local summary empty, committed slot doubled: alpha=1/2
            prefix=[int(Fraction(v,2)) for v in committed]
            assert all(2*x==v for x,v in zip(prefix,committed))
        # One-hidden-layer equality-gated selection; no external oracle.
        R=lambda x:max(0,x)
        G=lambda z,t:R(z+(N+1)*t)-R((N+1)*t)
        out=[sum(G(raw[j-1],y-j)-G(raw[j-1],y-j-1)
                 for j in range(1,N+1)) for y in prefix]
        # Sharekv's second block leaves prefix unchanged.
        committed=[2*v for v in out]
    # The late seed reads the final row's layer-2 local summary.
    result=sum(v//2 for j,v in enumerate(committed,1) if j==x0)
    assert result==target(maps,x0)
    return result

def arithmetic_check():
    # Conservative bounds used in the memo, exact rational comparisons.
    for q in (4,5,8,16):
        Q=1<<q; M=20*q
        assert Fraction(32896,Q**14)<Fraction(1,2*Q**8)
        assert Fraction(8192*M,Q**9)+Fraction(2048*M,Q**6)<1
        assert Fraction(128,Q**17)<Fraction(1,2*Q**8)
    # Verify the marker-priority circuit on the valid cases, including blend.
    U=100
    def G(z,t):
        return max(0,z+(U+1)*t)-max(0,(U+1)*t)
    for old in (1,9):
        for raw in (0,1):
            for a in (0,1,2):
                for b in (0,1,2):
                    if not raw and (a or b): continue
                    zr,za,zb=3*raw,7*a,11*b
                    value=(G(old,-raw)+G(zr,raw-1-4*(a+b))
                           +G(za,a-1-4*b)-G(za,a-2-4*b)
                           +Fraction(G(za,a-2-4*b),2)
                           +G(zb,b-1)-G(zb,b-2)+Fraction(G(zb,b-2),2))
                    expected=11 if b else 7 if a else 3 if raw else old
                    assert value==expected
    print('Finite-grid margin and marker-priority arithmetic: PASS')

def main():
    arithmetic_check()
    N=4
    # q=3 in all completed chunks; two tables in final chunk.
    # Each finite test is for arbitrary non-bijective maps sampled deterministically;
    # all-input correctness follows from the memo's induction, not enumeration.
    for J in (2,3,4):
        k=3*J-1
        maps=maps_for(N,k,J)
        tok,C=aligned(N,J,3,2,maps,2)
        out=run(tok,C,'sharekv')[-1]
        assert (out.j,out.y,out.hops)==(k+1,target(maps,2),k)
        report(f'reverse share family k={k}',tok,C)
        fwd,_=aligned(N,J,3,2,maps,2,reverse=False)
        for v in ('sharekv','reusekv'):
            z=run(fwd,C,v)[-1]
            assert z.j==3 and z.hops==2
        report(f'forward same matrices k={k}',fwd,C)
        # One table per chunk, final seed in its own row of the last chunk.
        k=J
        maps=maps_for(N,k,100+J)
        t,c=aligned(N,J,1,1,maps,3)
        for v in ('reusekv','sharekv'):
            z=run(t,c,v)[-1]
            assert (z.j,z.y,z.hops)==(k+1,target(maps,3),k)
        report(f'reverse one-table/chunk k={k}',t,c)
    # Reuse pre-L has a four-hop success despite contracted block depth 3.
    maps=maps_for(N,4,91)
    t,c=aligned(N,2,2,2,maps,1)
    assert run(t,c,'reusekv')[-1].y==target(maps,1)
    assert run(t,c,'reusekv')[-1].hops==4
    report('two-chunk pre-L k=4',t,c)
    # At exactly the same instance, one suffix crosses the boundary.
    for pad in (1,c):
        tp=t+[suffix(4,i) for i in range(pad)]
        report(f'post-seed padding T_pad={pad}',tp,c)
    maps=maps_for(N,5,92)
    t,c=aligned(N,2,3,2,maps,1)
    report('share unpadded',t,c)
    report('share one suffix (same chunk)',t+[suffix(5,0)],c)
    # Split tables: no inserted block delimiters except sentinel; C deliberately
    # bisects both tables. Permuted rows use the same maps but varied visibility.
    maps=tuple(tuple((x % 9)+1 for x in range(1,10)) for _ in range(5))
    # Shift mapping over [9]; x0=1, output=6 if all five maps completed.
    rows=[row(i,x,maps[i-1]) for i in range(5,0,-1) for x in range(1,10)]
    ts=[sentinel(5)]+rows+[seed(1)]
    for C in (24,16,12):
        report('split reversed tables k=5',ts,C)
    shuffled=rows[:]
    Random(7).shuffle(shuffled)
    for C in (24,16,12):
        report('adversarial-order diagnostic k=5', [sentinel(5)]+shuffled+[seed(1)],C)
    # Single-function path with opposite row visibility, no multi-table expansion.
    # Reuse the same reader with j=1 throughout, no hop-budget gating.
    for J in (2,3,4):
        C=5; N=J*C-2
        for down in (True,False):
            f=tuple(max(1,x-1) if down else min(N,x+1) for x in range(1,N+1))
            rows=[Token((1,x),State(1,f[x-1],1)) for x in range(1,N+1)]
            ts=[sentinel(1)]+rows+[seed(N if down else 1)]
            for v in ('reusekv','sharekv'):
                z=run(ts,C,v)[-1]
                ref=N if down else 1
                for _ in range(z.hops): ref=f[ref-1]
                assert ref==z.y
            report(('single-function descending' if down else 'single-function ascending')+f' domain={N}',ts,C)
    for J in (2,3,4):
        maps=maps_for(4,J,241+J)
        print(f'forward full-prefix variant: N=4, C=5, n={5*J}, k={J}; '
              f'reuse={forward_small(maps,3,"reusekv")}, share={forward_small(maps,3,"sharekv")}')
    # Exact counterexample to Wang's (*) in its own locality controller model.
    # n=64, k=4, s=1, L=4. Explicit cyclic permutation as sample; proof holds for all.
    pi={i:i+1 for i in range(1,64)}; pi[64]=1
    z=1; trace={0}
    for l in range(4):
        trace.add(z); z=pi[z]
    assert 2 in trace and z==5 and len(trace)==5
    print('Wang scalar-chain trace: {0,1,2,3,4}; z_1=2 in trace. General serial controller makes (*) LHS=1, RHS<=5/63.')
    print('PASS: targeted finite witnesses; no inference of general optimality.')
if __name__=='__main__': main()
