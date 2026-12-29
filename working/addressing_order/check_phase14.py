#!/usr/bin/env python3
"""Lean exact certificates for Phase 14. No float arithmetic or dependencies.

The rational-base version of Theorem A is executed end to end; the
finite-word-query variant uses the analytic Hermite--Lindemann argument.
Small instances deliberately also use collision-heavy channels; the
per-input probability guarantee is the separate exact union bound.
"""
from fractions import Fraction as F
from itertools import product
from random import Random

def blocks(T):
    m = T.bit_length() - 1
    assert T == 1 << m
    out, pos = [], 0
    for k in range(m-1, -1, -1):
        out.append(tuple(range(pos, pos+(1<<k))))
        pos += 1 << k
    out.append((T-1,))
    assert tuple(t for b in out for t in b) == tuple(range(T))
    return out

def inverse_digit_stream(observation, Z, T, t):
    """t is prefix size. Exact modular recovery from the actual read."""
    den, num = 4*T, 4*T+1
    N = observation * Z * den**t
    assert N.denominator == 1
    N = N.numerator
    digits = []
    for s in range(t, 0, -1):
        d = N % den
        assert 0 <= d < 2*T
        digits.append(d)
        N, rem = divmod(N - num**s*d, den)
        assert rem == 0
    assert N == 0
    return tuple(reversed(digits))

def bit_signs(v, k):
    return tuple(1-2*((v>>(k-1-i))&1) for i in range(k))

def prefix(v, m, k):
    return v >> (m-k) if k else 0

def beta(q, k):
    return sum(a*b for a,b in zip(q,k))

def grid(x, T):
    return F(round(x*T**6), T**6)

def decoder_weight(q, key):
    # position channel unused; the finite rational weight is exactly 2^dot.
    return F(2)**beta(q,key)

def inverse_entry(v, r, k):
    # B_2^{-1} = [[8/15,-2/15],[-2/15,8/15]].
    d = (v^r).bit_count()
    return F(8,15)**(k-d)*F(-2,15)**d

def verify_inverse():
    for k in range(5):
        n=1<<k
        for u in range(n):
            for r in range(n):
                got=sum(decoder_weight(bit_signs(u,k),bit_signs(v,k)) *
                        inverse_entry(v,r,k) for v in range(n))
                assert got == (u==r)
        for v in range(n):
            assert sum(abs(inverse_entry(v,r,k)) for r in range(n)) == F(2,3)**k
    print("Kronecker inverse and exact infinity norms: k=0..4 PASS")

def gf2_affine(x, rows, off):
    return sum((((x&r).bit_count()&1)^((off>>i)&1))<<i
               for i,r in enumerate(rows))

def verify_hash():
    # All affine maps 3 bits -> 2 bits, for every pair of distinct inputs.
    for x in range(8):
        for y in range(x+1,8):
            counts=[[0]*4 for _ in range(4)]
            for rows in product(range(8),repeat=2):
                for off in range(4):
                    counts[gf2_affine(x,rows,off)][gf2_affine(y,rows,off)]+=1
            assert all(z==16 for row in counts for z in row)
    print("Exact affine pairwise independence: 28 input pairs PASS")

def simulate(T, M, C, P, seed, shared, late_blend):
    rng=Random(seed)
    m=T.bit_length()-1
    assert T%C==0 and C>=2 and P&(P-1)==0
    # Per-axis independent permutations.
    labels=[rng.sample(range(T),T) for _ in range(M)]
    payload=[[rng.choice((-1,1)) for _ in range(T)] for _ in range(M)]
    if shared:
        payload=[payload[0][:] for _ in range(M)]
    raw=[tuple(2*labels[j][t]+(1+payload[j][t])//2 for j in range(M))
         for t in range(T)]
    hh=[rng.randrange(T) for _ in range(M*T)]
    cc=[rng.randrange(P) for _ in range(M*T)]
    queryid=lambda j,u: j*T+u
    bs=blocks(T)
    info={}
    sources=[]
    for l in range(1,len(bs)-1):
        dst,src=bs[l],bs[l-1]
        sources.append(src)
        for v,t in enumerate(dst):
            info[t]=(src,len(dst).bit_length()-1,v)
    src=bs[-2]+bs[-1]
    sources.append(src)
    info[T-1]=(src,0,0)
    assert tuple(t for group in sources for t in group)==tuple(range(T))
    B=F(4*T+1,4*T)
    K0=[(F(t+1,T),(0,)*m) for t in range(T)]
    Akeys,Araw,Adir=[],[],[]
    for t in range(T):
        # Causal read using the actual chunk-dependent bank.
        terms=[]
        for s in range(t+1):
            cb,tb=s//C,t//C
            if cb==tb:
                key,digits,dirv=K0[s],raw[s],{}
            elif cb==tb-1:
                key=((K0[s][0]+Akeys[s][0])/2,
                     tuple(F(x+y,2) for x,y in zip(K0[s][1],Akeys[s][1])))
                digits=tuple(F(x+y,2) for x,y in zip(raw[s],Araw[s]))
                dirv={h:v/2 for h,v in Adir[s].items()}
            else:
                key,digits,dirv=Akeys[s],Araw[s],Adir[s]
            assert key[0]==F(s+1,T) and digits==raw[s]
            # First query uses only positional coordinate; router ignores directory.
            terms.append((B**(key[0]*T).numerator,digits))
            assert (key[0]*T).denominator==1
        Z=sum(w for w,_ in terms)
        decoded=[]
        for j in range(M):
            o=sum(w*d[j] for w,d in terms)/Z
            decoded.append(inverse_digit_stream(o,Z,T,t+1))
            assert decoded[-1]==tuple(raw[s][j] for s in range(t+1))
        lookup=(0,)*m
        vals={}
        if t in info:
            src,k,v=info[t]
            assert max(src)<=t
            lookup=bit_signs(v,k)+(0,)*(m-k)
            for s in src:
                for j in range(M):
                    d=decoded[j][s]
                    u,z=d//2,2*(d%2)-1
                    q=queryid(j,u)
                    r=prefix(hh[q],m,k)
                    c=cc[q]
                    vals[c]=vals.get(c,F(0))+inverse_entry(v,r,k)*z
            vals={c:grid(x,T) for c,x in vals.items()}
        scale=2 if late_blend and t>=T-C else 1
        assert all(abs(x*scale)<=2*M*T and (x*T**6).denominator==1 for x in vals.values())
        Akeys.append((F(t+1,T),tuple(scale*x for x in lookup)))
        Araw.append(raw[t]); Adir.append({c:scale*x for c,x in vals.items()})
    good=bad=0
    for j in range(M):
        for u in range(T):
            q=queryid(j,u); h=bit_signs(hh[q],m); c=cc[q]
            numerator=F(0); Z=F(0)
            for s,(key,dirv) in enumerate(zip(Akeys,Adir)):
                f=F(1,2) if late_blend and s>=T-C else F(1)
                keyhash=tuple(f*x for x in key[1])
                assert all(x.denominator==1 for x in keyhash)
                w=F(2)**int(beta(h,keyhash))
                numerator+=w*f*dirv.get(c,F(0)); Z+=w
            target=labels[j].index(u)
            expected=0; collisions=0
            for src in sources:
                k=(len(src)//2).bit_length()-1
                for s in src:
                    for jj in range(M):
                        qq=queryid(jj,labels[jj][s])
                        if cc[qq]==c and prefix(hh[qq],m,k)==prefix(hh[q],m,k):
                            expected+=payload[jj][s]
                            collisions+=(qq!=q)
            assert Z>0 and abs(numerator-expected)<=F(1,2*T**3)
            if not collisions:
                assert expected==payload[j][target]
                assert (numerator>0)==(payload[j][target]>0)
                good+=1
            else:
                bad+=1
    return good,bad

def verify_recurrence():
    good=bad=0; models=0
    for T in (8,16):
        for M in (2,3):
            m=T.bit_length()-1
            for C in (2,4,T):
                for P in (4,1<<(32*M*m-1).bit_length()):
                    for shared in (False,True):
                        for blend in (False,True):
                            a,b=simulate(T,M,C,P,41+M+T,shared,blend)
                            models+=1;good+=a;bad+=b
    assert good and bad
    print(f"Actual prefix inversion + causal directory + single read: {models} configurations, "
          f"{good} collision-free queries, {bad} collision stress queries PASS")

def verify_affine_copy():
    # One-dimensional arbitrary public coefficients, changing at chunk cuts.
    # Each row's prefix reads fixed weights over raw/previous blends/archives.
    # Substituting local feature coefficients must preserve exact output.
    T=8
    local=[(F(t+1),F((-1)**t*(t+2))) for t in range(T)]
    for C in (2,4,8):
        archived=[]; coeff=[]
        for t in range(T):
            literal=local[t][1]
            coeff_t=[F(0)]*(2*T); coeff_t[2*t+1]=1
            for s in range(t+1):
                w=F(s+1,(t+1)*(t+2)//2)
                if s//C==t//C:
                    a=F(0)
                elif s//C==t//C-1:
                    a=F(1,2)
                else:
                    a=F(1)
                z=(1-a)*local[s][0]
                if a: z+=a*archived[s]
                literal+=3*w*z
                coeff_t[2*s]+=3*w*(1-a)
                if a:
                    coeff_t=[x+3*w*a*y for x,y in zip(coeff_t,coeff[s])]
            archived.append(literal);coeff.append(coeff_t)
            assert literal==sum(c*x for c,x in zip(coeff_t,sum((list(v) for v in local),[])))
        for w in (list(range(1,T+1)),list(range(T,0,-1))):
            combined=[sum(w[s]*coeff[s][i] for s in range(T)) for i in range(2*T)]
            assert sum(w[s]*archived[s] for s in range(T))==sum(c*x for c,x in zip(combined,sum((list(v) for v in local),[])))
    # Input-dependent query counterexample on a causal pair.
    f={(x,y):F(x)/(1+F(3)**y) for x,y in product((-1,1),repeat=2)}
    assert all(f[x,y]==F(x,2)-F(x*y,4) for x,y in f)
    assert f[1,1]-f[1,-1]-f[-1,1]+f[-1,-1]==-1
    print("Affine copy-forward elimination at C=2,4,8 and mixed-difference obstruction PASS")

def verify_parameters():
    assert F(15,16)**2/6 > F(7,48)
    assert 1-F(1,10)/F(7,48)==F(11,35)
    assert F(11,35)-F(1,8)==F(53,280)>F(23,128)
    assert F(4,128)+F(4,2**16-1)<F(1,16)
    assert F(1,15)>F(1,32)
    assert 2048*65536==2**27
    assert 65*64**4 < 2**(64-28)
    for m in (64,65):
        assert 65*m**4 < 2**(m//2) and (m+2)**4<2*m**4
    assert 65*16**4 < 2**(2*16)
    for m in (16,64,1024):
        h=66*m**6; K=8*m**4
        P=(800*m**4)**4
        Q=h**3*P*(16*(6*h*m+64)+2*(100*(K+1))**2+2)+h
        assert Q<=2**82*m**42
    assert 2**1024>2**98*1024**46
    assert 1025**46 < 2*1024**46
    for kind in ("m2","m3","48","12"):
        first=None
        for m in range(16,101):
            T=1<<m; M={"m2":m*m,"m3":m**3,"48":48,"12":12}[kind]
            P=1<<(32*M*m-1).bit_length(); dv=M+P; p=10*m+32
            assert F(2*M*m,P)<=F(1,16)
            assert P<64*M*m and dv<=65*m**4
            assert M*T<T*T
            # Signed fixed point 6m fractional bits, 3m+2 integer bits,
            # and room for a sign and the doubled storage magnitude.
            assert 9*m+3<=p and 2*M*T<T**3
            if dv<2**(m//2) and first is None:
                first=(m,dv,2**(m//2))
        assert first is not None
        print(f"Balanced strict-width first crossing {kind}: {first}")
    print("Range, precision, conservative rank constants and collision bounds PASS")

if __name__=="__main__":
    verify_inverse()
    verify_hash()
    verify_recurrence()
    verify_affine_copy()
    verify_parameters()
    print("Phase 14: all targeted exact certificates PASS")
