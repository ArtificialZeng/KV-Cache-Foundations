#!/usr/bin/env python3
"""Exact targeted certificates for the causal coded-bucket escape.
All interval endpoints are rational; no floating-point softmax approximation.
The analytic report proves the bounds, not these finite checks.
"""
from fractions import Fraction as F
from math import factorial, isqrt
from random import Random
from itertools import product

R = 36
SCALE = 1 << 40
Q = 6
KEY = tuple(product((-1, 1), range(3)))


def ceildiv(a, b):
    return (a + b - 1) // b


def rnd(x):
    x = F(x) + F(1, 2)
    return x.numerator // x.denominator


def exp_interval():
    # 1/sqrt(2) = sqrt(2^239)/2^120. exp series tail <= 2/61! for x<1.
    unit = 1 << 120
    z = isqrt(1 << 239)
    lo, hi = F(z, unit), F(z+1, unit)
    assert 2*lo*lo < 1 < 2*hi*hi
    partial = lambda x: sum(x**i / factorial(i) for i in range(61))
    # Outward-round certified endpoints to a dyadic 100-bit grid; this
    # keeps subsequent exact matrix inversion small.
    l, h = partial(lo), partial(hi) + F(2, factorial(61))
    grid = 1 << 100
    return F((l * grid).numerator // (l * grid).denominator, grid), F(ceildiv((h*grid).numerator, (h*grid).denominator), grid)


AL, AH = exp_interval()
assert 2 < AL < AH < F(9, 4)
AC = (AL+AH)/2


def exponent(i, j):
    return sum(a*b for a,b in zip(KEY[i], KEY[j]))


def epow(a, i, j):
    return a**exponent(i,j)


def edge_interval(i, j):
    return tuple(sorted((epow(AL,i,j), epow(AH,i,j))))


EL = [[edge_interval(i,j)[0] for j in range(Q)] for i in range(Q)]
EH = [[edge_interval(i,j)[1] for j in range(Q)] for i in range(Q)]
E0 = [[epow(AC,i,j) for j in range(Q)] for i in range(Q)]


def invert(mat):
    n = len(mat)
    A = [[F(x) for x in row] + [F(i==j) for j in range(n)] for i,row in enumerate(mat)]
    for i in range(n):
        pivot = next(j for j in range(i,n) if A[j][i])
        A[i], A[pivot] = A[pivot], A[i]
        v = A[i][i]
        A[i] = [x/v for x in A[i]]
        for j in range(n):
            if j != i:
                c = A[j][i]
                A[j] = [u-c*v for u,v in zip(A[j],A[i])]
    return [row[n:] for row in A]


EI = invert(E0)
assert all(sum(E0[i][k]*EI[k][j] for k in range(Q)) == int(i==j)
           for i,j in product(range(Q),repeat=2))
assert max(sum(abs(x) for x in row) for row in EI) < 14
assert max(max(row) for row in EH) < 58
DELTA = max(sum(EH[i][j]-EL[i][j] for j in range(Q)) for i in range(Q))


def coefficients(C, J):
    counts = [sum(i%Q==j for i in range(C)) for j in range(Q)]
    assert sum(counts) == C and min(counts) > 0
    T = C*J
    D0 = [J*sum(counts[j]*E0[i][j] for j in range(Q))+1 for i in range(Q)]
    # Since both E and E0 have inverse norm <14, resolvent identity bounds
    # ||E^-1-E0^-1||_inf <= 196 DELTA. ||D-D0|| <= T DELTA.
    D_upper = max(J*sum(counts[j]*EH[i][j] for j in range(Q))+1 for i in range(Q))
    error = 4*(196*DELTA*D_upper+14*T*DELTA)/min(counts)
    assert error < F(1, 4*SCALE)
    G0 = [[4*EI[j][i]*D0[i]/counts[j] for i in range(Q)] for j in range(Q)]
    nums = [[rnd(x*SCALE) for x in row] for row in G0]
    assert all(abs(n)<1<<63 for row in nums for n in row)
    assert all(abs(F(nums[j][i],SCALE)-G0[j][i])+error < F(1,SCALE)
               for i,j in product(range(Q),repeat=2))
    return counts, nums


def code(nums, P):
    # Round to EVEN integer, also making the layer-1 half-blend integral.
    return [2*rnd(F(sum(n*x for n,x in zip(row,P)), 2*SCALE)) for row in nums]


def read_interval(i, counts, J, total):
    """total[j] is the sum of coded words across actual chunks at label j."""
    lo = hi = F(0)
    for j in range(Q):
        v = counts[j]*total[j]
        a,b = sorted((v*EL[i][j],v*EH[i][j]))
        lo += a
        hi += b
    dl = J*sum(counts[j]*EL[i][j] for j in range(Q))+1
    dh = J*sum(counts[j]*EH[i][j] for j in range(Q))+1
    return min(lo/dl,lo/dh,hi/dl,hi/dh), max(lo/dl,lo/dh,hi/dl,hi/dh)


def recover(i, counts, J, total, target):
    lo,hi = read_interval(i,counts,J,total)
    assert abs(lo-4*target) < F(11,8) and abs(hi-4*target) < F(11,8)
    assert rnd(F(rnd(lo),4)) == rnd(F(rnd(hi),4)) == target
    return target


def pack_raw(rec):
    attrs,y = rec
    first = y+2*attrs[0]+(1<<18)*attrs[1]
    return (first,) if len(attrs)==2 else (first,attrs[2])


def unpack_raw(words,M):
    first = words[0]
    attrs = ((first>>1)&((1<<17)-1),(first>>18)&((1<<17)-1))
    if M==3:
        attrs += (words[1],)
    return attrs,first&1


def recover_prev(records,C,t,T,M):
    """Exact uniform softmax raw bank, including the live previous blend and
    current causal prefix. Do not query or re-run any old token."""
    c=(t-1)//C # zero-based current chunk, including query at T+1
    Fscale=2*(T+1)
    if c==0:
        return []
    prevpar=(c-1)%2
    w=1 if M==2 else 2
    raw=[0]*(2*C*w)
    # Earlier shared archive raw=0; exactly the immediately previous local
    # chunk remains, with raw field blended at 1/2 of its local amplitude.
    for idx in range((c-1)*C,c*C):
        for l,v in enumerate(pack_raw(records[idx])):
            raw[(prevpar*C+idx%C)*w+l] += Fscale*v
    # Current visible raw values are in the opposite parity bank. Query self
    # has zero value. This explicitly includes all current causal positions.
    for idx in range(c*C,min(t,T)):
        for l,v in enumerate(pack_raw(records[idx])):
            raw[((c%2)*C+idx%C)*w+l] += 2*Fscale*v
    out=[rnd(F(x,t)) for x in raw]
    result=[]
    for h in range(C):
        words=[rnd(F(t*out[(prevpar*C+h)*w+l],Fscale)) for l in range(w)]
        result.append(unpack_raw(words,M))
    assert result == records[(c-1)*C:c*C]
    return result


def packed(chunk,M,N):
    buckets=Q//M
    h=ceildiv(N,buckets)
    v=ceildiv(h,R)
    P=[[0]*v for _ in range(Q)]
    for attrs,y in chunk:
        for j,a in enumerate(attrs):
            bucket,offset=divmod(a,h)
            word,bit=divmod(offset,R)
            P[j*buckets+bucket][word] += y<<bit
    return P


def check_instance(C,J,M,pattern,rng):
    T=C*J
    perms=[]
    for _ in range(M):
        a=list(range(T)); rng.shuffle(a); perms.append(a)
    rec=[(tuple(a[t] for a in perms), (rng.randrange(2) if pattern==2 else pattern))
         for t in range(T)]
    counts,nums=coefficients(C,J)
    v=ceildiv(ceildiv(T,Q//M),R)
    total=[[0]*v for _ in range(Q)]
    desired=[[0]*v for _ in range(Q)]
    for c in range(J):
        # Every slot does its normal local attention; it writes for the
        # previous chunk, without looking at the rest of the current chunk.
        local_codes=[]
        for h in range(C):
            prev=recover_prev(rec,C,c*C+h+1,T,M)
            P=packed(prev,M,T)
            slot=h%Q
            local=[code(nums,[P[j][w] for j in range(Q)])[slot] for w in range(v)]
            assert all(x%2==0 and abs(x)<1<<63 for x in local)
            local_codes.append(local)
        for j in range(Q):
            chosen=[val for h,val in enumerate(local_codes) if h%Q==j]
            assert len(chosen)==counts[j] and all(x==chosen[0] for x in chosen)
            for w in range(v):
                total[j][w]+=chosen[0][w]
        prev=rec[(c-1)*C:c*C] if c else []
        P=packed(prev,M,T)
        for i in range(Q):
            for w in range(v):
                desired[i][w]+=P[i][w]
    # Real late query: raw tail from layer 1, all coded earlier data from L.
    tail=recover_prev(rec,C,T+1,T,M)
    h=ceildiv(T,Q//M)
    recovered=[[recover(i,counts,J,[total[j][w] for j in range(Q)],desired[i][w])
                for w in range(v)] for i in range(Q)]
    for j in range(M):
        for u in range(T):
            bucket,off=divmod(u,h); word,bit=divmod(off,R)
            arch=(recovered[j*(Q//M)+bucket][word]>>bit)&1
            local=sum(y for attrs,y in tail if attrs[j]==u)
            assert arch+local == next(y for attrs,y in rec if attrs[j]==u)
    return T*M



def check_pooling_and_radius():
    n, M, r = 17, 3, 5
    rng = Random(31)
    axes = []
    for _ in range(M):
        a=list(range(n)); rng.shuffle(a); axes.append(a)
    ys=[rng.randrange(2) for _ in range(n)]
    dv=M*ceildiv(n,r)
    total=[0]*dv
    for t,y in enumerate(ys):
        for j,axis in enumerate(axes):
            w, bit=divmod(axis[t],r)
            total[j*ceildiv(n,r)+w]+=(n+1)*y*(1<<bit)
    table=[rnd(F(x,n+1)) for x in total]
    for j,axis in enumerate(axes):
        for u in range(n):
            w,bit=divmod(u,r)
            assert (table[j*ceildiv(n,r)+w]>>bit)&1 == ys[axis.index(u)]
    # Fixed-read box radius, exact rational 2x2 illustration. V=1 and
    # P=[[3/4,1/4],[1/4,3/4]], so inverse infinity norm=2, radius=1/2.
    P=[[F(3,4),F(1,4)],[F(1,4),F(3,4)]]
    inv=invert(P)
    radius=1/max(sum(abs(x) for x in row) for row in inv)
    assert radius==F(1,2)
    for o in product((-radius,radius),repeat=2):
        assert max(abs(sum(x*y for x,y in zip(row,o))) for row in inv)<=1
    o=(F(1,2)+F(1,100),-F(1,2)-F(1,100))
    assert max(abs(sum(x*y for x,y in zip(row,o))) for row in inv)>1
    print("Zero-logit direct packing and sharp 2x2 fixed-read radius: exact")


def check_realistic():
    # Fixed widths over the declared T family, and the optional 4096 chunk.
    for C,J in ((512,32),(512,128),(512,256),(4096,32)):
        T=C*J
        counts,nums=coefficients(C,J)
        assert 4*14*(406*J+1) <= 5_820_472
        assert 5_820_472*SCALE+1 < 1<<63
        assert 5_820_472*(1<<R)+1 < 1<<59
        assert 4*(T+1)*(1<<35) < 1<<55
        for M in (2,3):
            h=ceildiv(T,Q//M); v=ceildiv(h,R)
            raw=2*C*(M-1)
            if C==512:
                d=2560 if M==2 else 4096
                assert raw+v<=d and 2*v<=d
            # Test adversarial maximal independent bucket words distributed
            # across J-1 source chunks. No whole-context enumeration.
            for masks in ([0]*Q, [(1<<R)-1]*Q, [(1<<R)-1 if i%2 else 1 for i in range(Q)]):
                chunks=[[0]*Q for _ in range(J)]
                for i,mask in enumerate(masks):
                    for bit in range(R):
                        if (mask>>bit)&1:
                            chunks[1+(i*R+bit)%(J-1)][i] += 1<<bit
                total=[0]*Q
                for P in chunks:
                    U=code(nums,P)
                    assert all(abs(x)<1<<59 for x in U)
                    total=[u+v for u,v in zip(total,U)]
                for i in range(Q):
                    assert recover(i,counts,J,total,masks[i])==masks[i]
    T=131072; C=512
    assert (2*C+ceildiv(ceildiv(T,3),R),4*C+ceildiv(ceildiv(T,2),R))==(2238,3869)
    assert 2560*64<2*T and 4096*64<3*T
    # Exact tighter row-sum enclosure at the largest J, C=512.
    cnt, num=coefficients(C,256)
    assert max(sum(abs(F(x,SCALE)) for x in row)+F(Q,SCALE) for row in num)<56000
    # Reduce coefficient fractional precision to 19 bits using the already
    # certified 40-bit approximation; dyadic resampling error < 2^-19.
    scale32=1<<19
    num32=[[rnd(F(x*scale32,SCALE)) for x in row] for row in num]
    assert F(1,2*scale32)+F(1,SCALE)<F(1,scale32)
    assert 4*(T+1)*((1<<11)-1)<1<<30
    assert 56000*(1<<15)+1<1<<31
    assert (8*C+ceildiv(ceildiv(T,3),15),10*C+ceildiv(ceildiv(T,2),15))==(7009,9490)
    assert 7168*32<2*T and 9728*32<3*T
    for mask in ([0]*Q, [(1<<15)-1]*Q, [1 if i%2 else (1<<15)-1 for i in range(Q)]):
        Pchunk=[[0]*Q for _ in range(256)]
        for i,m in enumerate(mask):
            for k in range(15):
                if (m>>k)&1:
                    Pchunk[1+(k+15*i)%255][i]+=1<<k
        totals=[0]*Q
        for P in Pchunk:
            vals=[2*rnd(F(sum(n*x for n,x in zip(row,P)),2*scale32)) for row in num32]
            assert all(abs(v)<1<<31 for v in vals)
            totals=[a+b for a,b in zip(totals,vals)]
        for i in range(Q):
            assert recover(i,cnt,256,totals,mask[i])==mask[i]
    print("Optional 32-bit code: certified row sums <56000; exact packed decode and widths")
    assert (2*ceildiv(T,44),3*ceildiv(T,44))==(5958,8937)
    print("Realistic checks: fixed 2560/4096 width, T<=131072, packed maxima, normalized exponential intervals")


if __name__ == '__main__':
    rng=Random(20261229)
    cases=0
    for C,J in ((12,3),(13,4),(24,3)):
        for M in (2,3):
            for pattern in (0,1,2):
                cases+=check_instance(C,J,M,pattern,rng)
    print(f"Causal small-instance all-address checks: {cases}; exact tail and archive, including uneven label counts")
    check_realistic()
    check_pooling_and_radius()
    print("PASS: exact targeted addressing-order certificates")
