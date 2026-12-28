#!/usr/bin/env python3
"""Targeted exact witnesses for Phase 8; proofs are in the report.

No floating-point evaluation of exponentials: chosen scores are logarithms
of positive rationals, so their weights and head cancellation are rational.
Large asymptotic thresholds are checked symbolically, not by simulating LLMs.
"""
from fractions import Fraction as F
from itertools import product, permutations, combinations
from math import isqrt


def mul_linear(poly, root):
    result = [F(0)] * (len(poly) + 1)
    for i, x in enumerate(poly):
        result[i] -= root * x
        result[i + 1] += x
    return result


def digits(a, B, r):
    return tuple((a // B**i) % B for i in range(r))


def annulling_heads():
    # A small radix instance; the identical polynomial construction works
    # at B=2^(2M). All label orderings and payloads are explicit here.
    T, B, r = 4, 3, 2
    D = r * (B - 1)**2
    b = 1 + F(1, D * B**2)
    poly = [F(1)]
    for d in range(1, D + 1):
        root = b**(-d)
        poly = [x / (1 - root) for x in mul_linear(poly, root)]
    for d in range(D + 1):
        assert sum(c * b**(-h*d) for h, c in enumerate(poly)) == int(d == 0)
    cases = 0
    for u in range(T):
        ud = digits(u, B, r)
        peak = sum(x*x for x in ud)
        scores = [sum(2*y*x - x*x for x, y in zip(digits(a, B, r), ud))
                  for a in range(T)]
        assert all(0 <= peak-s <= D and abs(s) <= D for s in scores)
        weights = [[b**(h*s) for s in scores] for h in range(D+1)]
        Z = [sum(row) for row in weights]
        # An axis is a permutation: denominators do not depend on order.
        for pi in permutations(range(T)):
            assert all(sum(row[a] for a in pi) == z for row, z in zip(weights, Z))
            for zbits in product((-1, 1), repeat=T):
                outputs = [sum(row[a]*z for a, z in zip(pi, zbits))/den
                           for row, den in zip(weights, Z)]
                actual = sum(c*den*b**(-h*peak)*o
                             for h, (c, den, o) in enumerate(zip(poly, Z, outputs)))
                assert actual == zbits[pi.index(u)]
                cases += 1
    # Check the resource formula at finite boundaries, including M=49.
    for M, m in [(1,16),(5,16),(8,16),(11,22),(49,98),(49,99),(49,196)]:
        rr = (m+2*M-1)//(2*M)
        BB = 2**(2*M)
        assert 2*M*rr <= 2*m
        assert (BB-1)**2 < 2**(10*m+31)
        assert rr <= m
    print("parallel rational annihilator:", cases, "permutation/payload queries")


def exact_real_router():
    # Uniqueness of binary-weighted read at nonintegral rational base.
    T = 8
    b = F(2*T+1, 2*T)
    weights = [b**t for t in range(T)]
    Z = sum(weights)
    inverse = {}
    for bits in product((0,1), repeat=T):
        code = sum(w*x for w,x in zip(weights,bits))/Z
        assert code not in inverse
        inverse[code] = bits
    # 3-bit positional signs; score scale 4 ln 2. Each distinct row gap
    # is >= 8 ln 2, giving target mass > 1/2.
    codes = [tuple(1 if t >> d & 1 else -1 for d in range(3)) for t in range(T)]
    perms = [tuple(range(T)), tuple(reversed(range(T))), (3,0,6,2,7,5,1,4)]
    cases = 0
    for pi in perms:
        read1 = [sum(w*((a>>d)&1) for w,a in zip(weights,pi))/Z for d in range(3)]
        recovered = tuple(sum(inverse[read1[d]][t]<<d for d in range(3)) for t in range(T))
        assert recovered == pi
        for u in range(T):
            i = recovered.index(u)
            w2 = [F(2)**(4*sum(x*y for x,y in zip(codes[i],c))) for c in codes]
            assert 2*w2[i] > sum(w2)
            for payload in [tuple(1 if i==t else -1 for t in range(T)),
                            tuple(-1 if i==t else 1 for t in range(T))]:
                # Router did not consume any payload coordinate.
                assert (sum(w*z for w,z in zip(w2,payload)) > 0) == (payload[i]>0)
                cases += 1
    # Code existence bound and target-gap inequality for all m>=16:
    # (17/16)^8<2, 8m<5(2m-1), and 2^m<2^(6(2m-1))<e^gap.
    assert 17**8 < 2*16**8
    m = 16
    assert 8*m < 5*(2*m-1) and m < 6*(2*m-1)
    print("exact-real label code:", len(inverse), "distinct words;", cases, "adaptive queries")


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def clip(x):
    return min(F(1), x*x)


def det(a,b):
    return a[0]*b[1]-a[1]*b[0]


def normalization_and_martingale():
    # Two axes on 3 rows. Exact nonconstant denominators, both actual
    # head contrasts and their normalized denominator directions.
    T = 3
    arrays = [tuple(zip(a,b)) for a,b in product(permutations(range(T)),repeat=2)]
    def local(t, a):
        x,y = a
        w1 = F(2)**(x-y+t)
        w2 = F(2)**(y-x-t)
        D = F(1+x+2*y+t)
        return w1,w2,(w1*D,-w2*D)
    def X(a0,A,rounded=False):
        vals = [clip(dot(a0,local(t,a)[2])) for t,a in enumerate(A) if a[0]!=0]
        if rounded:
            vals = [F((v*T)//1,T) for v in vals]
        return sum(vals,F(0))
    def mean(a0):
        return sum(X(a0,A) for A in arrays)/len(arrays)
    directions, profiles = [], []
    for A in arrays:
        i = next(t for t,a in enumerate(A) if a[0]==0)
        zs = [sum(local(t,a)[h] for t,a in enumerate(A)) for h in range(2)]
        w = tuple(1/z for z in zs)
        vi = local(i,A[i])[2]
        c = dot(w,vi)
        if c:
            a0 = tuple(x/abs(c) for x in w)
            assert abs(dot(a0,vi))==1
            directions.append(a0)
            profiles.append((a0,vi))
    assert len(set(directions))>1
    U = F(2)
    dirs = list({d for d in directions if mean(d)<=U})
    dirs += [(F(1,1000),F(0)),(F(0),F(1,1000))]
    assert all(mean(d)<=U for d in dirs)
    a,b = max(combinations(dirs,2),key=lambda p:abs(det(*p)))
    dd = det(a,b)
    assert dd
    for v in dirs:
        c1,c2 = det(v,b)/dd,det(a,v)/dd
        assert max(abs(c1),abs(c2))<=1
        assert tuple(c1*x+c2*y for x,y in zip(a,b))==v
    for v,vi in profiles:
        if mean(v)<=U:
            assert max(abs(2*dot(a,vi)),abs(2*dot(b,vi)))>=1
    for v in (a,b):
        assert mean(tuple(2*x for x in v))<=4*mean(v)
    # Verify the transposition coupling of conditional expectations:
    # for any prefix the conditional range for the next entry is <=2.
    count = 0
    for d in [a,b,(F(1,3),F(-2,3))]:
        for rounded in (False,True):
            rows = [(tuple(x[0] for x in A)+tuple(x[1] for x in A),X(d,A,rounded))
                    for A in arrays]
            for l in range(6):
                prefixes = {seq[:l] for seq,_ in rows}
                for prefix in prefixes:
                    groups = {}
                    for seq,val in rows:
                        if seq[:l]==prefix:
                            groups.setdefault(seq[l],[]).append(val)
                    means = [sum(vals)/len(vals) for vals in groups.values()]
                    assert max(means)-min(means)<=2
                    count+=1
        assert all(0<=X(d,A)-X(d,A,True)<=1 for A in arrays)
    print("maximum-volume local directions:",len(dirs),"; conditional ranges:",count)


def payload_denominators_and_affine_route():
    for T in (2,3,4,16,65536):
        N=T-2
        a,b=F(2),F(1,2)
        same=2*N*(a-b)/((N+2*a)*(N+2*b))
        opp=2*(a-b)/(N+a+b)
        assert same<opp
        threshold=(same+opp)/2
        for z in product((-1,1),repeat=2):
            def output(h):
                weights=[F(2)**(h*x) for x in z]
                return sum(w*x for w,x in zip(weights,z))/(N+sum(weights))
            delta=output(1)-output(-1)
            assert delta==(same if z[0]==z[1] else opp)
            assert (delta>threshold)==(z[0]!=z[1])
    # Small label-only affine router, fixed two positions and distinguished
    # label. Affine sign maps exact first mean to a sharp second query.
    routes=0
    for pi in permutations((0,1)):
        marker=sum(2*(a==0)*k for a,k in zip(pi,(-1,1)))/F(2)
        assert marker==(-1,1)[pi.index(0)]
        for z in product((-1,1),repeat=2):
            # Two completely pre-specified possible second queries.
            second=[]
            for q in (-1,1):
                w=[F(2)**(4*q*k) for k in (-1,1)]
                second.append(sum(v*x for v,x in zip(w,z))>0)
            chosen=second[int(marker>0)]
            assert chosen==(z[pi.index(0)]>0)
            routes+=1
    # Sharp affine denoising margin, and an antipodal fixed point.
    A,g,delta=F(8),F(16),F(1,8)
    qmix=(1-delta)*A + delta*(-A)
    assert 2*qmix==(1-delta)*g-2*A*delta
    assert sum((-1,1))/2==0
    print("payload-dependent XOR:",20,"cases; label-only affine routes:",routes)


def thresholds():
    for m in (16,17,32,64,128,256,512):
        T=2**m; H=k=m*m
        for M in (m*m,m**3):
            rad=8*M*T*(H*(M+5)*m+32*k)
            D=isqrt(rad)
            D+=D*D<rad
            U=400*k*k+D+2
            Q=H**3*U+H
            assert U*U<=256*T*m**10
            assert Q*Q<=289*T*m**22
            assert 2*m*(10*m+32)<=24*M
    assert 384*17 < 2**13
    assert 2**(512//2-49)>512**17
    # For m>=512 logarithmic derivative of 2^(m/2)/m^17
    # is >= (ln 2)/2 -17/512>0 (ln 2>1/2).
    assert F(1,4)>F(17,512)
    m = 192
    assert 2**m-1 >= 256*m**2*m**3
    assert 3*(20*m*m+64*m) <= 62*m*m
    assert 384*801 < 2**19
    assert 2**(m-81) > m**6*(m**4+1)
    assert F(1,2)>F(10,m)
    print("resource and separation threshold inequalities: PASS")


if __name__=="__main__":
    annulling_heads()
    exact_real_router()
    normalization_and_martingale()
    payload_denominators_and_affine_route()
    thresholds()
    print("Phase 8 targeted exact checks: PASS")
