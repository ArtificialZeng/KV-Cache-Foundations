#!/usr/bin/env python3
"""Focused exact certificates for Addressing Order Phase 2.

These are certificates of finite geometry, format bounds and example reads;
the asymptotic statements are proved analytically in phase2_report.md.
No float arithmetic, dependencies, or answer-table-sized verification loops.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb, isqrt
from random import Random


def ceil_sqrt(n):
    r = isqrt(n)
    return r + (r * r != n)


def pow2(n):
    return F(2) ** n


def rank(rows):
    basis = {}
    for x in rows:
        while x:
            i = x.bit_length() - 1
            if i in basis:
                x ^= basis[i]
            else:
                basis[i] = x
                break
    return len(basis)


def good(rows, m, g, b):
    # A nonzero vector supported on <=floor(g/16) output symbols
    # would lie in the kernel of the rows left after deleting those symbols.
    t = g // 16
    for deleted in combinations(range(g), t):
        deleted = set(deleted)
        if rank(row for i, row in enumerate(rows) if i // b not in deleted) != m:
            return False
    return True


def fixed_code(m, g, b):
    rng = Random(20261229 + 100 * m + b)
    for trial in range(1, 100):
        rows = [rng.getrandbits(m) for _ in range(b * g)]
        if good(rows, m, g, b):
            return rows, trial
    raise AssertionError("certificate search failed")


def symbols(x, rows, b):
    return [
        sum(((r & x).bit_count() & 1) << j for j, r in enumerate(rows[i:i+b]))
        for i in range(0, len(rows), b)
    ]


def octet(i):
    a, b = (3, 1) if i & 1 else (1, 3)
    return (-a if i & 2 else a, -b if i & 4 else b)


def dist2(a, b):
    return sum((x-y)**2 for x, y in zip(a, b))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def circle64():
    radius = 1105
    points = set()
    for x in range(-radius, radius+1):
        y = isqrt(radius*radius-x*x)
        if x*x+y*y == radius*radius:
            points.update(((x, y), (x, -y)))
    assert len(points) == 108
    chosen = [min(points)]
    points.remove(chosen[0])
    while len(chosen) < 64:
        q = max(points, key=lambda a: (min(dist2(a, b) for b in chosen), a))
        points.remove(q)
        chosen.append(q)
    assert all(dot(a, a) == radius*radius for a in chosen)
    assert min(dist2(a, b) for a, b in combinations(chosen, 2)) == 4160
    return chosen


def codeword(a, rows, b, alphabet, width):
    out = tuple(x for j in symbols(a-1, rows, b) for x in alphabet[j])
    assert len(out) <= width
    return out + (0,) * (width-len(out))


def geometry(circ):
    assert (F(39, 32)**3 < 2 and F(319, 256)**3 < 2)
    assert min(dist2(a, b) for a, b in combinations(map(octet, range(8)), 2)) == 4
    for m in (16, 17, 32, 64):
        for narrow in (False, True):
            g = (m+3)//4 if narrow else m//2
            b = 6 if narrow else 3
            # Verify the union bound at these public lengths, using integer
            # ball sizes rather than rounding real exponents.
            ball = sum(comb(g, j)*((1 << b)-1)**j for j in range(g//16+1))
            assert ((1 << m)-1)*ball < 1 << (b*g)
            rows, trial = fixed_code(m, g, b)
            assert good(rows, m, g, b)
            assert rank(rows) == m
            width = 2*g if narrow else m
            alphabet = circ if narrow else [octet(i) for i in range(8)]
            d = width*2
            s = F(ceil_sqrt(64*d), 256) if narrow else F(ceil_sqrt(256*d))
            # s/sqrt(d) >= 1/32 or 16, exactly by squaring.
            lb = F(1, 32) if narrow else F(16)
            assert s*s >= lb*lb*d
            # Small literal address set: shared K across two independent
            # adversarial permutations, with all one-target-vs-opposite bits.
            rng = Random(1187)
            n = 12
            labels = list(range(1, n+1))
            perm = labels[:]
            rng.shuffle(perm)
            perm2 = perm[::-1]
            codes = {a: codeword(a, rows, b, alphabet, width) for a in labels}
            keys = [codes[a]+codes[z] for a, z in zip(perm, perm2)]
            sq = (1105**2 if narrow else 10)*g
            assert all(dot(c, c) == sq for c in codes.values())
            gap = 4*g if narrow else 2*g
            for j, order in enumerate((perm, perm2)):
                for u in labels:
                    q = ((0,)*width + codes[u]) if j else (codes[u] + (0,)*width)
                    raw = [dot(q, k) for k in keys]
                    target = order.index(u)
                    assert raw[target] == sq
                    deficits = [sq-v for i, v in enumerate(raw) if i != target]
                    deficits.append(sq)  # query self score zero
                    for deficit in deficits:
                        assert lb*deficit >= gap
                    # Exact conservative mass of every opponent, for actual
                    # softmax; e > 8/3. Worst payloads all oppose the target.
                    mass = len(deficits)*F(3, 8)**gap
                    assert mass < F(1, 8)
                    assert 1/(1+mass) > F(1, 2)
                    assert mass/(1+mass) < F(1, 2)
            print(f"code m={m}, {'narrow' if narrow else 'octet'}, "
                  f"groups={g}, good matrix trial={trial}: certified")
    assert F(8, 3)*F(3, 4)**16 < F(1, 8)
    assert F(33, 1024)*1105**2*F(19, 64) < 12_000
    print("Regime I: small-description codes, sphere margin, all toy addresses PASS")


def constants(m):
    # Rational enclosures for sqrt(2), log(2)=2 atanh(1/3).
    b = 2*m+48
    lo = F(isqrt(2 << (2*b)), 1 << b)
    hi = lo + pow2(-b)
    assert lo*lo <= 2 < hi*hi
    n = m+16
    loglo = 2*sum(F(1, (2*i+1)*3**(2*i+1)) for i in range(n))
    loghi = loglo + F(2, 3**(2*n+1))*F(9, 8)
    low, high = 16*lo*loglo, 16*hi*loghi
    den = 1 << (2*m+10)
    c = F(round((low+high)*den/2), den)
    assert max(abs(c-low), abs(c-high)) <= F(1, den)
    assert F(1, 2) < loglo < loghi < 1
    assert 0 < c < 24
    return c, (lo, hi), (loglo, loghi)


def query(c, u, m):
    den = 1 << (m+8)
    return F(round(den*c*u), den)


def interval_scale(v, bounds):
    a, b = (v*x for x in bounds)
    return min(a, b), max(a, b)


def check_delta(q, a, u, sqrt_bounds, log_bounds):
    slo, shi = interval_scale(q*a, (1/sqrt_bounds[1], 1/sqrt_bounds[0]))
    llo, lhi = interval_scale(16*u*a, log_bounds)
    assert -F(1, 256) < slo-lhi <= shi-llo < F(1, 256)


def read_intervals(axis, payloads, u, c, m, sq, log, self_slot):
    # e^delta in [255/256, 256/255] whenever |delta| < 1/256.
    # Bound actual continuous attention before output rounding, not just
    # the idealized compensated ratio. All ideal powers are exactly dyadic.
    q = query(c, u, m)
    base = []
    comp = []
    for a in axis:
        check_delta(q, a, u, sq, log)
        base.append(pow2(16*u*a))
        comp.append(base[-1]*pow2(-8*a*a))
    low, high = F(255, 256), F(256, 255)
    Zlo, Zhi = self_slot+low*sum(base), self_slot+high*sum(base)
    Dlo, Dhi = low*sum(comp)/Zhi, high*sum(comp)/Zlo
    Ulo = low*sum(y*w for y, w in zip(payloads, comp))/Zhi
    Uhi = high*sum(y*w for y, w in zip(payloads, comp))/Zlo
    # Worst-case relative output rounding |err| <=1/8.
    correct = payloads[axis.index(u)]
    if correct:
        assert 2*F(7, 8)*Ulo > F(9, 8)*Dhi
    else:
        assert 2*F(9, 8)*Uhi < F(7, 8)*Dlo
    return correct


def compensate():
    count = 0
    m = 16
    c, sq, log = constants(m)
    rng = Random(42)
    for n in (5, 6, 12):
        axis1 = list(range(1-(n+1)//2, n+1-(n+1)//2))
        axis2 = axis1[:]
        rng.shuffle(axis2)
        for axis in (axis1, axis2):
            for u in axis:
                for target in (0, 1):
                    payloads = [target if a == u else 1-target for a in axis]
                    for self_slot in (0, 1):
                        assert read_intervals(axis, payloads, u, c, m, sq, log, self_slot) == target
                        count += 1
    assert F(4, 255) < F(1, 60)
    assert F(7, 9)*F(60, 61) > F(1, 2) > F(9, 7)/60
    # Full-KV parabolic control including self.
    a = F(3, 8)**4
    assert 2*a/(1-a)+a < F(1, 8)
    print(f"Regime II: {count} interval-certified adversarial reads, both self conventions PASS")


def budgets():
    # Real lengths, no allocation of an exponentially large mantissa.
    for T in (65536, 131072, 1_000_000, 10_000_000, 10**12, 1 << 64):
        m = (T-1).bit_length()
        r, e = 2*m+16, 2*m+8
        c, sq, log = constants(m)
        for u in (-T, -T//2, 0, T//2, T):
            q = query(c, u, m)
            assert abs(q) < 24*T
            assert q.numerator.bit_length() <= r
            for a in (-T, T):
                check_delta(q, a, u, sq, log)
        assert 104*T*T+m+1 < 1 << (e-1)
        assert 8*T*T < 1 << (e-1)
        assert r+e+2 <= 4*m+32
        assert m < isqrt(T)
        assert T*F(3, 8)**(m-1) < F(1, 8)
        print(f"T={T}: d_v={m}, p_integer={2*m+16}, "
              f"p_extended={4*m+32}, exponent bounds PASS")


def sharp_range_and_coins():
    for n in (1, 2, 3, 4, 5, 12, 17, 32):
        # Work in units tau; neighbor log-ratios at the minimizer are -1.
        c = F(n+1, 2)
        g = {a: -(a-c)**2 for a in range(1, n+1)}
        assert max(g.values())-min(g.values()) == (n-1)**2//4
        for i in g:
            q = 2*(i-c)
            for a in (i-1, i+1):
                if a in g:
                    assert q*(a-i)+g[a]-g[i] == -1
        # Linear tilt still satisfies discrete curvature; no smaller range.
        for slope in (F(-3, 7), F(2, 3)):
            tilt = {a: g[a]+slope*a for a in g}
            assert max(tilt.values())-min(tilt.values()) >= (n-1)**2//4
    for n in (3, 5, 9, 17):
        h = n//2
        # Corollary 5, tau=1; exponentially unequal scalar key gaps.
        gaps = [3**min(i-1, n-1-i) for i in range(1, n)]
        heights = [-2*abs(i-h) for i in range(n)]
        assert max(heights)-min(heights) == n-1
        for i in range(1, n-1):
            left, right = gaps[i-1:i+1]
            qlo = F(1+heights[i-1]-heights[i], left)
            qhi = F(heights[i]-heights[i+1]-1, right)
            assert qlo <= qhi
            q = (qlo+qhi)/2
            assert -q*left+heights[i-1]-heights[i] <= -1
            assert q*right+heights[i+1]-heights[i] <= -1
        variation = sum(abs(a-b) for a,b in zip(heights,heights[1:]))
        assert n-2 <= variation <= 2*(max(heights)-min(heights))
    for j in (1, 2):
        for y in (0, 1):
            fail = sum((y if axis == j else guess) != y
                       for axis in (1, 2) for guess in (0, 1))
            assert F(fail, 4) == F(1, 4)
    print("Exact scalar-compensation range optimum, nonuniform gap witness, public-coin error PASS")


def main():
    circ = circle64()
    geometry(circ)
    compensate()
    budgets()
    sharp_range_and_coins()
    print("Phase 2 targeted certificates: ALL PASS")


if __name__ == "__main__":
    main()
