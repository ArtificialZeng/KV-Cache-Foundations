#!/usr/bin/env python3
"""Lean exact certificates for phase3_report.md (stdlib only).

These finite checks illustrate the constructions and algebra. The analytic
proofs establish the uniform bounds; enumeration is not a complexity proof.
"""
from collections import Counter
from fractions import Fraction as F
from functools import total_ordering
from dataclasses import dataclass
from itertools import permutations, product
from math import comb, factorial, isqrt
from random import Random


def pointer(pi, k, u=0):
    for _ in range(k):
        u = pi[u]
    return u


def nearest(x, tie_up):
    lo = x.numerator // x.denominator
    rest = x - lo
    return lo + int(rest > F(1, 2) or (rest == F(1, 2) and tie_up))


def full_read(pi, k, s, tie_up):
    """All recipients receive the actual uniform-softmax rounded scalar.

    Track every token's private raw record and its own pointer/accumulator.
    No query reads a selected address or a raw successor for free.
    """
    n = len(pi)
    width = (n - 1).bit_length()
    u = [0] * (n + 1)
    acc = [0] * (n + 1)
    for _ in range(k):
        for bit in reversed(range(width)):
            # Index n is the public-start query. Its state chooses the cache.
            sel = sorted([u[n]] + [i for i in range(n) if i != u[n]][:s - 1])
            assert len(sel) == s
            # Each selected row independently reconstructs the public baseline.
            vals = []
            for i in sel:
                own_sel = sorted([u[i]] + [j for j in range(n) if j != u[i]][:s - 1])
                assert own_sel == sel
                baseline = int(i in own_sel[:(s - 1) // 2])
                vals.append(baseline + 2 * int(i == u[i]) * ((pi[i] >> bit) & 1))
            if s == n:
                assert sel == list(range(n))  # mandatory full attention
            avg = F(sum(vals), s)  # all q=k=0: exact normalized softmax
            msg = nearest(avg, tie_up)
            assert 0 <= msg <= 15
            for i in range(n + 1):
                acc[i] = 2 * acc[i] + int(msg != 0)
        u, acc = acc, [0] * (n + 1)
        assert len(set(u)) == 1 and 0 <= u[n] < n
    return u[n]


def check_full_cache():
    rng = Random(20261229)
    count = 0
    for n in (16, 17, 32, 49, 64):
        cycle = tuple(list(range(1, n)) + [0])
        shuffled = list(range(n))
        rng.shuffle(shuffled)
        for pi in (tuple(range(n)), cycle, tuple(shuffled)):
            for s in (1, 2, isqrt(n), n):
                for tie in (False, True):
                    assert full_read(pi, n // 4, s, tie) == pointer(pi, n // 4)
                    count += 1
    print(f"Full-cache/mandatory-s uniform-attention serial: {count} cases")


def check_nonrectangle():
    for n in (16, 17, 49, 64):
        for tie in (False, True):
            fiber = {}
            for x, y in product(range(2), repeat=2):
                # Independently swap two disjoint pairs, guaranteeing all four
                # bit assignments are actual permutations. Only rows 0,2 emit.
                pi = list(range(n))
                if x:
                    pi[0], pi[1] = pi[1], pi[0]
                if y:
                    pi[2], pi[3] = pi[3], pi[2]
                assert sorted(pi) == list(range(n))
                vals = [0] * n
                vals[0], vals[2] = int(pi[0] == 1), int(pi[2] == 3)
                other = [i for i in range(n) if i not in (0, 2)]
                for i in other[:(n - 1) // 2]:
                    vals[i] = 1
                out = nearest(F(sum(vals), n), tie)
                fiber.setdefault(out, set()).add((x, y))
            assert any(len(support) == 3 for support in fiber.values())
    assert nearest(F(0 + 2, 2), False) == 1
    print("Nonrectangular complete response fibers: odd/even and both tie rules")


# 0-based labels; the start and two possible outputs are 0,2 instead of 1,3.
A = (1, 0, 3, 2)
B = (2, 1, 0, 3)
I = tuple(range(4))


def ip_perm(x, y, k, n):
    assert len(x) == len(y) == k // 4 and n >= 4 * k
    steps = []
    for u, v in zip(x, y):
        steps.extend([A if u else I, B if v else I, A if u else I, B if v else I])
    steps += [I] * (k - len(steps))
    pi = list(range(n))
    for t, g in enumerate(steps):
        for j in range(4):
            pi[4 * t + j] = 4 * ((t + 1) % k) + g[j]
    assert sorted(pi) == list(range(n))
    return pi


def ip_sign(x, y):
    return (-1) ** (sum(a * b for a, b in zip(x, y)) % 2)


def check_gadget():
    cases = 0
    for q in (1, 2, 3):
        words = list(product(range(2), repeat=q))
        for k in range(4 * q, 4 * q + 4):
            n = 4 * k + 1
            for x in words:
                for y in words:
                    pi = ip_perm(x, y, k, n)
                    assert pointer(pi, k) == 1 - ip_sign(x, y)
                    # No row straddles the private-input partition.
                    flipx = ip_perm(tuple(1 - v for v in x), y, k, n)
                    flipy = ip_perm(x, tuple(1 - v for v in y), k, n)
                    for i in range(4 * k):
                        assert pi[i] == (flipx if (i // 4) % 2 else flipy)[i]
                    cases += 1
        for x in words:
            for xp in words:
                assert sum(ip_sign(x, y) * ip_sign(xp, y) for y in words) == (2**q if x == xp else 0)
    # Exact explicit q,n thresholds and prefactor (no floating logs).
    for n in (256, 257, 271, 4096, 65536):
        q = n // 16
        assert q >= 16 and q >= F(n, 32) and q - 7 >= F(q, 2)
        assert F(13 * (q - 7), 48 * 8 * 64) >= F(13 * n, 1572864)
    print(f"Independent-input four-lane endpoint: {cases} cases; Walsh orthogonality and constants exact")


def weighted_median(values):
    """Finite probability map; return a support median exactly."""
    cum = F(0)
    for v in sorted(values):
        cum += values[v]
        if cum >= F(1, 2):
            return v
    raise AssertionError("non-probability distribution")


def compare_partition(xs, ys, wx, wy, u, v, depth=0):
    """Return exact rectangular leaves of the adaptive median protocol.

    xs,ys are the remaining private inputs, wx,wy their ORIGINAL probabilities.
    u,v are exact scalar functions. Conditional laws are obtained by restricting
    the two marginals separately. The leaf cost is 4 bits per comparison stage.
    """
    mx, my = sum(wx[x] for x in xs), sum(wy[y] for y in ys)
    mix = Counter()
    for x in xs:
        mix[u(x)] += wx[x] / (2 * mx)
    for y in ys:
        mix[v(y)] += wy[y] / (2 * my)
    assert sum(mix.values()) == 1
    med = weighted_median(mix)
    trit = lambda a: (a > med) - (a < med)
    ax = {r: [x for x in xs if trit(u(x)) == r] for r in (-1, 0, 1)}
    by = {r: [y for y in ys if trit(v(y)) == r] for r in (-1, 0, 1)}
    cont = sum(sum(wx[x] for x in ax[r]) * sum(wy[y] for y in by[r]) for r in (-1, 1)) / (mx * my)
    assert cont <= F(1, 2)
    leaves = []
    for ra, rb in product((-1, 0, 1), repeat=2):
        X, Y = ax[ra], by[rb]
        if not X or not Y:
            continue
        if ra == rb and ra != 0:
            leaves += compare_partition(X, Y, wx, wy, u, v, depth + 1)
        else:
            sign = (ra > rb) - (ra < rb)
            assert all(sign == ((u(x) > v(y)) - (u(x) < v(y))) for x in X for y in Y)
            leaves.append((X, Y, sign, 4 * (depth + 1)))
    return leaves


def check_medians():
    # Overlapping supports, atoms/equality, a deterministic side and skew laws.
    cases = [([0, 1, 2, 3], [0, 1, 5], [1, 1, 1, 9], [9, 1, 2]),
             ([F(-1, 3), F(2, 7), 4], [F(-1, 3), F(2, 7), 4], [1, 1, 1], [1, 1, 1]),
             ([7], [6, 7, 8, 11], [1], [1, 100, 1, 2]),
             (list(range(12)), list(range(12)), [1]*12, [1]*12)]
    for us, vs, aa, bb in cases:
        wx = [F(a, sum(aa)) for a in aa]
        wy = [F(b, sum(bb)) for b in bb]
        xs, ys = list(range(len(us))), list(range(len(vs)))
        leaves = compare_partition(xs, ys, wx, wy, us.__getitem__, vs.__getitem__)
        assert Counter((x, y) for X, Y, _, _ in leaves for x in X for y in Y) == Counter(product(xs, ys))
        expected = sum(sum(wx[x] for x in X) * sum(wy[y] for y in Y) * c for X, Y, _, c in leaves)
        assert expected <= 8
        # A second adaptive comparison whose private functions depend on the
        # *first comparison result*. Refine actual communication rectangles.
        expected2 = F(0)
        for X, Y, sign, _ in leaves:
            u = lambda x: us[x] * (sign + 2) + x
            v = lambda y: vs[y] - sign * y
            nxt = compare_partition(X, Y, wx, wy, u, v)
            assert Counter((x, y) for XX, YY, _, _ in nxt for x in XX for y in YY) == Counter(product(X, Y))
            expected2 += sum(sum(wx[x] for x in XX) * sum(wy[y] for y in YY) * c for XX, YY, _, c in nxt)
        assert expected2 <= 8 and expected + expected2 <= 16
    print("Median comparison: 4 exact weighted cases, adaptive second comparison and rectangle refinement")


def check_softmax_comparison():
    # Exactly positive rational weights model the cleared-denominator identity.
    # Actual q=k=0 softmax (all weights 1) is included in check_full_cache.
    # This identity holds for real exponentials too; no approximation of them.
    wa, wb = [F(1, 3), F(7, 2)], [F(2, 5), F(9, 4)]
    va, vb = [1, 3], [0, 4]
    z = (sum(w * v for w, v in zip(wa, va)) + sum(w * v for w, v in zip(wb, vb))) / (sum(wa) + sum(wb))
    for t in (F(1, 2), F(3, 2), F(5, 2), z, F(7, 2)):
        left = sum(w * (v-t) for w, v in zip(wa, va))
        right = -sum(w * (v-t) for w, v in zip(wb, vb))
        assert ((left > right) - (left < right)) == ((z > t) - (z < t))
    print("Cleared-denominator comparison: exact strict/equal boundaries")



# Certify nonzero-logit attention without floating-point exponentials. With
# keys 0/1 and integer query q, every cleared sum is a+b*exp(q).
_e_lo = sum(F(1, factorial(j)) for j in range(41))
_e_hi = _e_lo + F(2, factorial(41))  # geometric bound on the positive tail


@total_ordering
@dataclass(frozen=True)
class ExpPair:
    q: int
    a: F
    b: F

    def __lt__(self, other):
        assert self.q == other.q
        a, b = self.a - other.a, self.b - other.b
        if b == 0:
            return a < 0
        l, h = sorted((a + b * _e_lo**self.q, a + b * _e_hi**self.q))
        assert h < 0 or l > 0, "precision certificate inconclusive"
        return h < 0


def exp_pair(q, a, b):
    return ExpPair(q, a+b, F(0)) if q == 0 else ExpPair(q, a, b)


def check_actual_table():
    """Two actual adaptive layers: reconstruct all states from the refined
    transcript, then independently compare with direct softmax evaluation.
    Score q*k, k in {0,1}, q in {0,...,15}; no numerical fudge.
    """
    n = 16
    wx = wy = [F(1, 2)] * 2

    def row(i, x, y, hist):
        raw = i ^ int(x) if i < 2 else i ^ int(y) if i < 4 else i
        z = raw % 2
        for table in hist:
            z = (z + table[(i + z) % 16]) % 16
        return z % 2, (i + raw + z) % 4

    def sel(s, hist):
        z = 0
        for table in hist:
            z = (z + table[z]) % 16
        return [(z+i) % n for i in range(s)]

    def part(q, t, indices, x, y, hist, negate=False):
        coeff = [F(0), F(0)]
        for i in indices:
            k, val = row(i, x, y, hist)
            coeff[k] += (-1 if negate else 1) * (val-t)
        return exp_pair(q, *coeff)

    ts = (F(1, 2), F(3, 2), F(5, 2))
    distinct_table = False
    moved_cache = False
    for s in (4, n):
        leaves = [([0, 1], [0, 1], (), 0)]
        for layer in range(2):
            work = [(X, Y, hist, [0]*16, cost) for X, Y, hist, cost in leaves]
            for q in range(16):
                for t in ts:
                    nxt = []
                    for X, Y, hist, table, cost in work:
                        inds = sel(s, hist)
                        sa, sb = [i for i in inds if i < 2 or i >= 4], [i for i in inds if 2 <= i < 4]
                        u = lambda x: part(q, t, sa, x, 0, hist)
                        v = lambda y: part(q, t, sb, 0, y, hist, True)
                        for XX, YY, sign, c in compare_partition(X, Y, wx, wy, u, v):
                            updated = table.copy()
                            updated[q] += int(sign >= 0)  # nearest tie-up
                            nxt.append((XX, YY, hist, updated, cost+c))
                    work = nxt
            leaves = [(X, Y, hist+(tuple(table),), cost) for X, Y, hist, table, cost in work]
            assert Counter((x,y) for X,Y,_,_ in leaves for x in X for y in Y) == Counter(product(range(2),repeat=2))
            ec = sum(F(len(X)*len(Y),4)*cost for X,Y,_,cost in leaves)
            assert ec <= 8*64*(layer+1)
            for X,Y,hist,_ in leaves:
                distinct_table |= len(set(hist[-1])) > 1
                if layer == 1 and s == 4:
                    moved_cache |= sel(s, hist[:-1]) != sel(s, ())
                for x,y in product(X,Y):
                    direct = tuple(sum(part(q,t,sel(s,hist[:-1]),x,y,hist[:-1]) >= exp_pair(q,F(0),F(0)) for t in ts) for q in range(16))
                    assert direct == hist[-1]
    assert distinct_table and moved_cache
    print("Nonuniform real softmax: two adaptive layers, full response tables, exact exponential enclosures")

def check_double_count():
    M = 5
    sigmas = list(permutations(range(M)))
    for sigma in sigmas:
        pi = tuple(range(M, 2 * M)) + sigma
        assert tuple(pointer(pi, 2, i) for i in range(M)) == sigma
    # Include noninjective prediction vectors: correct positions count only.
    for pred in ((0, 1, 2, 3, 4), (0, 0, 0, 0, 0), (0, 1, 0, 2, 2)):
        for r in range(1, M + 1):
            matches = sum(sum(a == b for a, b in zip(pred, sigma)) >= r for sigma in sigmas)
            assert matches <= comb(M, r) * factorial(M - r) == factorial(M) // factorial(r)
    print("Squared-array recovery: exact permutation volume and noninjective predictions")


if __name__ == "__main__":
    check_full_cache()
    check_nonrectangle()
    check_gadget()
    check_medians()
    check_softmax_comparison()
    check_actual_table()
    check_double_count()
    print("PASS: all seven targeted Phase 3 certificate groups")
