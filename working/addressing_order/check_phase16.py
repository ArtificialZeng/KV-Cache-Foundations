"""Lean exact certificates for Phase 16 (stdlib only)."""
from fractions import Fraction as F
from itertools import product, combinations
from math import comb


def round_grid(x, step=F(1), ties_up=True):
    x = x / step
    n = x.numerator // x.denominator
    rem = x - n
    return step * (n + int(rem > F(1, 2) or (ties_up and rem == F(1, 2))))


def rank(matrix):
    A = [list(map(F, row)) for row in matrix]
    if not A:
        return 0
    r = 0
    for c in range(len(A[0])):
        i = next((i for i in range(r, len(A)) if A[i][c]), None)
        if i is None:
            continue
        A[r], A[i] = A[i], A[r]
        p = A[r][c]
        A[r] = [x / p for x in A[r]]
        for i in range(r + 1, len(A)):
            p = A[i][c]
            if p:
                A[i] = [x - p * y for x, y in zip(A[i], A[r])]
        r += 1
        if r == len(A):
            break
    return r


def comparison_channel():
    pairs = rank_bits = 0
    for n in (2, 3, 4, 5):
        b = F(2 * n + 1, 2 * n)
        w = [b ** s for s in range(n)]
        Z = sum(w)
        strings = list(product((0, 1), repeat=n))
        codes = {x: sum(a * v for a, v in zip(w, x)) for x in strings}
        ordered = sorted(strings, key=codes.get)
        assert len(set(codes.values())) == 2 ** n

        W = [[a / (Z + sum(w[:t])) for a in w]
             for t in range(1, n + 1)]
        assert rank(W) == 1
        step = F(1, (2 * n) ** 4)
        for x, y in product(strings, repeat=2):
            direct = step * (codes[x] + sum(a * (1 - v) for a, v in zip(w, y))) / (2 * Z)
            assert direct == step / 2 + step * (codes[x] - codes[y]) / (2 * Z)
            for tie in (False, True):
                bit = int(codes[x] > codes[y] or (tie and codes[x] == codes[y]))
                assert round_grid(direct, step, tie) == bit * step
                pairs += 1
        for u in range(2 ** n):
            for j in range(n):
                tail = n - j - 1
                block = (u >> (tail + 1)) << (tail + 1)
                for tie in (False, True):
                    v = block + (1 << tail) - (not tie)
                    a, c = codes[ordered[u]], codes[ordered[v]]
                    pred = int(a > c or (tie and a == c))
                    assert pred == ((u >> tail) & 1)
                    rank_bits += 1
    print(f"Rank-one rounded comparison: {pairs} comparisons, {rank_bits} rank-bit extractions PASS")


def rank_basis_trap():
    # Cross cut rank one, equal cross-weight 1/8. Both latent basis
    # words round to zero but different fixed suffix offsets expose them.
    W = [[F(1, 8)], [F(1, 8)]]
    assert rank(W) == 1
    s = [W[0][0] * v for v in (2, 3)]
    assert [round_grid(v) for v in s] == [0, 0]
    # Causal rows: first suffix value zero, second suffix value one,
    # its fixed weight 3/16 (remaining weight on the zero).
    assert [round_grid(v + F(3, 16)) for v in s] == [0, 1]
    print("Rounded basis is not a rounded cut mark PASS")


def actual_dense():
    cases = 0
    for T in (16, 32):
        N, a = T // 2, T // 4
        for k in (6, 9, 15):
            bases = [1 + F(t, T ** k) for t in range(N + 1, T + 1)]
            W = [[b ** s / sum(b ** i for i in range(1, t + 1))
                  for s in range(1, N + 1)]
                 for t, b in zip(range(N + 1, T + 1), bases)]
            assert rank(W) == N
            b = bases[-1]
            assert b ** T < 2
            w = [b ** s for s in range(1, T + 1)]
            Z = sum(w)
            assert all(F(1, 2*T) < v / Z < F(2, T) for v in w)
            E = sum(w[s+a] - w[s] for s in range(a))
            EU = sum(w[s+1] - w[s] for s in range(N, T, 2))
            assert E >= a*a*(b-1) > 2*a*(b-1) >= abs(EU)
            suffix = [i % 2 for i in range(N)]
            x0 = [1]*a + [0]*a + suffix
            x1 = [0]*a + [1]*a + suffix
            assert sum(x0) == sum(x1) == N
            o0 = sum(v*x for v,x in zip(w,x0))/Z
            o1 = sum(v*x for v,x in zip(w,x1))/Z
            assert o0 < F(1,2) < o1
            assert round_grid(o0) == 0 and round_grid(o1) == 1
            cases += 1
    print(f"Actual positive Vandermonde: {cases} full-rank midpoint witnesses PASS")


def stochastic_relaxation():
    cases = 0
    for n in (4, 6, 8):
        for k in (4, 30, 100):
            delta = F(1, 2**k)
            W = [[((1-delta)/n + delta*(i==s))/2 for s in range(n)]
                 for i in range(n)]
            assert rank(W) == n
            P = [[F(i==s)-F(1,n) for s in range(n)] for i in range(n)]
            assert rank(P) == n-1  # centered log = positive scalar * P
            transcripts = set()
            for ones in combinations(range(n),n//2):
                x = tuple(int(i in ones) for i in range(n))
                O = [sum(2*w*z for w,z in zip(row,x)) for row in W]
                assert O == [F(1,2) + delta*(z-F(1,2)) for z in x]
                bits = tuple(round_grid(o) for o in O)
                assert bits == x
                transcripts.add(bits)
                cases += 1
            assert len(transcripts) == comb(n,n//2)
            assert comb(n,n//2)*(n+1) >= 2**n
    print(f"Abstract near-uniform diagonal: {cases} balanced transcript certificates PASS")


def dense_rounded_copy():
    # Exact rational softmax after subtracting the target score:
    # binary positional keys, integer-valued score differences in log(2).
    # Every visible weight is strictly positive; the rounded word is exact.
    keys = list(product((-1, 1), repeat=3))
    delta = F(1, 16)
    bound = 63*delta
    cases = 0
    for t in range(1,len(keys)+1):
        for i in range(t):
            raw = [F(1, 2**(32*sum(a != b for a,b in zip(keys[i], k))))
                   for k in keys[:t]]
            Z = sum(raw)
            w = [v/Z for v in raw]
            assert all(v > 0 for v in w)
            assert 2*bound*(1-w[i]) < delta/2
            for xi in (-bound, 0, bound):
                for other in (-bound, bound):
                    vals = [other]*t
                    vals[i] = xi
                    o = sum(v*x for v,x in zip(w, vals))
                    assert round_grid(o, delta) == xi
                    cases += 1
    print(f"Dense causal position-copy rounding: {cases} extremal word certificates PASS")


def constants():
    assert 3**22 < 2**35
    assert 10**10 < 32*9**9  # h_2(1/10) < 1/2
    for m in (16, 32, 96, 512, 8192, 16384):
        T, p = 2**m, 10*m+32
        # 2^p * T * (3/8)^(11m) < 1/2, no transcendental arithmetic
        assert 2**(p+1+m)*3**(11*m) < 2**(33*m)
        C = 1 << ((m**6-1).bit_length())
        hp, hd = C+2*m, 2*C+2*m
        assert hp <= 3*m**6 and hd <= 5*m**6
        b, r = hp+1, 2*(hp+1)
        assert b <= 4*m**6 and r <= 8*m**6
        assert 4*(2*b*(b-1)+1) <= 2**8*m**12
        M,k,l = m**3, m**30, 4
        h = hd*k+1
        P = (100*l*k)**(2*l)
        D = 8*(M+1)*(h*(M+5)*m+64)
        L = 2*(100*(l*k+1))**2+2
        Q = h**3*P*(D+L)+h
        assert h <= 6*m**36 and P <= 2**72*m**240
        assert D <= 2**10*m**43 and L <= 2**20*m**60
        assert Q <= 2**120*m**410
        assert 3*(2*m)*p <= 72*m**2
        # exact powers rather than approximate log calculations
        n = T//2
        Nq = M*n
        assert 1+2*n*hp*(2**p-1) <= 2**(40*m)
        assert 1+2*Nq*hd*(2**p-1) <= 2**(40*m)
        assert 1+2*Nq*k <= 2**(40*m)
        if m >= 96:
            assert T > 25*m**12
            assert 5*hd*(hp+1) < 4*T
        if m >= 512:
            assert 2**(m//2) > 2**14*m**6
        if m >= 8192:
            assert T > 2**178*m**433
            assert T >= 2**24*m**12
    # ratio monotonicity for both explicit thresholds
    assert 97**12 < 2*96**12
    assert (8193)**433 < 2*8192**433
    assert 513**12 < 2*512**12  # square of sqrt2 ratio
    print("Exact rounding-cell, head/width, entropy and nonvacuity constants PASS")


if __name__ == "__main__":
    comparison_channel()
    rank_basis_trap()
    actual_dense()
    stochastic_relaxation()
    dense_rounded_copy()
    constants()
    print("Phase 16: all targeted exact certificates PASS")
