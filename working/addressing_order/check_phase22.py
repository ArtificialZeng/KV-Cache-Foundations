"""Phase 22 certificates: exact rational/integer rounding, allocation, finite bounds.

Author: Zijian Zeng
Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
ORCID: 0000-0002-6038-5155
Email: ShawnZengAI@outlook.com
"""
from fractions import Fraction as Q
from itertools import product, permutations
from collections import Counter, defaultdict
from math import factorial, prod, lcm, comb


def rnd(x, tie="even"):
    x = Q(x)
    n = x.numerator // x.denominator
    r = x - n
    if r < Q(1, 2):
        return n
    if r > Q(1, 2):
        return n + 1
    if tie == "up":
        return n + 1
    if tie == "down":
        return n
    if tie == "even":
        return n + (n % 2)
    # Fixed, deliberately irregular midpoint convention.
    return n + (int(abs(n) % 3 == 1))


def rank(matrix, mod=None):
    A = [[Q(x) if mod is None else int(x) % mod for x in row]
         for row in matrix]
    i = 0
    for j in range(len(A[0])):
        pivot = next((r for r in range(i, len(A)) if A[r][j]), None)
        if pivot is None:
            continue
        A[i], A[pivot] = A[pivot], A[i]
        a = A[i][j]
        if mod is None:
            A[i] = [x / a for x in A[i]]
        else:
            A[i] = [x * pow(a, -1, mod) % mod for x in A[i]]
        for r in range(i + 1, len(A)):
            c = A[r][j]
            A[r] = [x - c*y if mod is None else (x-c*y) % mod
                    for x, y in zip(A[r], A[i])]
        i += 1
        if i == len(A):
            break
    return i


def rounding_boundaries():
    for tie in ("up", "down", "even", "irregular"):
        for b in range(-3, 4):
            cut = Q(2*b-1, 2)
            inclusive = rnd(cut, tie) >= b
            for numerator in range(-60, 61):
                x = Q(numerator, 8)
                assert (rnd(x, tie) >= b) == (x > cut or (x == cut and inclusive))
            # A positive changing denominator does not change this identity.
            for Z in (Q(1, 3), Q(7, 5), Q(19)):
                for x in (cut-Q(1, 100), cut, cut+Q(1, 100)):
                    N = Z*x
                    assert (rnd(N/Z, tie) >= b) == (
                        N-Z*cut > 0 or (N-Z*cut == 0 and inclusive))
        # A coordinate cut separates even nonconsecutive attained cells.
        levels = [-17, 0, 8, 100]
        codes = [tuple(rnd(x, tie) > k for k in levels[:-1])
                 for x in levels]
        assert len(set(codes)) == len(levels)


def carry_witnesses():
    # Work in grid units. Physical rational weights: two low-score rows.
    T = 16
    low = Q(1, (T-2)*T**4+2)
    high = T**4*low
    assert 2*low+(T-2)*high == 1
    for z in (-1, 1):
        values = [z, 1] + [0, 1]*((T-2)//2)
        val = low*sum(values[:2])+high*sum(values[2:])
        assert val == Q(1, 2)+z*low
        assert abs(val-Q(1,2)) < Q(1, T**4)
        assert rnd(val) == int(z > 0)
    for tie in ("up", "down", "even", "irregular"):
        for S in (-10**8, -17, -2, -1, 0, 1, 2, 17, 10**8+1):
            for z in (-1, 1):
                assert rnd(S+Q(1,2)+Q(z,T), tie)-rnd(S,tie) == int(z>0)
            assert 2*rnd(Q(S,2)+Q(1,4),tie)-rnd(S,tie) == S%2
            for r in range(1, 8):
                y = Q(S,2**r)-Q(2**r-1,2**(r+1))
                quotient = rnd(y,tie)
                assert quotient == S//2**r
                residue = rnd(S,tie)-2**r*quotient
                assert residue == S%2**r
                assert (residue >= 2**(r-1)) == bool((S >> (r-1)) & 1)
    # All label positions: no label oracle, no target fixed to a position.
    # Toy m=3, use the exact physical uniform mean of grid contributions.
    T = 8
    for target in range(T):
        coeff = [2*(1 << j) if j != target else 1 for j in range(T)]
        for bits in product((0, 1), repeat=T):
            local = [T*c*b for c,b in zip(coeff,bits)]
            x = Q(sum(local),T)
            y = Q(sum(v//2 for v in local)+T//4,T)
            assert y == x/2+Q(1,4)
            assert 2*rnd(y)-rnd(x) == bits[target]
        assert sum(min(Q(1),Q(c,coeff[target])**2)
                   for j,c in enumerate(coeff) if j != target) == T-1
    # Exact bin-resampling parity formula via probability of a nonempty bin.
    n, J = 5, 3
    empirical = Q(0)
    for assignments in product(range(J), repeat=n):
        size = assignments.count(0)
        # Average over old and fresh bits: 1/2 when at least one is resampled.
        flips = 0
        for old, new in product(product((0,1), repeat=size), repeat=2):
            flips += sum(old)%2 != sum(new)%2
        empirical += Q(flips, 4**size*J**n)
    assert empirical == (1-Q(J-1,J)**n)/2
    # Fractional quantization creates AND; even exact integer sum has a carry.
    for x,y in product((0,1),repeat=2):
        assert rnd(Q(3,8)*(x+y)) == x*y
        assert (x+y)//2 == x*y
    print("tie, many-cell, dense parity, target isolation counterexample and radix identities: PASS")


def full_rank_toy():
    # Ideal exact integer kernel from report §1.4, m=2 toy.
    m, T = 2, 4
    W = [[2**(m-(u^t).bit_count()) for t in range(T)] for u in range(T)]
    assert rank(W) == T
    for u in range(T):
        assert sum(W[u]) == 3**m
        assert [t for t in range(T) if W[u][t]%2] == [u^(T-1)]
    # Optimal arbitrary decoder per query and exact word, for two trial maps.
    # n_t(a,b) <= T; not an exhaustive encoder search.
    for name, enc in [
        ("label-times-bit", lambda t,a,b:(a+1)*b),
        ("local-shift-label-times-bit", lambda t,a,b:((a+t)%T+1)*b),
    ]:
        buckets = defaultdict(Counter)
        parity = defaultdict(Counter)
        N = 0
        for pi in permutations(range(T)):
            for bits in product((0,1),repeat=T):
                V = [enc(t,pi[t],bits[t]) for t in range(T)]
                for u in range(T):
                    word = sum(W[u][t]*V[t] for t in range(T))
                    desired = bits[pi.index(u)]
                    buckets[u,word][desired] += 1
                    parity[u,word%2][desired] += 1
                    N += 1
        error = Q(sum(min(c[0],c[1]) for c in buckets.values()),N)
        parity_success = 1-Q(sum(min(c[0],c[1]) for c in parity.values()),N)
        assert error > Q(1,10)
        assert parity_success <= Q(1,2)+Q(1,2*T)
        print(f"full-rank toy {name}: optimal word error {error}; LSB success {parity_success}")
    # Nuisance shift-TV identity for an exact finite grid law.
    for nuisance in ([1,2,4], [2,4,8], [1,1,1], [2,2,2]):
        mu = Counter(sum(a*x for a,x in zip(nuisance,bits))
                     for bits in product((0,1),repeat=len(nuisance)))
        n = 2**len(nuisance)
        for d in (1,2,5):
            support = set(mu)|{v+d for v in mu}
            tv = Q(sum(abs(mu[v]-mu[v-d]) for v in support),2*n)
            bayes_success = Q(sum(max(mu[v],mu[v-d]) for v in support),2*n)
            assert bayes_success == (1+tv)/2
            assert (tv == 1) == set(mu).isdisjoint({v+d for v in mu})


def modular_channels():
    # Exact binary image property with arbitrary decoder:
    # target column in nuisance span iff the feature fibers are identical.
    for cols in product(range(4), repeat=3):
        for i in range(3):
            fibers = [Counter(),Counter()]
            for bits in product((0,1), repeat=3):
                v = 0
                for b,c in zip(bits,cols):
                    if b:
                        v ^= c
                fibers[bits[i]][v] += 1
            nuisance = {0}
            for g,c in enumerate(cols):
                if g != i:
                    nuisance |= {v^c for v in nuisance}
            in_span = cols[i] in nuisance
            assert (fibers[0] == fibers[1]) == in_span
            if not in_span:
                assert set(fibers[0]).isdisjoint(fibers[1])
                assert any(all(((a&c).bit_count()%2)==int(g==i)
                               for g,c in enumerate(cols)) for a in range(4))
    # Distinct, changing odd denominators, exact integral outputs.
    def denominator(bits,h):
        return 1+2*sum(2**(h*b) for b in bits)
    cases=list(product((0,1),repeat=2))
    scale=lcm(*(denominator(bits,h) for bits in cases for h in (1,2)))
    assert scale % 2 == 1
    for bits in cases:
        outputs=[]
        for h in (1,2):
            Z=denominator(bits,h)
            assert Z % 2 == 1
            # One sentinel of zero value; each pair uses a common key and
            # values scale,0. Keys vary with their respective orientation.
            N=scale*sum(2**(h*b) for b in bits)
            y=Q(N,Z)
            assert y.denominator==1
            assert int(y)%2 == N%2 == sum(1-b for b in bits)%2
            outputs.append(Z)
        if any(bits):
            assert outputs[0] != outputs[1]
    # Exact integer image with query-dependent (noninteger) normalization.
    # Two assignments, fixed full two-dimensional real group spaces.
    images=[]
    for swap in (False, True):
        Z=[Q(3,2),Q(5,3)] if swap else [Q(7,3),Q(11,5)]
        cols=[[2,1],[1,2]] if swap else [[1,2],[2,1]]
        u=[[Z[q]*v for q,v in enumerate(col)] for col in cols]
        v=[[u[g][q]/Z[q] for q in range(2)] for g in range(2)]
        Y=[v[0][0]*v[1][1],v[1][0]*v[0][1]]
        assert all(y.denominator==1 for y in Y)
        assert [int(y)%2 for y in Y]==[int(not swap),int(swap)]
        images.append([int(y) for y in Y])
    assert rank(images,2)==rank(images)==2
    # Direct delta residues in arbitrary real linear image: if a square
    # submatrix is identity mod 2, its rational rank must be full.
    A=[[1,8,6],[4,3,2],[10,12,5]]
    assert rank(A,2)==rank(A)==3
    # Fixed one-dimensional spike columns: only one full allocation works.
    for pi in permutations(range(4)):
        columns=[[int(g==q) for q in range(4)] for g in range(4)]
        possible=all(any(all((x*columns[g][q])%2==int(g==pi[q])
                             for g,x in enumerate(bits))
                         for bits in product((0,1),repeat=4))
                     for q in range(4))
        assert possible == (pi==tuple(range(4)))
    # Allocation fiber for two groups, two slots per axis, two axes.
    nslots=[[1,2],[2,1]]
    counts=[]
    for j in range(2):
        a,b=nslots[0][j],nslots[1][j]
        alloc=Counter(tuple(sorted(p[:a])) for p in permutations(range(a+b)))
        assert len(alloc)==factorial(a+b)//(factorial(a)*factorial(b))
        assert len(set(alloc.values()))==1
        counts.append(len(alloc))
    assert prod(counts)==9
    print("binary feature fibers, odd denominator variant, integer tensor residues and label fibers: PASS")



def uniform_packing_and_small_ball():
    # Tiny exact finite-word uniform lookup for all permutations, illustrating
    # why a small-T success with an entire dictionary packed in a word is
    # not a long-context width escape. Use two label axes as well.
    T = 4
    for pi in permutations(range(T)):
        for bits in product((0,1), repeat=T):
            packed = Q(sum(T*(1 << a)*b for a,b in zip(pi,bits)),T)
            assert packed.denominator == 1
            for u in range(T):
                assert (int(packed)>>u)&1 == bits[pi.index(u)]
    # Exact closed-interval pivotal counting; squared form avoids square roots.
    for n in range(1,9):
        assert Q(comb(n,n//2),2**n)**2*n <= 4
    for coeff in [(1,1,1,1,1), (1,2,3,4,5), (4,1,2,8,16),
                  (2,-3,0,1,-4), (1,)*9, (4,)*9]:
        for i,a in enumerate(coeff):
            if not a:
                continue
            others = coeff[:i]+coeff[i+1:]
            energy = sum(min(Q(1), Q(c,a)**2) for c in others)
            for bias in (-3,0,1):
                for inclusive in (False,True):
                    def sign(v): return v>=0 if inclusive else v>0
                    count = sum(sign(bias+sum(c*z for c,z in zip(others,ss))+a)!=
                                sign(bias+sum(c*z for c,z in zip(others,ss))-a)
                                for ss in product((-1,1),repeat=len(others)))
                    assert Q(count,2**len(others))**2*energy <= 16
    print("uniform finite-word packing and discrete closed-interval checks: PASS")


def exact_constants():
    # Covered physical rounding certificate, score perturbation bounds.
    assert 3**22 < 2**35
    assert Q(8,3) < sum(Q(1,factorial(i)) for i in range(5))
    for m in (16,96,512,4096,16384):
        T=1<<m
        assert 4*m>=m+12 and Q(1,T**3)<=Q(1,4096)
        assert m*Q(1,T**4) <= Q(1,2)
        assert 2*m*Q(1,T)<Q(1,2)
        assert 2**32*Q(1,2**(9*m//2))<Q(1,2)
        # Finite-word ranges for many-cell and radix witnesses.
        assert 2*T**3+T < 2**(10*m+31)
        assert 5*T**2 < 2**(10*m+31)
        assert 2*m+1<T
    for m in (4096,16384):
        T=1<<m
        p=10*m+32
        b=1<<((2**24*m**9-1).bit_length())
        assert b<=2**25*m**9 and T%b==0
        assert b.bit_length()-1+2<=m
        assert p<=11*m
        B0=m**2*(5*m**5)*(2*p+b.bit_length()-1+2)
        assert B0<=115*m**8 and b>=2**16*B0
        assert Q(2*B0,b)<Q(1,10000)  # ln2<1; disagreement > .99
        F=8*m**7
        R=8*b*F
        q0=8*b*F*(F-1)+1
        nmin=Q(T,8*b*q0)
        h=8*m**7*(5*m**5+1)
        s0=2*R*5*m**5+1
        B=m**30
        L=(32*B)**2
        Dstar=2*m**3*b*L+1
        assert R<=2**31*m**16 and q0<=2**35*m**23
        assert nmin>=Q(T,2**63*m**32)
        assert h<=2**6*m**12 and s0<=2**35*m**21
        assert L<=2**10*m**60 and 1+L<=2**11*m**60
        assert Dstar<=2**37*m**72 and nmin>=32*Dstar
        k=int(nmin//(8*Dstar))
        assert k>=Q(T,2**105*m**104)
        assert nmin/k<=2**41*m**72
        prekey=Q(4*(1+L)*s0*h*8,k)*(4*nmin/k)
        assert prekey<=Q(2**205*m**269,T)
        assert 2**600*m**270*16<T
        if m==16384:
            assert 2**12504*m**270*16<T
        assert Q(270,m)<Q(1,2)
        assert 2*m*p<=24*m**2
        assert 8*(1+2*24)==392
        assert 16*4*24==1536
        assert 8*(1+1536)==12296
        assert Q(99,100)-2*Q(8,5)*Q(1,10)==Q(67,100)
        assert Q(67,100)-Q(1,8)-Q(1,8)-Q(1,4)>Q(1,8)
    for m in (2048,16384):
        T=1<<m
        F=8*m**7
        R=8*F
        q0=8*F*(F-1)+1
        nmin=Q(T,8*q0)
        h=8*m**7*(5*m**5+1)
        s0=2*R*5*m**5+1
        L=(32*40*m**12)**2
        Dstar=2*m**3*L+1
        assert R<=2**6*m**7 and q0<=2**10*m**14
        assert nmin>=Q(T,2**13*m**14)
        assert s0<=2**10*m**12 and h<=2**6*m**12
        assert L<=2**22*m**24 and Dstar<=2**24*m**27
        assert nmin>=32*Dstar
        k=int(nmin//(8*Dstar))
        assert k>=Q(T,2**42*m**41) and nmin/k<=2**28*m**27
        assert Q(4*(1+L)*s0*h*8,k)*(4*nmin/k)<=Q(2**116*m**116,T)
        assert 2**508*m**116*16<T
        if m==16384:
            assert 2**12412*m**116*16<T
    for m in (96,4096,16384):
        T=1<<m
        C=1<<((m**6-1).bit_length())
        page=1<<(m.bit_length()-1)
        assert C<=2*m**6 and C+2*m<=3*m**6
        assert 2*C+2*m<=5*m**6
        assert page+2*m<=3*m
        assert 3*m+m*C+2*page<=3*m**7
        assert 8*(m*(1<<(m//2))+2*page)<T
        assert Q(1,64)+Q(m*(1<<(m//2))+2*page,T)<Q(1,10)
        assert 40*m**12<m**30
    print("exact power bounds, nonvacuity, page/head/prefix and surplus-interface checks: PASS")


if __name__ == "__main__":
    rounding_boundaries()
    carry_witnesses()
    full_rank_toy()
    modular_channels()
    uniform_packing_and_small_ball()
    exact_constants()
    print("Phase 22: PASS (targeted exact certificates; no proof-by-enumeration claim)")
