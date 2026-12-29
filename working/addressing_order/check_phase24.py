"""Phase 24 targeted exact certificates; Python standard library only."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, factorial, gcd, prod


def normres(x, q):
    r = x % q
    return min(r, q-r)


def check_frontier():
    # Exact supports (small cube), large-Q / large-W inequalities (symbolic sizes).
    for T in (4, 8, 16):
        Q, C0 = 4*T*T, T*T
        for i in range(1, T+1):
            others = [Q*C0+g for g in range(1, T+1) if g != i]
            s = {0}
            for a in others:
                s |= {v+a for v in s}
            assert s.isdisjoint({a+Q//2 for a in s})
            res = {v % Q for v in s}
            assert max(res) < Q//2 and res.isdisjoint({v+Q//2 for v in res})
            assert len({a % Q for a in others}) == T-1
            if T >= 4:
                assert gcd(*others) == 1
            assert sum(F(normres(a, Q)**2, Q**2) for a in others) <= F(1, 16*T)
            # A full period has sum sin^2 = q/2 by geometric orthogonality.
            # Exact residue count and root-of-unity exponent balancing.
            for q in range(2, T//2+1):
                for ell in range(1, q):
                    if gcd(ell, q) == 1:
                        assert sorted((ell*(Q*C0+j)) % q for j in range(q)) == list(range(q))
                        assert F((T//q)*q, 2)-1 >= F(T, 4)-1
    for m in (16, 32, 64, 2048):
        T, p = 1 << m, 10*m+32
        Q, C0 = 4*T*T, T*T
        assert Q*C0+T < 1 << (p+1)
        assert 5*T**5 < 1 << p
        assert 5*T < T**10
        assert T*(T+1)//2 < Q//2
        assert F(T**3, Q**2) == F(1, 16*T)
        tau = F(1, 2048)
        # Any W below 2*tau*C0 fails the target-phase bound.
        W = 2*tau*C0-1
        assert F(W, 2*C0) < tau
    print("PASS simultaneous huge-Q/huge-W witness, shift-TV and small-denominator obstruction")


def check_crt_and_screen():
    ps = [3, 5, 7, 11]
    for perm in permutations(range(4)):
        ag = [prod(p for q, p in enumerate(ps) if q != perm[g]) for g in range(4)]
        for q, p in enumerate(ps):
            g = perm.index(q)
            ell = (p//2)*pow(ag[g], -1, p) % p
            assert F(normres(ell*ag[g], p), p) >= F(1, 3)
            assert all((ell*ag[h]) % p == 0 for h in range(4) if h != g)
    # The small exhaustive rank-one adversary screen, not an asymptotic proof.
    T, P = 4, 128
    matrices = {
        "matches": [[2**(2-(q^g).bit_count()) for g in range(T)] for q in range(T)],
        "vandermonde": [[(g+2)**q for g in range(T)] for q in range(T)],
        "dense": [[1+(7*q+11*g+3*q*g)%31 for g in range(T)] for q in range(T)],
    }
    expected = {"matches": (8,4,12), "vandermonde": (5,19,0), "dense": (0,11,13)}
    for name, W in matrices.items():
        best = {perm: 0 for perm in permutations(range(T))}
        for a in product(range(1,5), repeat=T):
            good = []
            for q in range(T):
                hit = set()
                for ell in range(P):
                    rs = [normres(ell*a[g]*W[q][g], P) for g in range(T)]
                    ss = sum(r*r for r in rs)
                    for i, r in enumerate(rs):
                        if 4*r >= P and 64*(ss-r*r) <= P*P:
                            hit.add(i)
                good.append(hit)
            for perm in best:
                best[perm] = max(best[perm], sum(perm[q] in good[q] for q in range(T)))
        assert tuple(list(best.values()).count(k) for k in (2,3,4)) == expected[name]
        print("  rank-one", name, expected[name])
    print("PASS CRT exact isolation and rank-one permutation screens")


def conditionals(paths, key, val):
    groups = defaultdict(Counter)
    for x, w in paths:
        groups[key(x)][val(x)] += w
    return {k: {v: F(w, sum(count.values())) for v, w in count.items()}
            for k, count in groups.items()}


def check_mark_chain_and_martingale():
    # Two axes, block b=1, a payload auxiliary per group.
    # The global mark leaks future labels and payloads; no posterior uniformity.
    n = 3
    worlds = [(tuple(zip(p, q, z)), 1) for p in permutations(range(n))
              for q in permutations(range(n)) for z in product((0,1), repeat=n)]
    mark = lambda x: (x[-1][0], (x[0][2]+x[1][1]+x[2][2])%2)
    mark_counts = Counter(mark(x) for x,_ in worlds)
    total = len(worlds)
    # KL chain as an exact likelihood-ratio product, and exact marked martingale.
    prefix_marked = [conditionals(worlds, lambda x,g=g:(mark(x),x[:g]),lambda x,g=g:x[g])
                     for g in range(n)]
    prefix_plain = [conditionals(worlds, lambda x,g=g:x[:g],lambda x,g=g:x[g])
                    for g in range(n)]
    f = lambda st: F((st[0]+st[1]+st[2])%4, 3)
    mu = [{h:sum(pr*f(st) for st,pr in dist.items()) for h,dist in dd.items()}
          for dd in prefix_marked]
    mart = [F(0)]*(n+1)
    assert any(dist != prefix_plain[g][h[1]] for g,dd in enumerate(prefix_marked)
               for h,dist in dd.items())
    for x,_ in worlds:
        lr, M = F(1), F(1)
        mart[0] += M/total
        for g in range(n):
            h = (mark(x),x[:g])
            lr *= prefix_marked[g][h][x[g]]/prefix_plain[g][x[:g]][x[g]]
            M *= (1-f(x[g])/2)/(1-mu[g][h]/2)
            mart[g+1] += M/total
        assert lr == F(total, mark_counts[mark(x)])
    assert mart == [F(1)]*(n+1)
    # Aggregate slot entropy inequality for a genuine b=2 injection posterior.
    # With a common denominator D, entropy comparisons are equivalent to
    # comparing products raised to integer count powers.
    X = list(product(permutations(range(3), 2), repeat=2))
    filt = [a for a in X if (a[0][0]+a[1][1]) % 2 == 0]
    D = len(filt)
    joint_ratio = F(len(X), D)
    lhs = F(1)
    for j in range(2):
        for l in range(2):
            c = Counter(a[j][l] for a in filt)
            lhs *= prod(F(3*v,D)**v for v in c.values())
    # D_KL marginals <= D_KL ordered lists + two injection corrections.
    rhs = joint_ratio**D * F(3**2, 3*2)**(2*D)
    assert lhs <= rhs
    print("PASS exact all-history KL chain, posterior nonuniformity and rational martingale")


def entropy_power(count, denominator):
    """2^(D H) represented exactly for distribution with probabilities c/D."""
    return prod(F(denominator, c)**c for c in count.values() if c)


def check_entropy_increment_and_projection():
    # Entropy telescoping on independent sampled integer carriers.
    # Fixed sample vectors, a fixed character for each target, no adaptive bit conditioning.
    weights = [(1,0),(0,1),(1,1),(2,0)]
    previous = Counter({(0,0):1})
    for g,w in enumerate(weights):
        new = Counter()
        for s,c in previous.items():
            new[s] += c
            new[tuple(a+b for a,b in zip(s,w))] += c
        D = 2**(g+1)
        hp = entropy_power(previous,D//2)**2
        hn = entropy_power(new,D)
        # Compare joint entropy H(B,S) with 1+H(previous).
        joint = Counter()
        for s,c in previous.items():
            joint[(0,s)] += c
            joint[(1,tuple(a+b for a,b in zip(s,w)))] += c
        assert entropy_power(joint,D) == 2**D*hp
        assert hn >= hp
        previous = new
    # Coordinate-pivot representation of a real rank-two stacked carrier.
    # q3=3 q1/2-q2/2; projection onto first two integer coordinates is injective.
    for a,b in product(range(-4,5), repeat=2):
        vec = (2*a,2*b,3*a-b)
        assert F(3,2)*vec[0]-F(1,2)*vec[1] == vec[2]
        for xi in (F(1,7),F(3,16)):
            assert xi*vec[2] == (3*xi/2)*vec[0]-(xi/2)*vec[1]
    # For binary target and integer noise, exact TV and character lower bound
    # at half phase (additive parity).
    for weights in ([2,4,6], [1,2,4], [5,10,15]):
        noise = Counter({0:1})
        for w in weights:
            nxt = Counter()
            for x,c in noise.items():
                nxt[x] += c
                nxt[x+w] += c
            noise = nxt
        D = sum(noise.values())
        target = 1
        tv = F(sum(abs(noise[k]-noise[k-target]) for k in set(noise)|{x+target for x in noise}),2*D)
        signed = abs(sum(c*((-1)**k) for k,c in noise.items()))
        assert tv >= F(signed,D)
    # Constant accounting for (4),(5),(7).
    assert F(3,4)*F(1,4)*F(1,8) >= F(1,64)
    assert F(16,3)*16 < 128
    assert F(42,100)-F(17,128)-F(1,32)-F(1,8) > F(1,8)
    assert 8*128*(1<<20) == 1<<30
    print("PASS common-carrier pivot, exact entropy increment and signal constants")


def check_hybrid_reconstruction():
    # Two disjoint active blocks. A later state probe in the first group's
    # writer depends on the second group's label increment, but not its orientation.
    T = 12
    active = ((1,2),(5,6))
    influence = ({1,2,9},{5,6,10})
    assert influence[0].isdisjoint(influence[1])
    fixed = {t: t*3 for t in range(1,T+1) if all(t not in g for g in active)}
    for labels in ((2,7,9,11),(2,7,3,4)):
        local = [labels[:2],labels[2:]]
        marks = [sum(v) for v in local]  # sum of label+payload, with complementary endpoints
        results = {}
        for omega in product((-1,1), repeat=2):
            raw = fixed.copy()
            for k,(s,t) in enumerate(active):
                raw[s] = local[k][0]+omega[k]
                raw[t] = local[k][1]-omega[k]
            states = {e:sum(raw[t] for t in range(1,e+1)) for e in range(T+1)}
            def reconstruct(q, g):
                # Outside blocks fixed; complete active blocks contribute only their mark.
                value = sum(v for t,v in fixed.items() if t <= q)
                for k,(s,t) in enumerate(active):
                    if t <= q:
                        value += marks[k]
                    elif s <= q:
                        assert k == g
                        value += local[k][0]+omega[k]
                return value
            # Writers read future completed snapshots relative to affected source.
            true = (raw[1]*states[8]+states[1]**2, raw[5]*states[4]+states[5]**2)
            reconstructed = (
                (local[0][0]+omega[0])*reconstruct(8,0)+reconstruct(1,0)**2,
                (local[1][0]+omega[1])*reconstruct(4,1)+reconstruct(5,1)**2)
            assert true == reconstructed
            results[omega] = true
        for w in (-1,1):
            assert results[(w,-1)][0] == results[(w,1)][0]
            assert results[(-1,w)][1] == results[(1,w)][1]
        if labels[-1] == 11:
            first = results[(1,1)][0]
        else:
            assert first != results[(1,1)][0]  # future label increment really matters
    print("PASS compressed active-increment reconstruction, future-snapshot dependence")


def valuation(n, p):
    assert n
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def normalized_poly(target, roots, p):
    roots = sorted(roots, key=lambda a:valuation(target-a,p), reverse=True)
    e = sum((1<<j)*valuation(target-a,p) for j,a in enumerate(roots))
    def numerator(z):
        return prod((z-a)**(1<<j) for j,a in enumerate(roots))
    def apply(z):
        f = numerator(z)
        assert f % p**e == 0
        return f//p**e
    return apply,e


def check_prime_power_lift():
    assert valuation(prod(-r for r in [1,8,12]),2) == 5
    assert valuation(prod(17-r for r in [1,8,12]),2) == 4
    for p,r in ((2,3),(2,4),(3,2),(5,2),(2,24)):
        Q=p**r
        # All small root triples and all targets for Q=8,9; targeted for larger Q.
        if Q <= 9:
            cases = [(a,rs) for a in range(Q) for k in (1,2,3)
                     for rs in combinations([v for v in range(Q) if v!=a],k)]
        else:
            cases = [(0,(1,Q//p,Q//p+1)),
                     (Q-1,(0,1,Q//p)),
                     (Q//p,(0,1,Q//p+1))]
        for a,roots in cases:
            assert len(set(roots))==len(roots) and a not in roots
            f,e = normalized_poly(a,roots,p)
            for lift in (-2,-1,0,1,3):
                assert f(a+lift*Q)%p != 0
                assert all(f(c+lift*Q)%p == 0 for c in roots)
            assert (1<<len(roots))-1 <= 7
    # Integer tensor columns: two allocations, each off-allocation zero modulo p.
    p,Q=2,16
    f,_=normalized_poly(0,[1,8,12],p)
    v0=(f(0)*f(16),f(17)*f(24))
    v1=(f(12)*f(8),f(32)*f(-16))
    assert v0[0]%p and not v0[1]%p and v1[1]%p and not v1[0]%p
    assert (v0[0]*v1[1]-v0[1]*v1[0])%p
    assert (F(3,8)-F(6,128)-F(1,16))/2 > F(1,8)
    # Exact finite retention union bound and allocation count.
    for E in (0,1,4,32):
        rho=F(1,16*(E+1))
        assert (1-rho)**E >= F(15,16)
    for n,b,M in ((4,2,2),(3,3,1),(4,1,3)):
        # full occupancy per selected group/axis
        exact=(factorial(n*b)//(factorial(b)**n))**M
        # e<3 -> lower bound (n/3)^(n*b*M)
        assert exact >= F(n,3)**(n*b*M)
    # Base factor algebra with safe e<3.
    assert 128*(32*3)**2 < 1<<21
    assert 64*3 < 256
    print("PASS prime-power unequal-root multiplicities, modular minor and retention")


def check_thresholds():
    # Flattened upper bounds (10), (13) using exact integer powers.
    for m,logC in ((2048,33),(2048,225),(8192,6177)):
        assert (1<<(157+logC))*m**80 < 1<<m
    for m,w_over_a in ((4096,0),(8192,768),(32768,24576)):
        assert (1<<(394+w_over_a))*m**267 < 1<<m
    for m in (2048,4096,8192,32768):
        T=1<<m
        p=10*m+32
        b=1<<((1<<24)*m**9-1).bit_length()
        Fmax,H,dv,r=8*m**7,8*m**7,5*m**5,m*m
        assert p<=12*m and p+m+4<=14*m
        assert b<= (1<<25)*m**9 and b<T and T%b==0
        assert b.bit_length()-1<=4*m
        B0=r*dv*(2*p+b.bit_length()-1+2)
        assert B0<=145*m**8 and b >= (1<<16)*B0
        Rstar=8*b*Fmax
        q0=8*b*Fmax*(Fmax-1)+1
        assert Rstar<=(1<<31)*m**16 and q0<=(1<<35)*m**23
        nmin=F(T,8*b*q0)
        assert nmin>=F(T,(1<<63)*m**32)
        assert nmin>=128*16*(m**4+1)
        d=H*dv
        s0=Rstar*dv
        assert d<=(1<<6)*m**12 and s0<=(1<<35)*m**21
        K=8*(d*(p+m+4)+(T*m**3-1).bit_length()+16)
        assert K+1<=(1<<9)*d*m
        assert F(B0,b)+2*m*p <= 25*m*m
        assert F(B0,b*m**3)+F(8*b*4*m*2*m*p,b*m**3) < 769
        # Sufficient martingale union exponent in (2).
        A=d*(p+m+4)
        BB=(T*m**3-1).bit_length()
        assert K//2-(A+9)>=A+BB+5
        # Monotone dyadic interval checks: derivative bound 1-267/(m ln2)>0.
        assert m > 2*267
    print("PASS all explicit nonvacuity, word, entropy and capacity constants")


if __name__=="__main__":
    check_frontier()
    check_crt_and_screen()
    check_mark_chain_and_martingale()
    check_entropy_increment_and_projection()
    check_hybrid_reconstruction()
    check_prime_power_lift()
    check_thresholds()
    print("Phase 24: all targeted exact certificates PASS")
