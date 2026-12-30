#!/usr/bin/env python3
"""Exact finite screens/checks for Phase 36; standard library only.
All simulations are finite functional copies; analytical bounds are in the report.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial, isqrt
from random import Random

checks = 0


def ok(x):
    global checks
    assert x
    checks += 1


def ceil_log(x):
    assert x >= 1
    return (x - 1).bit_length()


# 1. Three label-swap and replay obstructions.
A = (0, 1, 2, 3)
B = (0, 1, 3, 2)
ok(A[3] % 2 == 1 and B[3] % 2 == 0)
B = (1, 0, 2, 3)
ok(A.index(0) == 0 and B.index(0) == 1)


def state_query_example(open_set):
    # Round 1 prefers row 1, row 2, row 0.
    cand = set(open_set) | {2}
    first = next(t for t in (1, 2, 0) if t in cand)
    pred = int(first == 2)
    second = 2 if pred == 0 else next(t for t in (0, 1, 2) if t in cand)
    value = pred if second == 2 else 0
    return value, ({first} | {second}) & {0, 1}


p = {S: state_query_example(S) for S in ((), (0,), (1,), (0, 1))}
ok(p[(0, 1)] == (0, {1}))
ok(p[()][0] == 1 and p[(0,)][0] == p[(1,)][0] == 0)
ok(p[()][0] + sum(p[(i,)][0] - p[()][0] for i in (0, 1)) == -1)


def nonlocal_example(open_set):
    cand = set(open_set) | {2, 3}
    parent2 = 0 if 0 in cand else 2
    pred = int(parent2 != 0)
    keys = {0: 0, 1: 2, 2: 4 * pred, 3: 0}
    parent3 = min(cand, key=lambda t: (-keys[t], t))
    return parent2, parent3, int(parent3 == 1)


p = {S: nonlocal_example(S) for S in ((), (0,), (1,), (0, 1))}
ok(p[(0, 1)] == (0, 1, 1))
ok(p[()] == (2, 2, 0) and p[(1,)] == (2, 2, 0))
ok(p[(0,)] == (0, 0, 0))
ok(p[()][2] + sum(p[(i,)][2] - p[()][2] for i in (0, 1)) == 0)
# Finite scalar score certificate on the non-tied cases.
for m in (16, 96, 2048):
    q = isqrt((16*m)**2 * 2*m)
    ok(q*q > (15*m)**2 * 2*m)
    ok((4*q)**2 <= (100*m)**2 * 2*m)
    # T exp(-15m) < Delta/2 follows e>8/3 and integer inequality.
    ok(2**(5*m+1) * 3**(15*m) < 8**(15*m))

# Exact cycle screen: four ideal forward hops (including initial candidate).
for n in (4, 5, 6, 7, 8):
    hist = Counter()
    for perm in permutations(range(n)):
        at, steps = 0, 1
        while perm[at] != 0:
            at = perm[at]
            steps += 1
        hist[steps] += 1
    ok(len(hist) == n and set(hist.values()) == {factorial(n-1)})
    ok(Q(sum(hist[j] for j in range(1, min(n, 4)+1)), factorial(n))
       == Q(min(n, 4), n))
# One-helper-per-pair screen and oracle capacity inequalities.
for m in (16, 32, 96, 2048):
    T = 2**m
    for M in (m*m, m**3):
        ok(T//(M+1) < T//2)
        K = 2*M+1+isqrt(128*M-1)+1
        ok(K <= 3*M and (K-2*M-1)**2 >= 128*M)
        ok(Q(2*M, (K-2*M-1)**2) <= Q(1, 64))
        ok(m+ceil_log(M)+2 <= 2*m)
    ok(2**(5*m+1) * 3**(11*m) < 8**(11*m))

# 2. Generic finite functional copy simulator with two separate state fields:
# a label-only field (routing), and a payload-dependent field (arbitrary writes).
def rounds(n, C, lam):
    for k in range(n//C):
        for r in range(1, lam+1):
            for t in range(k*C, (k+1)*C):
                yield t, r


def candidates(t, r, C, lam, removed):
    return [(s, lam if s//C < t//C else r-1)
            for s in range(t+1) if s not in removed]


def own(pos):
    t, r = pos
    return t, r-1


def ranking(pos, avail, A, old, mode):
    t, r = pos
    if mode == 'P':
        target = (old[0] + 3*r + t) % len(A)
        key = lambda v: v[0]
    else:
        # genuinely own-record queries and keys; score = negative square gap
        target = (A[t] + 2*r+t) % len(A)
        key = lambda v: (A[v[0]]+v[1]) % len(A)
    return sorted(avail, key=lambda v: ((key(v)-target)**2, v))


def update(prev, par, t, r, n):
    a, b = prev
    u, v = par
    return (a+2*u+r+t) % n, (b*b+v+3*b*v+t+r) % 257


def raw(A, z, t):
    return A[t], z[t]


def simulate(A, z, C, lam, removed=(), mode='OQ', L=3):
    n = len(A)
    states = {(t, 0): raw(A, z, t) for t in range(n) if t not in removed}
    anc = {v: {v[0]} for v in states}
    expanded = {v: set(a) for v, a in anc.items()}
    lists = {}
    for v in rounds(n, C, lam):
        t, r = v
        if t in removed:
            continue
        prev = own(v)
        l = ranking(v, candidates(t, r, C, lam, removed), A, states[prev], mode)
        lists[v] = l
        par = l[0]  # includes own position, so nonempty
        states[v] = update(states[prev], states[par], t, r, n)
        anc[v] = anc[prev] | anc[par]
        expanded[v] = expanded[prev].union(*(expanded[p] for p in l[:L]))
    return states, anc, expanded, lists


def envelope(A, C, lam, S, g):
    n = len(A)
    reach = {(t, 0): (t == g) for t in range(n)}
    for v in rounds(n, C, lam):
        t, r = v
        if t in S:
            reach[v] = reach[own(v)]
            continue
        l0 = ranking(v, candidates(t, r, C, lam, S), A, (0, 0), 'OQ')
        l1 = ranking(v, candidates(t, r, C, lam, S-{g}), A, (0, 0), 'OQ')
        refs = l0[:1] + l1[:1]  # outside winner and possible insertion
        reach[v] = reach[own(v)] or any(reach[w] for w in refs)
    return {t for t in range(n) if reach[t, lam]}


def signed_bank(A, z, C, lam, S, L):
    n = len(A)
    full, anc, exp, lists = simulate(A,z,C,lam,L=L)
    base, *_ = simulate(A,z,C,lam,removed=S,L=L)
    prefix = all(len(l)<=L or any(v[0] not in S for v in l[:L])
                 for l in lists.values())
    # Actual expanded collision criterion, NOT conditioned on in main theorem.
    isolated = all(len(exp[t, lam] & S) <= 1 for t in range(n))
    bank = Counter((t, base[t,lam]) for t in range(n) if t not in S)
    E = {}
    for g in S:
        E[g] = envelope(A,C,lam,S,g)
        one, *_ = simulate(A,z,C,lam,removed=S-{g},L=L)
        for t in range(n):
            if t not in E[g] and t not in S:
                ok(one[t,lam] == base[t,lam])
        for t in E[g]:
            bank[(t,one[t,lam])] += 1
            if t != g:
                bank[(t,base[t,lam])] -= 1
        if prefix:
            ok(all(g in exp[t,lam] for t in E[g]))
    if prefix and isolated:
        ok(sum(map(len,E.values())) == len(set().union(*E.values())))
        ok({k:v for k,v in bank.items() if v} ==
           {(t,full[t,lam]):1 for t in range(n)})
        for g in S:
            ok(all(t in E[g] for t in range(n) if g in anc[t,lam]))
        return True, bank, full, E
    return False, bank, full, E


def public_replay(A, z, C, lam, S):
    n = len(A)
    full, anc, _, _ = simulate(A,z,C,lam,mode='P')
    tags = {(t,0): ({t} if t in S else set()) for t in range(n)}
    known = {(t,0): raw(A,z,t) for t in range(n) if t not in S}
    for v in rounds(n,C,lam):
        t,r = v
        prev = own(v)
        if tags[prev]:
            tags[v] = set(tags[prev])
        else:
            l = ranking(v,candidates(t,r,C,lam,set()),A,known[prev],'P')
            par = l[0]
            tags[v] = tags[prev] | tags[par]
            if not tags[v]:
                known[v] = update(known[prev],known[par],t,r,n)
        ok(tags[v] <= anc[v] & S)
        ok(bool(tags[v]) == bool(anc[v] & S))
    isolated = all(len(anc[t,lam] & S)<=1 for t in range(n))
    if isolated:
        # Run only singleton-local states, not a deleted network.
        for g in S:
            local = {(g,0):raw(A,z,g)}
            def val(v):
                return local[v] if v in local else known[v]
            for v in rounds(n,C,lam):
                if tags[v] == {g}:
                    t,r = v
                    prev = own(v)
                    par = ranking(v,candidates(t,r,C,lam,set()),A,val(prev),'P')[0]
                    local[v] = update(val(prev),val(par),t,r,n)
                    ok(local[v] == full[v])
        ok(all(tags[t,lam] == anc[t,lam] & S for t in range(n)))
    return isolated, tags


# Exact conditional-on-label-bank payload-cube examples; small L is a toy
# expanded rank prefix, the same deterministic prefix implication applies.
rng = Random(360)
good_oq = good_p = many_oq = many_p = 0
for n in (4,8,16):
    aa = list(permutations(range(n))) if n==4 else [
        tuple(rng.sample(range(n),n)) for _ in range(48)]
    for A in aa:
        for C in (n,n//2):
            for lam in (1,2):
                choices = list(combinations(range(C),2))
                if len(choices)>10:
                    choices = rng.sample(choices,10)
                for SS in choices + [(0,)]:
                    S = set(SS)
                    # Outside values fixed; all active payload orientations.
                    for bits in product((0,1),repeat=len(S)):
                        z = [int(t%3==0) for t in range(n)]
                        for t,b in zip(sorted(S),bits):
                            z[t] = b
                        good, bank, full, E = signed_bank(A,z,C,lam,S,L=2)
                        good_oq += good
                        many_oq += good and len(S)>1
                        pg, tags = public_replay(A,z,C,lam,S)
                        good_p += pg
                        many_p += pg and len(S)>1
                        if good:
                            # Dense adaptive read on signed packets; keys may
                            # depend on values (payload-dependent denominators).
                            def stats(rows, q):
                                den = num = 0
                                for (t,(a,b)), cnt in rows.items():
                                    wt = 1+((q+1)*(a+b+t+1))%13
                                    den += cnt*wt
                                    num += cnt*wt*b
                                return den,num
                            actual = {(t,full[t,lam]):1 for t in range(n)}
                            def receive(rows):
                                d,x = stats(rows,1)
                                u = Q(x,d)
                                # All of exact first output can steer second.
                                q = u.numerator % n
                                d,x = stats(rows,q)
                                return u,Q(x,d)
                            ok(receive(bank) == receive(actual))
ok(good_oq > 0 and good_p > 0 and many_oq > 0 and many_p > 0)
print('local surrogate examples:', good_oq, good_p, many_oq, many_p)

# 3. Whole-bank birthday bound: compare exact pair counts, including hubs.
for n in range(4,13):
    # A few dense conflict-cliques with bounded backward ancestry.
    for G in range(1,min(n,5)+1):
        rows = [set((i+j)%n for j in range(G)) for i in range(n)]
        rows += [set(range(G)) for _ in range(n)]  # one broadcast hub
        conflicts = set().union(*(set(combinations(sorted(r),2)) for r in rows))
        ok(len(conflicts) <= sum(comb(len(r),2) for r in rows))
        ok(len(conflicts) <= 2*n*G*G)
        for N in range(1,min(n,4)+1):
            loss = sum(any(set(e)<=set(S) for e in conflicts)
                       for S in combinations(range(n),N))
            prob = Q(loss,comb(n,N))
            ok(prob <= Q(len(conflicts)*N*(N-1),n*(n-1)))
            ok(prob <= Q(4*G*G*N*N,n))
for m in (16, 32, 96, 2048):
    for c in (10, m//2, m):
        L=2**c
        for G in (2,8,16,m):
            n0=isqrt(L)//(64*G)
            ok(4096*G*G*n0*n0 <= L)
            if L>=1024:
                ok(2048*n0 <= L)
            for N in (0,n0,n0//2):
                ok(Q(4*G*G*N*N,L) <= Q(1,1024))
    ok(Q(6,2048) < Q(1,256))
    if m>=2048:
        ok(8*m**7 <= 2**m)
        ok(2**m * Q(1,2**(29*m)) <= 1)

# 4. For a small signed bank, cancel missing keys before selecting a basis.
# Two endpoints replace a public key 7 by keys 5/6; the canceled key 7
# is not represented in the basis. Exact numerator and denominator match.
base = [(1,7,11),(1,2,9)]
for z in (0,1):
    patch = [(-1,7,11),(1,5+z,17+z)]
    pos = [base[1],patch[1]]
    weight = {2:3,5:9,6:13,7:0}
    def numden(rows):
        return (sum(s*weight[k] for s,k,v in rows),
                sum(s*weight[k]*v for s,k,v in rows))
    ok(numden(base+patch)==numden(pos))
# Signed overlaps may produce invalid denominator; one fixed parse extension
# must be used on all candidate paths, including virtual shifted paths.
P=17
def parse(a):
    den,num=a
    return 0 if den==0 else ((num*pow(den,-1,P))%P)%3
def contrib(r, path, g):
    return ((r+2+g+sum(path))%P,(5+3*g-4*r+sum(path))%P)
def c0(r,path):
    return ((4+r+sum(path))%P,(1-r+2*sum(path))%P)
for j in range(-12,13):
    for other in product((0,1),repeat=2):
        cells=0
        for y in product(range(3),repeat=2):
            actual=[]
            for r in range(2):
                c=c0(r,y[:r]); target=contrib(r,y[:r],0)
                a=tuple((c[k]+j*target[k]+sum(x*contrib(r,y[:r],g+1)[k]
                        for g,x in enumerate(other)))%P for k in range(2))
                actual.append(parse(a))
            cells+=tuple(actual)==y
        ok(cells==1)

# 5. Conditional tag lengths, local carrier sizes and persistent grouping.
# Tags fix supports and counterfactual keys but not packet values. The
# persistent original x fixes actual key/sign list as well.
n=4
def tag(g,label):
    return (label%2, (g, (g+1)%n) if label%2 else (g,))
def keys(g,label,x):
    p,support=tag(g,label)
    return tuple((t, (2*p+x+t)%5) for t in support)
def Z(g,label,x):
    return tag(g,label),x
for A in permutations(range(n)):
    for x in product((0,1),repeat=n):
        tags=tuple(Z(g,A[g],x[g]) for g in range(n))
        for B in permutations(A):
            if tuple(Z(g,B[g],x[g]) for g in range(n))==tags:
                for g in range(n):
                    ok(keys(g,A[g],x[g])==keys(g,B[g],x[g]))
        # Size ratio retained only in average; never replace large nuisance.
        sizes=[len(tag(g,A[g])[1]) for g in range(n)]
        merged=[sum(sizes[:2]),sum(sizes[2:])]
        ok(Q(sum(sizes),n)*2 == Q(sum(merged),len(merged)))
# Exact fiber regrouping marginal (nonuniform on individual positions).
for M in (1,2):
    prior = list(product(list(permutations(range(4))),repeat=M))
    fibers=defaultdict(list)
    for a in prior:
        z=tuple(sum(row[g]%2 for row in a)%2 for g in range(4))
        # "persistent tag" local in raw labels, and unordered sets in pairs.
        sets=tuple(tuple(sorted(row[i:i+2])) for row in a for i in (0,2))
        fibers[(z,sets)].append(a)
    original=Q(1,len(prior))
    for f in fibers.values():
        # canonical/alternate independently from exact fiber, then fair choice
        for a in f:
            ok(Q(len(f),len(prior))*Q(1,len(f)) == original)
        # detour bound independent of alternate group's distribution
        for a in f:
            for b in f:
                ok(all(set(row[i:i+2])==set(rowb[i:i+2])
                       for row,rowb in zip(a,b) for i in (0,2)))

# 5b. One-bit common mark refutes unmarked bounded size-bias transfer.
for n in (3,4,5,6,7,8):
    hist = Counter(n * (sum(a[i]>a[j] for i in range(n)
                            for j in range(i+1,n))%2)
                   for a in permutations(range(n)))
    ok(hist == {0:factorial(n)//2,n:factorial(n)//2})
    biased = {v: v*mass for v,mass in hist.items() if v}
    ok(set(biased) == {n} and n>2)
ok(32*Q(7,10)<24)  # n=24 already suffices since ln 2<7/10
# e^(7/10)>2 by a positive Taylor partial sum.
ok(sum(Q(7,10)**i/factorial(i) for i in range(5))>2)

# 6. Every cap/exponent in the displayed law, using integer certificates.
for m in (2048,4096,8192,16384,32768,65536,2**19,2**20,2**26):
    p=10*m+32
    u=512*m
    ell=p+u+3*m+12
    L=8*m**7
    Hv=L
    dv=5*m**5
    ok(p<=12*m and ell+1<=1024*m)
    for delta in (2,3,m):
        D=2**ceil_log(delta)
        d=delta*Hv*L*(dv+1)
        gamma=ceil_log(L+1)+L*(2*m)*p+L*L*(u+2)
        B=(ell+1)*(delta-1)*Hv*L*(dv+1)
        Bstar=B+gamma*delta*Hv
        Lstar=d*(ell+1)+2*B+14+2*ceil_log(D)
        Dstar=d*(ell+1)+Bstar+ceil_log(m**3)+m+ceil_log(D)+16
        ok(D<=2*m and d<=2**10*m**20)
        ok(gamma<=2**17*m**15)
        ok(B<=2**20*m**21 and Bstar<=2**22*m**23)
        ok(Lstar<=2**22*m**21 and Dstar<=2**23*m**23)
        for b in (1,2**20):
            cb=m**3*b+1
            K=16*cb*(Lstar+Dstar+1)
            ok(K<=2**30*b*m**26 and 4*K+1<=2**33*b*m**26)
            G=32*m
            R0=2**12*D*G
            ok(R0 <= 2**13*m*G)
            s0=2*b*R0*dv+1
            ok(s0<=2**4*b*R0*m**5)
            Ns=2**37*D**3*s0*ell
            Kl=2**46*D**3*(4*K+1)*d*s0*ell**2
            ok(Ns<=2**54*b*R0*m**9)
            ok(Kl<=2**118*b*b*R0*m**56)
            d1=Hv*L*(dv+1)
            Ka=8*(d1*(ell+1)+ceil_log(m**3)+m+16)
            ok(Ka+1<=2**14*d1*m)
            ok(2**30*(Ka+1)*d1*s0*ell**2*b<=2**87*b*b*R0*m**46)
            ok(Q(12*b*G,b*R0)<Q(1,256*D))
        # Exact loss arithmetic of the enlarged recursion.
        ok(Q(1,64*D)+2*Q(1,128*D)+Q(1,256*D)<Q(1,16*D))
        ok(1-2*(Q(1,10)+Q(1,512))>Q(79,100))
        ok(Q(79,100)-Q(1,16)-Q(1,128)-Q(5,128)>Q(67,100))
        ok(Q(56,100)-Q(1,256*D)>Q(42,100))
    ok(16+26+260 < 304 and 16+26+180 < 224)
    ok(Q(5*2*m*p+1,m*m)<=121)
    ok(Q(5*2*m*p+1,m**3)<=1)
    ok(Q((10*m+3)*2*m*p+1,m**3)<=244)
    ok(Q((640*m+3)*2*m*p+1,m**3)<=15361)
    ok(128*(15361+2)==1966464 and 9+8*(15361+2)==122913)

def thresholds(m,delta,S,cb):
    A=304+116*ceil_log(m)+(6*delta-10)*S
    B=224+94*ceil_log(m)+2*cb+(4*delta-4)*S
    return max(A,B)
for m,S,cb in ((8192,1,25),(32768,384,33),(2**19,15744,993),
               (2**20,31488,1977),(2**26,1966464,122913)):
    for k in range(5):
        M0=m*2**k
        for delta in (2,3):
            ok(8*(thresholds(M0,delta,S,cb)+1)<3*M0)
for m,S0,cb in ((16384,1,25),(32768,384,33),(2**19,15744,993)):
    for k in range(12):
        mm=m*2**k
        S=1 if S0==1 else max(S0,2*ceil_log(128*mm))
        ok(16*(304+116*ceil_log(mm)+1)<3*mm)
        ok(4*(224+94*ceil_log(mm)+2*cb+1)<mm)
        delta=mm//(32*S)
        if delta>=2:
            ok(8*(thresholds(mm,delta,S,cb)+1)<3*mm)
        # Monotone at next dyadic transition for the residual terms.
        ok(116*16 < 3*mm and 94*4 < mm)

print('Phase 36 exact checks:', checks, 'PASS')
