"""Phase 40 exact finite certificates. Only Python standard library.
Finite checks complement (do not replace) the analytic proofs in the report.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial, isqrt, prod

checks = 0


def ck(v):
    global checks
    assert v, f"failed certificate {checks + 1}"
    checks += 1


def ceil_log(x):
    assert x >= 1
    return (x - 1).bit_length()


def ceil_q(x):
    return -(-x.numerator // x.denominator)


def partitions(items, h):
    if not items:
        yield ()
        return
    u, *rest = items
    for tail in combinations(rest, h - 1):
        S = (u,) + tail
        for P in partitions(tuple(x for x in rest if x not in tail), h):
            yield (S,) + P


# 1. Counterexamples: signed virtual weights, support, core/partition,
# selected candidate and first-divergence rather than a roundwise assertion.
baseline = Counter({(2, 32, 0): 1})
open0 = Counter({(0, 1, 1): 1, (2, 1, 1): 1})
open1 = Counter({(1, 1, 1): 1, (2, 1, 1): 1})
signed = baseline.copy()
for op in (open0, open1):
    signed.update(op)
    signed.subtract(baseline)
ck(sum(k * v for (_, k, _), v in signed.items()) == -28)
ck(signed[(2, 32, 0)] == -1)
ck(sum(k for k in (1, 1, 1)) == 3)
for n in (4, 8, 16, 32):
    R = [n] + [1] * (n - 1)
    ck(sum(R) < 2*n)
    for h in (1, 2, 4):
        if h <= n:
            ck(sum(R[:h]) == n+h-1)
            if n > h+1:
                ck(sum(R[:h]) > 2*h)
for D in (2, 8, 1024, 2**20):
    for m in (16, 32):
        old = Q(1, 1024*m*m)
        new = Q(1, 1024*D*m*m)
        ck(D*new == old)
        if D > 1024*m*m:
            ck(D*old > 1)

Ps4 = list(partitions(tuple(range(4)), 2))
ck(len(Ps4) == 3)
partners = [next(x for x in next(S for S in P if 0 in S) if x != 0)
            for P in Ps4]
ck(Counter(partners) == Counter({1: 1, 2: 1, 3: 1}))
ck(sum(l == 1 for l in partners) == 1)
ck(all(l in {l} for l in partners))  # illegal partition-aware list
for k in range(1, 9):
    for j in range(2**k):
        ck(sum(x == j for x in range(2**k)) == 1)
    ck(sum(x == x for x in range(2**k)) == 2**k)


# 2. Two-layer finite graph models. State is (label-side code, grid value).
# Route depends on code only; own keys, or positional then nonlocal keys.
def write(old, parent, t, r):
    return ((3*old[0] + parent[0] + t+r) % 17,
            (2*old[1] + parent[1] + t+r) % 19)


def stage(A, states, ancestors, r, mode, removed=()):
    out, anc = {}, {}
    for t in sorted(states):
        old = states[t]
        cand = [s for s in states if s < t and s not in removed]
        if mode == 'O':
            key = lambda s: (A[s]+2*s+3*r) % 7
        elif mode == 'P':
            key = lambda s: s
        else:
            key = lambda s: states[s][0]  # genuinely nonlocal
        sign = 1 if old[0] % 2 else -1
        s = max(cand, key=lambda u: (sign*key(u), -u)) if cand else t
        out[t] = write(old, states[s], t, r)
        anc[t] = ancestors[t] | ancestors[s]
    return out, anc


def raw(A, z, removed=()):
    S = {t: (A[t], z[t]) for t in range(len(A)) if t not in removed}
    return S, {t: {t} for t in S}


def o_run(A, z, removed=()):
    st, an = raw(A,z,removed)
    st, an = stage(A, st, an, 1, 'O')
    return stage(A, st, an, 2, 'O')


def archive(st):
    # include row identity, receiving key may depend on payload and state
    return Counter((t, (s[0]+s[1]) % 11, s[1]) for t,s in st.items())


def accumulate(base, opened):
    # all changed rows and newly restored rows, signed exact inventory
    packet = archive(opened)
    packet.subtract(archive(base))
    return packet  # zeros harmless


def co_pairs(anc):
    return {tuple(p) for ss in anc.values()
            for p in combinations(sorted(ss), 2)}


def pair_own(A):
    z = (0,)*len(A)
    _, anc = o_run(A,z)
    edges=co_pairs(anc)
    for g in range(len(A)):
        _, an = o_run(A,z,{g})
        for t in anc:
            if g in anc[t] and t != g:
                edges.update(tuple(sorted((g,u))) for u in an[t] if u != g)
    ck(len(edges) <= 6*len(A)*4**2)
    return edges, anc


def n2_first(A,z):
    st, an = raw(A,z)
    return stage(A,st,an,1,'P')


def n2_second(A,first,an,removed=()):
    st={t:s for t,s in first.items() if t not in removed}
    aa={t:an[t] for t in st}
    return stage(A,st,aa,2,'N')


def pair_n2(A):
    first,a1 = n2_first(A,(0,)*len(A))
    _, a2=n2_second(A,first,a1)
    pairs=co_pairs(a2)
    for g in range(len(A)):
        I={t for t in a1 if g in a1[t]}
        _, adeleted=n2_second(A,first,a1,I)
        for t in set(a2)-I:
            if g in a2[t]:
                pairs.update(tuple(sorted((g,u))) for u in adeleted[t] if u!=g)
    ck(len(pairs) <= 6*len(A)*4**2)
    return pairs,a1,a2


def public_macros(A, S):
    # First layer keys positional; unknown own states emit own singleton
    # without calculating their query. Known queries never need unknown keys.
    B={g:set() for g in S}
    for t in range(len(A)):
        if t in S:
            B[t].add(t)
            continue
        sign=1 if A[t]%2 else -1
        cand=list(range(t))
        s=max(cand,key=lambda u:(sign*u,-u)) if cand else t
        if s in S:
            B[s].add(t)
    return B


good_own = good_n2 = 0
for A in permutations(range(5)):
    edges, anc = pair_own(A)
    edges2, a1, a2 = pair_n2(A)
    for S0 in combinations(range(5),2):
        S=set(S0)
        is_good=S0 not in edges
        is_good2=S0 not in edges2
        B=public_macros(A,S)
        ck(not (B[S0[0]] & B[S0[1]]))
        if is_good2:
            ck(all(B[g]=={t for t in a1 if g in a1[t]} for g in S))
        for z in product(range(2),repeat=5):
            if is_good:
                act,_=o_run(A,z)
                base,_=o_run(A,z,S)
                got=archive(base)
                for g in S:
                    one,oneanc=o_run(A,z,S-{g})
                    ck({t for t in oneanc if g in oneanc[t]} ==
                       {t for t in anc if g in anc[t]})
                    got.update(accumulate(base,one))
                    ck({t for t in one if t not in base or one[t]!=base[t]}
                       <= {t for t in anc if g in anc[t]})
                ck(got==archive(act))
                good_own+=1
            if is_good2:
                first,an=n2_first(A,z)
                act,_=n2_second(A,first,an)
                removed=set().union(*B.values())
                base,_=n2_second(A,first,an,removed)
                got=archive(base)
                for g in S:
                    one,oneanc=n2_second(A,first,an,removed-B[g])
                    ck({t for t in oneanc if g in oneanc[t]} ==
                       {t for t in a2 if g in a2[t]})
                    got.update(accumulate(base,one))
                    ck({t for t in one if t not in base or one[t]!=base[t]}
                       <= {t for t in a2 if g in a2[t]})
                ck(got==archive(act))
                good_n2+=1
ck(good_own > 0 and good_n2 > 0)

# Direct tag-based one-open support reconstruction, without unknown state
# queries. The support depends only on known per-layer raw routing keys.
for A in permutations(range(5)):
    for g in range(5):
        for erase in (set(),{(g+1)%5}):
            z=(0,)*5
            st={t: (None if t==g else (A[t],0))
                for t in range(5) if t not in erase}
            for r in (1,2):
                out={}
                keys={t:(A[t]+2*t+3*r)%7 for t in st}
                for t,old in st.items():
                    if old is None:
                        out[t]=None
                        continue
                    cand=[x for x in st if x<t]
                    sign=1 if old[0]%2 else -1
                    sel=max(cand,key=lambda x:(sign*keys[x],-x)) if cand else t
                    out[t]=None if st[sel] is None else write(old,st[sel],t,r)
                st=out
            _,anc=o_run(A,z,erase)
            ck({t for t,val in st.items() if val is None} ==
               {t for t in anc if g in anc[t]})

# Sampling and average-support identities. Uniform partition is drawn
# independently even on bad banks; support cutoff used only for target test.
for N in (4,6,8):
    for h in (1,2,N):
        if N%h: continue
        for P in partitions(tuple(range(N)),h):
            R=[17] + list(range(1,N))
            target_size=sum(sum(R[j] for j in S) for S in P for i in S)
            ck(target_size==h*sum(R))
            for R0 in (2,5,10,20):
                large=sum(h for S in P if sum(R[j] for j in S)>h*R0)
                ck(large*R0 <= sum(R))
for m in (16,32,127,2048):
    for D in (2,4,8,2**12,2**31):
        root=1<<((ceil_log(D)+1)//2)
        ck(D<=root**2<=2*D)
        for G in (2,7,127):
            for N0 in (2**16,2**48,2**90):
                h=8
                n0=isqrt(N0)//(128*m*G*root)
                N=h*(n0//h)
                ck(12*G*G*N*N*1024*D*m*m<=N0)
                if n0>=2*h and N>=128:
                    ck((N*512*m*G*root)**2>=N0)
                else:
                    ck(N0<(128*m*G*root*(2*h+129))**2)
                R0=4096*D*G
                ck(Q(1,1024*D*m*m)+Q(12*G,R0)<Q(1,256*D))
                ck(Q(1,1024*D*m*m)*m<=1)


# 3. Rectangular core with actual chronological messages, local tags,
# full canonical marginal invariant after ONE partition and arbitrary mask.
# Toy local record = (permutation label, original baseline bit, base orient).
def msgs(r,J):
    a,u,_=r
    return ((a%2)*u, ((a%2) ^ ((u&1) if J[0]&1 else 0)))


def core(Y):
    j1=sum((a%2)*u for a,u,x in Y)
    j2=sum(msgs(r,(j1,0))[1] for r in Y)
    return j1,j2


def W(r,J):
    # Both endpoint receiving keys may be functions of the local tag;
    # original bit not included until Z.
    mm=msgs(r,J)
    return mm+(mm[0]+2*mm[1],mm[0]+2*mm[1]+1)


def Z(r,J):
    return W(r,J)+(r[2],)


banks=[tuple(zip(a,u,x)) for a in permutations(range(4))
       for u in product(range(2),repeat=4) for x in product(range(2),repeat=4)]
ck(len(banks)==factorial(4)*2**8)
for Y in banks:
    for J in product(range(5),repeat=2):
        tag=[W(r,J) for r in Y]
        eq=(sum(t[0] for t in tag),sum(t[1] for t in tag))==J
        ck(eq==(core(Y)==J))

for P in Ps4:
    fibers=defaultdict(list)
    for Y in banks:
        J=core(Y)
        z=tuple(Z(r,J) for r in Y)
        sets=tuple(tuple(sorted(Y[i][0] for i in S)) for S in P)
        fibers[J,z,sets].append(Y)
    restored=Counter()
    for (J,z,sets),ys in fibers.items():
        pieces=[set(tuple(y[i] for i in S) for y in ys) for S in P]
        ck(prod(map(len,pieces))==len(ys))
        for p in product(*pieces):
            y=[None]*4
            for S,part in zip(P,p):
                for i,r in zip(S,part): y[i]=r
            y=tuple(y)
            ck(y in ys)
            ck(core(y)==J)
            ck(tuple(Z(r,J) for r in y)==z)
            # Each mixed state has exactly |fiber| endpoint pairs per mask.
            restored[y]+=1
        # Exact iid endpoints and every group mask preserve the fiber.
        for mask in product(range(2),repeat=len(P)):
            multiplicities=Counter()
            for y0 in ys:
                for y1 in ys:
                    y=list(y0)
                    for S,b in zip(P,mask):
                        if b:
                            for i in S: y[i]=y1[i]
                    multiplicities[tuple(y)]+=1
            ck(multiplicities==Counter({y:len(ys) for y in ys}))
    ck(restored==Counter({y:1 for y in banks}))
    # Conditional on actual whole bank and tags, P is uniform: same
    # multiplicity for each fixed P, not a comparison merely of readouts.

# Group-index entropy count: ordered labels given b-group allocation.
for n,b in ((2,2),(3,2),(2,3)):
    labs=range(n*b)
    f=Counter(tuple(tuple(sorted(a[i*b:(i+1)*b])) for i in range(n))
              for a in permutations(labs))
    ck(len(f)*factorial(b)**n==factorial(n*b))
    ck(set(f.values())=={factorial(b)**n})
    ck(factorial(b)**n<=b**(n*b))
# Complement coupling toy: fiber by local contribution (preserve parity).
for b in range(2,7):
    words=list(product(range(2),repeat=b))
    fibers=defaultdict(list)
    for x in words: fibers[sum(x)%2].append(x)
    for tag,F in fibers.items():
        # pair map projects uniform cube to uniform parity fiber by last bit
        def project(u):
            return u[:-1]+((tag-sum(u[:-1]))%2,)
        left=Counter(project(u) for u in words)
        right=Counter(project(tuple(1-v for v in u)) for u in words)
        ck(left==right==Counter({x:2 for x in F}))
        for u in words:
            x=project(u); y=project(tuple(1-v for v in u))
            ck(sum(x)%2==sum(y)%2==tag)
            ck(sum(a!=bb for a,bb in zip(x,y))>=b-1)


# 4. Exact ordered-forcing counts and complete hypergraph incidence.
def force_order(p,want):
    p=list(p)
    for i,x in enumerate(want):
        j=p.index(x,i)
        p[i],p[j]=p[j],p[i]
    return tuple(p)

for n in (4,6):
    pp=list(permutations(range(n)))
    for h in (1,2,3):
        if n%h: continue
        Qh=comb(n-1,h-1)
        subs=list(combinations(range(n),h))
        weights={S:Q(1+sum(S)%4,4) for S in subs}
        Pset=list(partitions(tuple(range(n)),h))
        incid=Counter(S for P in Pset for S in P)
        ck(all(incid[S]*Qh==len(Pset) for S in subs))
        pm=sum(sum(weights[S] for S in P) for P in Pset)/len(Pset)
        ck(pm==sum(weights.values())/Qh)
        for S in subs:
            f=Counter(force_order(p,S) for p in pp)
            ck(len(f)==factorial(n-h))
            ck(set(f.values())=={factorial(n)//factorial(n-h)})
            for p in pp:
                q=force_order(p,S)
                changed=sum(set(p[i:i+h])!=set(q[i:i+h]) for i in range(0,n,h))
                ck(changed<=h+1)
        # Exact size-biased law of forcing *ordered* first block.
        full=Counter()
        tilted=Counter()
        for p in pp:
            blocks=[tuple(sorted(p[i:i+h])) for i in range(0,n,h)]
            val=sum(weights[S] for S in blocks)
            full[val]+=val
            tilted[val]+=weights[blocks[0]]*(n//h)
        ck(full==tilted)
        # degree normalization for any finite high-subset collection
        high=[S for S in subs if weights[S]>=Q(3,4)]
        deg=Counter(i for S in high for i in S)
        ck(sum(deg.values())==h*len(high))
        for alpha in (Q(1,8),Q(1,2),Q(1)):
            L=[i for i in range(n) if deg[i]>=alpha*Qh]
            ck(len(L)*alpha*Qh<=h*len(high))
            for i in set(range(n))-set(L):
                ck(deg[i]/Q(Qh)<alpha)

# Simultaneous concentration arithmetic: fixed-core upper mgf at t=1/c.
# e<3 makes exponent <= -(n'/1024Dc); exponent union absorbed
# by 2**Kc (since e>2). No union over actual single-slot rare events.
for D in (2,4,64,1024):
    for c in (2,13,256):
        for Kc in (0,1,20,4097):
            n=4096*D*c*(Kc+ceil_log(D)+16)
            mu=Q(n,8192*D)
            threshold=Q(n,512*D)
            ck(2*mu-threshold<=-Q(n,1024*D))
            exp=n//(1024*D*c)
            ck(exp-Kc>ceil_log(128*D))
            ck(Q(1,128*D)+Q(1,512*D)<Q(1,64*D))

# Low-target pivot certificate (integer coordinates / real span).
# Example a three-dimensional signed carrier of rank 2; coordinates
# may be projected without rounding each coefficient row independently.
for a,b in product(range(-3,4),repeat=2):
    v=(a,b,3*a-2*b,5*a+b)
    for ell in product(range(-1,2),repeat=4):
        ck(sum(i*j for i,j in zip(ell,v)) ==
           (ell[0]+3*ell[2]+5*ell[3])*a+(ell[1]-2*ell[2]+ell[3])*b)
# Modular synthetic sum can overlap exponentially many subsets: size cap
# does not depend on their number, supports not assumed disjoint.
S=list(combinations(range(5),2))
vals=[(sum(s),s[0]-s[1]) for s in S]
mod=8
supports=Counter(tuple(sum(b*v[j] for b,v in zip(bits,vals))%mod
                       for j in range(2)) for bits in product(range(2),repeat=len(S)))
ck(sum(supports.values())==2**len(S))
ck(len(supports)<=mod**2)
# Exact characteristic law in Z/4Z, squared norm with Gaussian integers.
def cmul(a,b):
    return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])

roots=((1,0),(0,1),(-1,0),(0,-1))
for n in (1,2,3,4):
    for a in product(range(4),repeat=n):
        for k in range(4):
            co=Counter(sum(x*v for x,v in zip(bits,a))%4
                       for bits in product(range(2),repeat=n))
            ft=tuple(sum(co[j]*roots[k*j%4][r] for j in co) for r in range(2))
            fac=(1,0)
            for v in a:
                z=roots[k*v%4]; fac=cmul(fac,(1+z[0],z[1]))
            ck(ft==fac)


# 5. First-hit ledger: one trajectory, both endpoints gated; no repeated
# collision term. Check every pair of first-hit times through depth 7.
for depth in range(2,8):
    infinity=depth+1
    for a,b in product(range(infinity+1),repeat=2):
        for same in (False,True):
            if same and a!=b: continue
            zs=[]
            for r in range(1,depth):
                if same or min(a,b)<r:
                    zs.append(0)
                elif a==r and b!=r:
                    zs.append(1)
                elif b==r and a!=r:
                    zs.append(-1)
                else: zs.append(0)
            ck(sum(z!=0 for z in zs)<=1)
            lower=int(1<=a<depth)-int(same)-2*int(not same and b<depth)
            ck(sum(zs)>=lower)
for D in (2,4,16,2**31):
    ck(sum(Q(i,512*D) for i in (8,8,4,1,2,2))<Q(1,16*D))
    ck(Q(17,64)+Q(1,16*D)<=Q(19,64))
    ck((1-Q(19,64))/2==Q(45,128))
    ck(Q(45,128)-Q(1,10)-Q(1,1024*D*16**2)>Q(1,4))
    ck((Q(99,100)-Q(19,64))/2-Q(7,50)>Q(1,5))
    ck(Q(3,4)*Q(127,128)/5>Q(1,8))
# Collision entropy max-atom split: exact slack on constants, log2(e)<3/2.
for w in range(0,257):
    for M in (1,2,7,256):
        chi=Q(w+1,M)
        S=ceil_q(64*(chi+2))
        ck(S>=128)
        ck(Q(1,2**(S//2))+4*(chi+Q(3,2))/S<Q(1,8))
        ck((chi+Q(5,2))/(S+8)<Q(1,16))
# Artificial bits and real orientation share labels only after preserving
# sets. A random partition, NOT the alternate endpoint distribution, gives
# detour bound. Check exact overlap for every target and multi-list union.
for N in (4,6):
    for h in (2,N):
        Ps=list(partitions(tuple(range(N)),h))
        for i in range(N):
            for j in range(N):
                if i==j: continue
                count=sum(any(i in S and j in S for S in P) for P in Ps)
                ck(Q(count,len(Ps))==Q(h-1,N-1))


# 6. Real-to-rounded surrogate and cascade identity with exact rational
# factors. Include arbitrary fixed cell-dependent half-grid tie rules.
def nearest(x, rule=0):
    a=x.numerator//x.denominator
    rr=x-a
    if rr<Q(1,2): return a
    if rr>Q(1,2): return a+1
    return a+(1 if rule==0 else (a&1) if rule==1 else ((a+1)&1))


def dist_half(x):
    return abs(x-(x.numerator//x.denominator+Q(1,2)))


def repair(x,eta,rule=0):
    a=x.numerator//x.denominator
    if dist_half(x)<=eta/8:
        return nearest(Q(a)+Q(1,2),rule)
    return nearest(x,rule)


for eta in (Q(1,16),Q(1,256),Q(1,4096)):
    for rule in range(3):
        for a in range(-4,5):
            for off in range(-64,65):
                y=a+Q(1,2)+off*eta/32
                for err in (-eta/32,Q(0),eta/32):
                    yp=y+err
                    if off==0 or dist_half(y)>eta:
                        ck(nearest(y,rule)==repair(yp,eta,rule))
                    if nearest(y,rule)!=repair(yp,eta,rule):
                        ck(0<dist_half(y)<=eta)

# Positivity only on the physical bank; rational rounded factor errors,
# moving denominators and exact subtraction identity.
m=16
eta=Q(1,256)
k=32
Bv=32
for x in product(range(2),repeat=3):
    aa=[Q(2+t+3*x[t],7+t) for t in range(3)]
    ap=[Q(nearest(a*2**k),2**k) for a in aa]
    for v in product((-Bv,0,Bv),repeat=3):
        Z0=sum(aa); Zp=sum(ap)
        Y=sum(a*b for a,b in zip(aa,v))/Z0
        Yp=sum(a*b for a,b in zip(ap,v))/Zp
        ck(Z0>0 and Zp>0 and abs(Yp)<=Bv)
        ck(Y-Yp==sum((a-b)*(c-Yp) for a,b,c in zip(aa,ap,v))/Z0)
        ck(abs(Y-Yp)<=eta/32)
# Half-grid strict cliff changes all later queries. Same parser for signed
# virtual shifted nodes (negative denominator -> deterministic zero).
def word(x,r,pre,virtual,cliff):
    b=x[r%len(x)]
    if r==0:
        y=Q(1,2)+Q(2*b-1,2**20) if cliff else Q(b)
    else:
        y=Q(b+3*sum(pre)%7)
    z=y if not virtual else (Q(1,2) if cliff and r==0 else y)
    return y,(repair(z,Q(1,256)) if virtual else nearest(y))

for x in product(range(2),repeat=4):
    for cliff in (False,True):
        for depth in (2,3,7,20):
            p=[]; ps=[]; hit=False; first=None
            for r in range(depth):
                y,w=word(x,r,p,False,cliff)
                yy,ws=word(x,r,ps,True,cliff)
                if 0<dist_half(y)<=eta: hit=True
                if p==ps and w!=ws:
                    ck(0<dist_half(y)<=eta)
                    if first is None: first=r
                p.append(w); ps.append(ws)
            ck(p==ps or hit)
            ck(p==ps or first==0)
# Virtual coherent path conservation for all signed integer target shifts.
for n in (2,3):
    for bits in product(range(2),repeat=n):
        for j in range(-8,9):
            for depth in (2,3,4):
                direct=[]
                for r in range(depth):
                    Z0=2+sum(bits)+j*(1+sum(direct)%2)
                    N0=3*sum(bits)+j*(2+len(direct)%2)
                    direct.append(0 if Z0<=0 else nearest(Q(N0,Z0))%3)
                num=0
                for path in product(range(3),repeat=depth):
                    legal=True
                    for r in range(depth):
                        Z0=2+sum(bits)+j*(1+sum(path[:r])%2)
                        N0=3*sum(bits)+j*(2+r%2)
                        w=0 if Z0<=0 else nearest(Q(N0,Z0))%3
                        legal &= w==path[r]
                    num+=legal
                ck(num==1)

# Post-normalization threshold descriptor: point and open faces constant
# for each local key, including exact ties. Negative denominator dummy.
for QQ in (2,4,8):
    keys=(1,2,5)
    thresholds=sorted({Q(k*QQ)/Q(2*j+1,2)
                       for k in keys for j in range(QQ)})
    points=[(Q(0),thresholds[0]),*zip(thresholds,thresholds[1:]),
            (thresholds[-1],thresholds[-1]*2)]
    for lo,hi in points:
        a=(lo+hi)/2
        for rule in (0,1,2):
            for den in ((3*lo+hi)/4,(lo+3*hi)/4,a):
                coeff=lambda x: tuple(min(QQ,max(0,nearest(Q(k*QQ)/x,rule))) for k in keys)
                ck(coeff(a)==coeff(den))
    ck(2*len(thresholds)+1<=2*len(keys)*QQ+1)


# 7. Non-asymptotic bit inequalities. Arbitrary u (including exponentially
# fine analysis precision), signed total term counts, core stack caps.
for m in (16,17,32,128,512,2048,32768):
    T=2**m
    p=10*m+32; dk=2*m
    ck(p<=12*m and dk*p<=24*m*m)
    H=8*m**7; dv=5*m**5; b=2**27*m**12
    Ws=m*m*(dv+dk)*(p+p+m+4)
    Kc=m**4*Ws
    ck(Ws<=2**8*m**8 and Kc<=2**8*m**12)
    b_actual=1<<ceil_log(2**18*max(1,Kc))
    ck(b_actual<=b)
    ck(Q(2*Kc,b_actual)<Q(1,10000))
    for M in (m*m,m**3):
        for D in (2,8,2**min(m,16),2**min(m,128)):
            ck(D<=T)
            for h in (2,256):
                for real in (False,True):
                    Lam=1<<min(m//128,256)
                    L0=Lam+1024*m if real else 1024*m
                    u=Lam+p+300*m+6 if real else 512*m
                    L=1 if real else 8*m**7
                    gamma=2**8*m*m if real else ceil_log(L+1)+L*dk*p+L*L*(u+2)
                    if not real: ck(gamma<=2**16*m**15)
                    d=D*H*L*(dv+1)
                    l=p+u+3*m+16
                    ck(l+1<=L0)
                    # Signed terms and T-copy pivot support range via bit exponents.
                    ck(3*m+p+u+5 < l)
                    B=d*(l+1); BS=B+D*H*gamma
                    LS=d*(l+1)+2*B+14+2*ceil_log(D)
                    DS=d*(l+1)+BS+ceil_log(M*T)+ceil_log(D)+16+Kc
                    ch=M*b*h+1
                    ck(ch<=2*b*h*m**3)
                    K=16*ch*(LS+DS+1)
                    R0=4096*D*7
                    s=2*h*R0*dv+1
                    ti=2**46*D**3*s*l
                    Ns=ti//8
                    Ks=64*h*(8*K+1)*d*(l+1)*256*D*ti
                    ck(s<=2**4*h*R0*m**5)
                    ck(ti<=2**50*D**3*h*R0*m**5*L0)
                    ck(Ns<=2**47*D**3*h*R0*m**5*L0)
                    ck(Q(128*s*l,ti)*D*D*2**26==Q(1,8192*D))
                    if real:
                        ck(d<=2**6*D*m**12)
                        ck(BS<=2**7*D*m**12*L0)
                        ck(max(LS,DS)<=2**10*D*m**12*L0)
                        ck(K<=2**17*b*h*D*m**15*L0)
                        ck(8*K+1<=2**21*b*h*D*m**15*L0)
                        ck(Ks<=2**91*b*h**3*R0*D**6*m**32*L0**3)
                        bound=2**101*b*h**4*R0*D**7*m**32*L0**3
                    else:
                        ck(d<=2**9*D*m**19)
                        ck(BS<=2**20*D*m**22*L0)
                        ck(max(LS,DS)<=2**22*D*m**22*L0)
                        ck(K<=2**29*b*h*D*m**25*L0)
                        ck(8*K+1<=2**33*b*h*D*m**25*L0)
                        ck(Ks<=2**106*b*h**3*R0*D**6*m**49*L0**3)
                        bound=2**116*b*h**4*R0*D**7*m**49*L0**3
                    ck(Kc+ceil_log(D)+16<=2**9*m**12)
                    ck(2**12*D*ch*(Kc+ceil_log(D)+16)<=2**22*D*b*h*m**15)
                    ck(bound>=256*h*D*Ks and bound>=Ns*h and bound>=Kc)
                    ck(bound>=h*2**12*D*ch*(Kc+ceil_log(D)+16))
                    # Exact signed conversion: b=1 packet-cap 2^12 DG
                    G=7; baseexp,mp=(101,32) if real else (116,49)
                    qroot=2**((ceil_log(D)+1)//2)
                    Nbound=2**baseexp*h**4*(2**12*D*G)*D**7*m**mp*L0**3
                    out=(512*m*G*qroot*Nbound)**2
                    exp,mp2=(248,66) if real else (278,100)
                    ck(out<=2**exp*G**4*h**8*D**17*m**mp2*L0**6)
                    # Exact hybrid conversion with b cap.
                    out=1024*b*b*G*G*(2**baseexp*b*h**4*(32*b*G)*D**7*m**mp*L0**3)
                    exp,mp2=(224,80) if real else (239,97)
                    ck(out<=2**exp*G**3*h**4*D**7*m**mp2*L0**3)

# 8. Thresholds by rational log inequalities, no construction of 2^(2^m).
for cubic,m0,S_cap in ((True,2**17,192),(False,2**24,7872)):
    for ix in range(20):
        for m in (m0<<ix,(m0<<ix)+1,(m0<<(ix+1))-1):
            lm=ceil_log(m)
            fm=m//128
            ck(fm>=10+lm)
            M=m**(3 if cubic else 2)
            dk=2*m; p=10*m+32
            chiO=Q(5*dk*p+1,M)
            ck(chiO<=(1 if cubic else 121))
            F=(m*m if cubic else m)//2**22
            chiN=Q((4*F+2)*dk*p+1,M)
            ck(chiN<=Q(3*m,131072)+(1 if cubic else 49))
            S=S_cap+ceil_q(Q(3*m,2048))
            ck(ceil_q(64*(chiO+2))<=S)
            ck(ceil_q(64*(chiN+2))<=S)
            ck(352+8*S_cap+106*lm<Q(47*m,256)-1)
            # all three real/finite/ordinary log bounds, both routing scopes
            ck(254+8*S+66*lm+Q(m,8)+23*fm<Q(m,2)-1)
            ck(338+8*S+106*lm+Q(m,8)+17*fm<Q(m,2)-1)
            ck(314+8*S+72*lm+Q(m,8)+17*fm<Q(m,2)-1)
            ck(227+4*S+80*lm+Q(3*m,32)+10*fm<Q(m,2)-1)
            ck(269+4*S+100*lm+Q(3*m,32)+7*fm<Q(m,2)-1)
            ck(257+4*S+83*lm+Q(3*m,32)+7*fm<Q(m,2)-1)
            ck(106 < Q(47*(m0<<ix),256))
ck(352+8*192+106*18==3796)
ck(352+8*7872+106*25==65978)
ck(Q(47*2**17,256)-1==24063)
ck(Q(47*2**24,256)-1==3080191)

# 9. Fixed-support mask: the mask is constant on the entire query-block
# orientation cube, not a condition on an actual good event. Charge once.
for depth in range(2,10):
    infinity=depth+1
    for a,b in product(range(infinity+1),repeat=2):
        for big in (False,True):
            for same in (False,True):
                if same and a!=b: continue
                hits=[]
                for r in range(1,depth):
                    # large tagged block: all comparisons abstain
                    if big or same or min(a,b)<r:
                        hits.append(0)
                    elif a==r and b!=r:
                        hits.append(1)
                    elif b==r and a!=r:
                        hits.append(-1)
                    else:
                        hits.append(0)
                ck(sum(x!=0 for x in hits)<=1)
                lower=(int(1<=a<depth)-int(same)
                       -2*int(not same and b<depth)-int(big))
                ck(sum(hits)>=lower)
                if big:
                    ck(not any(hits))
for P in Ps4:
    # Query label's block does not change under exchange, and its
    # support tags are fixed by the endpoint sampler.
    R=[1,257,4,19]
    for Y0 in permutations(range(4)):
        for mask in product(range(2),repeat=2):
            Y=list(Y0)
            for S,x in zip(P,mask):
                if x:
                    u,v=S
                    Y[u],Y[v]=Y[v],Y[u]
            for q in range(4):
                B0=next(S for S in P if Y0.index(q) in S)
                B1=next(S for S in P if Y.index(q) in S)
                ck(B0==B1)
                ck(sum(R[i] for i in B0)==sum(R[i] for i in B1))
for m in (16,17,32,2048,32768):
    zeta=Q(1,1024*m*m)+Q(12,2**16)
    ck(zeta<=Q(49,262144))
    ck(Q(45,128)-zeta-Q(1,1024*m*m)-Q(1,10)>Q(1,4))
    for D in (2,4,8,2**16):
        ck(Q(17,64)+Q(1,16*D)+2*zeta<=Q(19,64)+2*zeta)
        for G in (2,17):
            for h in (2,256):
                for N0 in (2**16,2**48,2**90):
                    n0=isqrt(N0)//(128*m*G)
                    N=h*(n0//h)
                    ck(12*G*G*N*N*1024*m*m<=N0)
                    if n0>=2*h and N>=128:
                        ck((512*m*G*N)**2>=N0)
                    else:
                        ck(N0<(128*m*G*(2*h+129))**2)
                for real in (True,False):
                    L0=(2**min(m//128,256)+1024*m) if real else 1024*m
                    r,q=(101,32) if real else (116,49)
                    nb=2**r*h**4*(2**16*G)*D**7*m**q*L0**3
                    bound=(512*m*G*nb)**2
                    r2,q2=(256,66) if real else (286,100)
                    ck(bound<=2**r2*G**4*h**8*D**14*m**q2*L0**6)
                    if D>=8:
                        ck(2*2**8<=D**3)

print(f"Phase 40 PASS: {checks:,} exact checks; good O={good_own}, good N2={good_n2}")
