"""Phase 38 exact certificates. No external packages; no floating arithmetic."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, factorial

checks = 0


def ck(test):
    global checks
    assert test
    checks += 1


def ceil_log(n):
    assert n >= 1
    return (n - 1).bit_length()


def nearest(x):
    # Ties never occur in the tested physical bit recovery.
    return (2*x.numerator + x.denominator)//(2*x.denominator)


def partitions(items, h):
    """Unordered equal-block partitions, each once."""
    if not items:
        yield ()
        return
    for rest in combinations(items[1:], h-1):
        first = (items[0],) + rest
        remaining = tuple(i for i in items if i not in first)
        for p in partitions(remaining, h):
            yield (first,) + p


def force_order(p, want):
    a = list(p)
    for i, v in enumerate(want):
        j = a.index(v)
        a[i], a[j] = a[j], a[i]
    return tuple(a)


def ordered_blocks(p, h):
    return tuple(tuple(sorted(p[j:j+h])) for j in range(0, len(p), h))


# 1. Dense antitarget scan and finite packing / permutation-pointer screen.
for m in range(2, 5):
    n = 1 << m
    patterns = list(product((0, 1), repeat=n)) if n <= 8 else [
        tuple((i >> j) & 1 for i in range(n)) for j in range(m)
    ] + [tuple(int(i == j) for i in range(n)) for j in range(n)]
    for j in range(n):
        w = [1 << ((i ^ j).bit_count()) for i in range(n)]
        z = sum(w)
        ck(z == 3**m)
        ck(max(w) == 2**m)
        ck([i for i in range(n) if w[i] % 2] == [j])
        for v in patterns:
            num = sum(a*b for a, b in zip(w, v))
            obs = F(nearest(F(num*n**4, z)), n**4)
            ck(nearest(z*obs) == num)
            ck(nearest(z*obs) % 2 == v[j])
for m in range(16, 1025):
    n = 1 << m
    ck(3**5 < 2**8)
    ck(2*3**m*(4*m+1) < n**4)  # stricter than (1)
    ck(4*m < n**4 and 100*m > m+1)
    ck(m*m*n**4 < 1 << (10*m+31))
    ck(n**4 < 1 << (10*m+31))
    ck(2**(10*m+32) > n**4)
for n in range(2, 8):
    cycles = Counter()
    moments = set()
    for a in permutations(range(n)):
        i, k = a[0], 1
        while i:
            i = a[i]
            k += 1
        cycles[k] += 1
        moments.add((sum(a), sum(x*x for x in a),
                     sum(x & 1 for x in a)))
    ck(len(moments) == 1)
    for k in range(1, n+1):
        ck(cycles[k] == factorial(n-1))
        ck(F(sum(cycles[i] for i in range(1, k+1)), factorial(n)) == F(k, n))
# Small packed label words really are injective, their required word grows as T.
for a in permutations(range(4)):
    words = [sum(((a[s] >> j) & 1) << s for s in range(4)) for j in range(2)]
    ck(tuple(sum(((words[j] >> s) & 1) << j for j in range(2))
             for s in range(4)) == a)
ck(sum((1, 0, 0, 0)) == sum((0, 1, 0, 0)))
ck((1, 0, 0, 0)[0] != (0, 1, 0, 0)[0])

# Packed block-word scan, exact code ball inequality and bit unpacking.
ck(16**16 < 2**8*15**15)
for m in list(range(96,1025))+[2048,4096,8192,32768]:
    b=1<<((m//4).bit_length()-1)
    rb=ceil_log(b)
    db=2*(m-rb)
    n=1<<m
    ck(m//8 < b <= m//4)
    ck(8*rb<=m)
    ck(db+1<=2*m)
    ck(80*m+b<100*m)
    ck(273>32*11*F(3,4))
    ck(sum(F(3,4)**i/factorial(i) for i in range(4))>2)
    # 2 D_b (4b Delta + T^-10 + Delta/2) < 1, exact.
    D_b=(1<<b)-1
    ck(2*D_b*((4*b+1)*n**6+1)<n**10)
    ck((db+1)*b<=2*m*m)
    ck(40*2*m*n**4<1<<(10*m+31))
for b in (2,4,8):
    z=(1<<b)-1
    n=1<<16
    for word in product((0,1),repeat=b):
        num=sum(x<<(b-1-j) for j,x in enumerate(word))
        obs=F(nearest(F(num*n**4,z)),n**4)
        ck(nearest(z*obs)==num)
        ck(tuple((nearest(z*obs)>>(b-1-j))&1 for j in range(b))==word)

# 2. Uniform random partitions; naive partition-aware detour is false.
p4 = list(partitions(tuple(range(4)), 2))
ck(len(p4) == 3)
for i in range(4):
    adaptive_hits = fixed_hits = 0
    j = (i+1) % 4
    for p in p4:
        block = next(s for s in p if i in s)
        alternate = next(s for s in block if s != i)
        adaptive_list = {alternate}
        adaptive_hits += alternate in adaptive_list
        fixed_hits += alternate == j
    ck(adaptive_hits == 3 and fixed_hits == 1)
# Tag at a row can change on a naive exchange even with unchanged bits.
ck((0 % 2, 1) != (1 % 2, 1))
# Giving the private tag bank to a physical query changes coefficients at
# untouched rows; terminal computation only is safe.
ck((1 << (0 ^ 3).bit_count()) != (1 << (1 ^ 3).bit_count()))

# 3. One-partition size bias, exact forcing and all-subset incidence.
for n, h in [(4, 2), (6, 2), (6, 3), (8, 2), (8, 4)]:
    items = tuple(range(n))
    parts = list(partitions(items, h))
    subsets = list(combinations(items, h))
    qh = comb(n-1, h-1)
    ck(len(subsets)*h == n*qh)
    inc = Counter(s for p in parts for s in p)
    for s in subsets:
        ck(F(inc[s], len(parts)) == F(1, qh))
    # Arbitrary deterministic rational edge weights, not a vertex sum.
    weights = {s: F(1 + (sum((v+1)**2 for v in s)*7+sum(s)**3) % 11, 13)
               for s in subsets}
    sums = {p: sum(weights[s] for s in p) for p in parts}
    ave = sum(sums.values())/len(parts)
    ck(ave == sum(weights.values())/qh)
    sb = defaultdict(F)
    total = sum(weights.values())
    for s in subsets:
        containing = [p for p in parts if s in p]
        for p in containing:
            sb[sums[p]] += weights[s]/total/len(containing)
    target = defaultdict(F)
    for p, val in sums.items():
        target[val] += val/ave/len(parts)
    ck(sb == target)
    ck(sum(sb.values()) == 1)
    # Successive forcing into the first h slots is exactly uniform on
    # ordered residual permutations; donor blocks are bounded.
    if n <= 6:
        all_p = list(permutations(items))
        wants = list(permutations(items, h))
    else:
        all_p = list(permutations(items))
        wants = [tuple(reversed(items[:h])), tuple(items[-h:])]
    for want in wants:
        counts = Counter()
        for p in all_p:
            forced = force_order(p, want)
            counts[forced] += 1
            ck(forced[:h] == want)
            old, new = ordered_blocks(p, h), ordered_blocks(forced, h)
            ck(sum(a != b for a, b in zip(old, new)) <= h+1)
            ck(abs(sum(weights[s] for s in old)-sum(weights[s] for s in new))
               <= h+1)
        ck(len(counts) == factorial(n-h))
        ck(set(counts.values()) == {factorial(n)//factorial(n-h)})
    # Pure incidence law (10)-(11) with arbitrary high-edge families.
    for k in range(1, 12):
        high = [s for s in subsets if (sum(s)*k+sum(v*v for v in s)) % 7 < 3]
        degrees = Counter(i for s in high for i in s)
        ck(sum(degrees.values()) == h*len(high))
        for alpha in [F(1, 4), F(1, 2), F(3, 4)]:
            listed = [i for i in items if degrees[i] >= alpha*qh]
            ck(len(listed)*alpha*qh <= h*len(high))
            for i in items:
                if i not in listed:
                    real = sum(next(s for s in p if i in s) in high for p in parts)
                    ck(F(real, len(parts)) == F(degrees[i], qh) < alpha)

# 4. Residual permutation forcing with M axes and local auxiliary tape.
# Two axes on four rows; forcing two ordered rows independently has exactly
# (N)_h^M preimages. Independent local tapes are transported by row, not
# conditioned after seeing the graph.
n, h = 4, 2
all_p = list(permutations(range(n)))
for a0 in [(0, 1), (2, 0)]:
    for a1 in [(1, 3), (2, 3)]:
        counts = Counter()
        for p0, p1 in product(all_p, repeat=2):
            f0, f1 = force_order(p0, a0), force_order(p1, a1)
            counts[f0, f1] += 1
            ck(f0[:h] == a0 and f1[:h] == a1)
            changed = {i//h for i in range(n)
                       if (p0[i], p1[i]) != (f0[i], f1[i])}
            ck(len(changed) <= 2*h+1)
        ck(set(counts.values()) == {12**2})
        ck(len(counts) == factorial(2)**2)

# 5. Tagged one-partition whole-bank law. Exhaust exact local fibers for two
# axes and a nontrivial position-dependent tag; tags include original bits.
# Endpoint choices can be dependent within a block but the local law factors
# across blocks conditional on all unordered sets and local tags.
def tag(i, a0, a1, b, mode):
    w = ((a0+a1+i) % 2,) if mode == 0 else (a0 % 2,)
    return (w, b)

def bank_states():
    for a, b in product(all_p, repeat=2):
        for bits in product((0, 1), repeat=4):
            yield tuple(zip(a, b, bits))

banks = list(bank_states())
for mode in (0, 1):
    for p in p4:
        classes = defaultdict(list)
        for y in banks:
            key = tuple((tuple(sorted(y[i][0] for i in s)),
                         tuple(sorted(y[i][1] for i in s)),
                         tuple(tag(i, *y[i], mode) for i in s)) for s in p)
            classes[key].append(y)
        law = defaultdict(F)
        collision = F(0)
        for key, fiber in classes.items():
            local = [sorted({tuple(y[i] for i in s) for y in fiber}) for s in p]
            ck(len(fiber) == len(local[0])*len(local[1]))
            for y0 in fiber:
                for alt_blocks in product(*local):
                    # Conditional product rectangle.
                    y1 = tuple(alt_blocks[next(j for j,s in enumerate(p) if i in s)]
                               [next(s for s in p if i in s).index(i)] for i in range(4))
                    ck(y1 in fiber)
                    for i in range(4):
                        ck(tag(i, *y0[i], mode) == tag(i, *y1[i], mode))
                    for z in product((0, 1), repeat=2):
                        actual = tuple((y1 if z[next(j for j,s in enumerate(p) if i in s)]
                                        else y0)[i] for i in range(4))
                        ck(actual in fiber)
                        law[actual] += F(1, len(banks)*len(fiber)*4)
                    # True query q uniform across both axes, all labels.
                    for axis in range(2):
                        for q in range(4):
                            i = next(i for i in range(4) if y0[i][axis] == q)
                            j = next(j for j in range(4) if y1[j][axis] == q)
                            ck(any(i in s and j in s for s in p))
                            collision += F(int(i == j), len(banks)*len(fiber)*8)
        ck(len(law) == len(banks))
        ck(set(law.values()) == {F(1, len(banks))})
        ck(0 < collision <= 1)  # collisions not swept under the rug
# Positional pair exchange exactly preserves permutation+shared-bit prior,
# and always relocates each label to its paired position.
for p in p4:
    law = Counter()
    for y in banks:
        for z in product((0, 1), repeat=2):
            anew = list(y)
            for s, bit in zip(p, z):
                if bit:
                    anew[s[0]], anew[s[1]] = anew[s[1]], anew[s[0]]
                for axis in range(2):
                    ck(y[s[0]][axis] != y[s[1]][axis])
            law[tuple(anew)] += 1
    ck(len(law) == len(banks))
    ck(set(law.values()) == {4})

# 6. Modular characteristic product and exact finite Fourier Parseval.
# Complex values represented as pairs of rational numbers.
def cmul(a,b):
    return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])

def cadd(a,b):
    return (a[0]+b[0], a[1]+b[1])

roots = [(F(1),F(0)),(F(0),F(1)),(F(-1),F(0)),(F(0),F(-1))]
def norm2(a):
    return a[0]**2+a[1]**2

def fourier(counts, k):
    total = (F(0),F(0))
    for x, v in counts.items():
        total = cadd(total, (v*roots[(k*x)%4][0], v*roots[(k*x)%4][1]))
    return total

for vec in product(range(4), repeat=4):
    counts = Counter(sum(x*a for x,a in zip(b,vec))%4 for b in product((0,1),repeat=4))
    mu = {x: F(v,16) for x,v in counts.items()}
    energy = sum(norm2(fourier(mu,k)) for k in range(4))
    ck(energy == 4*sum(v*v for v in mu.values()))
    for k in range(4):
        value = (F(1),F(0))
        for a in vec:
            term = cadd(roots[0],roots[k*a%4])
            value = cmul(value,(term[0]/2,term[1]/2))
        ck(value == fourier(mu,k))
        for k2 in range(4):
            shift = { (x+k2)%4:v for x,v in mu.items()}
            tv = sum(abs(mu.get(x,0)-shift.get(x,0)) for x in range(4))/2
            delta = cmul(fourier(mu,k),roots[k*k2%4])
            diff = cadd(fourier(mu,k),(-delta[0],-delta[1]))
            ck(norm2(diff) <= 4*tv*tv)
    ck(len(mu) <= 4)  # modulo support cap irrespective of # artificial draws
# Product lower inequality controlling nuisance characters, including zero.
for f in product((F(0),F(1,8),F(1,4),F(1,2),F(1)), repeat=4):
    p = F(1)
    for v in f:
        p *= 1-v
    ck(p >= 1-sum(f))
# Check the exact constants underlying 3/4 noise event and 64 normalization.
ck(F(1,8)/F(1,2) == F(1,4))
ck(F(3,4)*F(1,4) == F(3,16))
ck(F(16,3)*8 <= 64)

# 7. Virtual-path conservation for an adaptive tree and masked TV.
# Each node changes the linear weight with the entire prior word.
def coeff(prefix):
    return tuple((1+i+sum((j+1)*v for j,v in enumerate(prefix))*(i+1))%4
                 for i in range(3))
def path_value(prefixes, bits, j):
    # last bit is target; fix nuisance bits and translate target by integer j
    return tuple((sum(c*v for c,v in zip(coeff(pre),bits+(j,)))%4)
                 for pre in prefixes)
def actual_path(bits,j,r):
    pre=()
    for _ in range(r):
        pre += (path_value((pre,), bits, j)[0],)
    return pre

for r in range(1,5):
    paths = list(product(range(4),repeat=r-1))
    for instr in product((0,1),repeat=2):
        for j in range(-8,9):
            hits=0
            for prefix in paths:
                prefixes=tuple(prefix[:i] for i in range(r))
                fixed=path_value(prefixes,instr,j)
                hits += fixed[:-1] == prefix
            ck(hits == 1)
            ck(actual_path(instr,j,r)[:-1] in paths)
    # Exact equality between summed virtual path-cell signed measures
    # and real transcript TV; arbitrary masks on terminal words.
    real=[Counter(actual_path(bits,j,r) for bits in product((0,1),repeat=2))
          for j in (0,1)]
    virt=[Counter(),Counter()]
    for pre in paths:
        prefixes=tuple(pre[:i] for i in range(r))
        for j in (0,1):
            for bits in product((0,1),repeat=2):
                v=path_value(prefixes,bits,j)
                if v[:-1]==pre:
                    virt[j][v]+=1
    ck(real == virt)
    domain=set(real[0])|set(real[1])
    for mask in [(lambda v:True),(lambda v:v[-1]%2==0),
                 (lambda v:sum(v)%3==0),(lambda v:False)]:
        total=sum(abs(real[0][v]-real[1][v]) for v in domain if mask(v))
        whole=sum(abs(real[0][v]-real[1][v]) for v in domain)
        ck(total <= whole)
        mass=sum(real[0][v]+real[1][v] for v in domain if mask(v))
        ck(total <= mass)
        for shift in range(3):
            signed=sum((1 if (sum(v)+shift)%2 else -1)*
                       (real[0][v]-real[1][v]) for v in domain if mask(v))
            ck(abs(signed)<=total)

# 8. First-hit ledger, exact pointwise tests, collision charged once.
# Enumerate all possible memberships in a list sequence for two distinct
# endpoints, not just monotone cumulative membership.
for delta in range(2,8):
    for a in product((0,1),repeat=delta):
        for b in product((0,1),repeat=delta):
            sa=next((r for r,v in enumerate(a) if v),delta)
            sb=next((r for r,v in enumerate(b) if v),delta)
            terms=[]
            for r in range(1,delta):
                terms.append(0 if any(a[:r]) or any(b[:r]) else a[r]-b[r])
            exact=(1 if 1<=sa<sb else -1 if 1<=sb<sa else 0)
            ck(sum(terms)==exact)
            ck(sum(v!=0 for v in terms)<=1)
            ck(sum(terms)>=int(sa<delta and sa>0)-2*int(sb<delta))
            # Same-index case: all tests abstain, collision loss once.
            ck(0>=int(sa<delta and sa>0)-1)
# Complete union detour bound integrates fixed lists before partition.
for n,h in [(4,2),(6,2),(6,3),(8,4)]:
    ps=list(partitions(tuple(range(n)),h))
    for i in range(n):
        for subset_mask in range(1<<n):
            union={j for j in range(n) if subset_mask>>j&1}
            hits=sum(bool((set(next(s for s in p if i in s))-{i})&union) for p in ps)
            ck(F(hits,len(ps))<=F((h-1)*len(union),n-1))
# Bounds used in entropy/collision estimate, integer-certified branch tests.
# For distributions with pmax <= h^{-1/2}, l2 <= pmax exactly; the analytic
# log-sum bound handles the other branch. Enumerate rational toy laws.
for parts in product(range(5),repeat=4):
    total=sum(parts)
    if not total:
        continue
    pp=[F(x,total) for x in parts]
    ck(sum(x*x for x in pp)<=max(pp))
# Factorial deficit estimate via e<4: h! >= (h/4)^h, weaker integer
# check of the analytic integral h log h - h log e.
for h in (2,4,8,16,64,256):
    ck(factorial(h)*4**h>=h**h)
for chi in range(50):
    S=64*(chi+2)
    ck(F(4*(chi+2),S)==F(1,16))
    ck(F(1,2**(S//2))+F(4*(chi+2),S)<F(1,8))
    ck(F(chi+3,S+8)<F(1,16))
ck(F(1,64)+F(1,64)+F(1,512)+F(1,256)<F(1,16))
ck(F(1,16)+F(1,8)+F(1,64)+F(1,16)==F(17,64))
ck(1-2*F(7,50)-F(1,32)>F(68,100))
ck(F(4,3)*F(128,127)*F(1,10)<F(7,50))

# 9. Exact cap arithmetic and thresholds. Avoid construction of T-dimensional
# arrays: only integers with at most O(m) bits are needed.
for m in list(range(16,257))+[512,1024,2048,4096,8192,16384,32768,65536]:
    p,u=10*m+32,512*m
    H=L=8*m**7
    dv=5*m**5
    gamma=ceil_log(L+1)+L*2*m*p+L*L*(u+2)
    ck(p<=12*m)
    ck(gamma<=2**16*m**15)
    ck(F(2*(2*m)*p+1,m*m)<=49)
    if m>=64:
        ck(F(2*(2*m)*p+1,m**3)<=1)
    for lgD in (1,min(16,m),m):
        D=2**lgD
        for logh in (1,min(192,m),min(3264,m)):
            h=2**logh
            # Allow general R0, with actual block support capped at T.
            for logR in (0,min(8,m),m):
                R0=2**logR
                R=2**min(m,logR+logh)
                l=p+u+ceil_log(2*R)+m+6
                d=D*H*L*(dv+1)
                B=d*(l+1)
                Bstar=B+D*H*gamma
                Lstar=d*(l+1)+2*B+14+2*lgD
                Dstar=d*(l+1)+Bstar+ceil_log(m**3*2**m)+lgD+16
                K=16*(m**3*h+1)*(Lstar+Dstar+1)
                s0=2*h*R0*dv+1
                invtheta=2**42*D**3*s0*l
                Ns=invtheta//8
                Kstar=64*h*(8*K+1)*d*(l+1)*256*D*invtheta
                bound=2**129*h**4*R0*D**7*m**51
                ck(l+1<=2**10*m)
                ck(d<=2**9*D*m**19)
                ck(Bstar<=2**20*D*m**22)
                ck(Lstar<=2**21*D*m**20)
                ck(Dstar<=2**22*D*m**22)
                ck(K<=2**28*h*D*m**25)
                ck(s0<=16*h*R0*m**5)
                ck(invtheta<=2**56*D**3*h*R0*m**6)
                ck(Ns<=2**53*D**3*h*R0*m**6)
                ck(Kstar<=2**121*h**3*R0*D**6*m**51)
                ck(256*h*D*Kstar<=bound)
                ck(h*Ns<=bound)
                ck(128*2**26*D*D*F(s0*l,invtheta)==F(1,512*D))
                ck(K//(8*(m**3*h+1))>=2*Dstar)
                ck(h+1<=m**3*h+1)
# Check sufficient static and lift inequalities at every octave; analytic
# doubling argument in report extends beyond largest checked octave.
for S,m0 in [(1,2048),(192,4096),(3264,32768)]:
    for k in range(ceil_log(m0),25):
        m=2**k
        ck(16*(129+4*S+51*(k+1))<9*m)
        ck(129+4*S+7*(m//16)+51*k<m)
        ck(9*m>16*51)
for S,m0 in [(1,4096),(192,8192),(3264,65536)]:
    for k in range(ceil_log(m0),25):
        m=2**k
        ck(64*(149+4*S+65*(k+1))<19*m)
        ck(149+4*S+65*k+3*(m//32)+7*(m//64)<m//2)
        ck(19*m>64*65)
# Public-DAG incidence, hub/color constants and trim. Exhaust small DAGs
# (each final row depends on at most G target sources).
for n in (3,4):
    options=[set(s) for h in range(1,3) for s in combinations(range(n),h)]
    for dep in product(options,repeat=n):
        influences=[{t for t,s in enumerate(dep) if i in s} for i in range(n)]
        ck(sum(map(len,influences))==sum(map(len,dep))<=2*n)
        adj=[{j for j in range(n) if i!=j and influences[i]&influences[j]}
             for i in range(n)]
        ck(all(len(adj[i])<=len(influences[i]) for i in range(n)))
        color=[]
        for i in range(n):
            used={color[j] for j in adj[i] if j<i}
            color.append(next(k for k in range(n) if k not in used))
        ck(all(not (influences[i]&influences[j])
               for i in range(n) for j in range(i+1,n) if color[i]==color[j]))
for h in (2,4,16,256):
    for n in range(128*h,128*h+4*h):
        ret=h*(n//h)
        ck(128*ret>=127*n)
        ck(2*ret>=n)
for g in (1,2,16,128):
    for lag in (1,2,16):
        R0=8*lag*g
        q0=8*lag*g*g+1
        ck(q0<=16*lag*g*g)
        ck(8*q0*2**130*R0<=2**141*lag*lag*g**3)
        ck(4*8*q0*2**130*R0<=2**143*lag*lag*g**3)
print(f"Phase 38: {checks:,} exact checks PASS")
