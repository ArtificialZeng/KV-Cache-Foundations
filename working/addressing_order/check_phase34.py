#!/usr/bin/env python3
"""Exact finite certificates for Phase 34. Standard library only.

The real Fourier/entropy estimates are proved in the report; these checks
certify the finite algebra, couplings, partition identities and constants.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import factorial

checks = 0


def ok(x):
    global checks
    assert x
    checks += 1


def rnd(x):
    """Nearest integer, ties up (witnesses avoid ties)."""
    return (2*x.numerator + x.denominator)//(2*x.denominator)


def tv(a, b):
    na, nb = sum(a.values()), sum(b.values())
    return sum(abs(F(a[k], na)-F(b[k], nb)) for k in a.keys() | b.keys())/2


def hamming(i, j):
    return (i ^ j).bit_count()


# 1. Entire first + fixed second observation is weak; adaptive path perfect.
for T in (4, 8):
    N, L = T//2, 4
    Z = 3**(T.bit_length()-2) + T-N
    delta = F(1, T**4)
    laws = [[Counter(), Counter()] for _ in range(N)]
    adaptive = [Counter(), Counter()]
    for U in range(N):
        domains = [range(0, L, 2) if j == U else range(L) for j in range(N)]
        for masks in product(*domains):
            for X in (0, 1):
                first = (U, rnd(F(sum(masks)+X, T)/delta))
                for j in range(N):
                    w = [2**hamming(s, j) for s in range(N)]
                    ok(sum(w)+T-N == Z)
                    numerator = X + sum(a*r for a, r in zip(w, masks))
                    recv = rnd(F(numerator, Z)/delta)
                    rec = rnd(recv*delta*Z)
                    ok(rec == numerator)
                    full = (first, recv)  # marker heads also determined by U,j
                    laws[j][X][full] += 1
                    if j == U:
                        ok(rec % 2 == X)
                        adaptive[X][full] += 1
                    elif masks[j] > 0 and X == 0:
                        changed = list(masks)
                        changed[j] -= 1
                        ok(sum(changed)+1 == sum(masks))
                        # Same cancellation for any positive real base:
                        # at exponent 0 both neutral X and selected mask have weight 1.
                        for base in (F(3, 2), F(2), F(5, 2)):
                            ww = [base**hamming(s,j) for s in range(N)]
                            ok(1+sum(a*r for a,r in zip(ww,changed)) ==
                               sum(a*r for a,r in zip(ww,masks)))
    for a,b in laws:
        ok(tv(a,b) <= F(1,N)+(1-F(1,N))/L)
    ok(tv(*adaptive) == 1)

# Dense antitarget kernel and the tiny finite-word inverse-label packer.
for T in (4, 8, 16):
    m = T.bit_length()-1
    de = F(1,T**4)
    perms = list(permutations(range(T))) if T == 4 else [
        tuple((a*i+b)%T for i in range(T)) for a,b in product((1,3,5), (0,1,2))]
    for pi in perms:
        label_words = []
        for r in range(m):
            raw = [T*de*(2**s)*((pi[s]>>r)&1) for s in range(T)]
            obs = sum(raw)/T
            ok(obs/de == int(obs/de))
            label_words.append(int(obs/de))
        decoded = [sum(((w>>s)&1)<<r for r,w in enumerate(label_words)) for s in range(T)]
        ok(tuple(decoded) == pi)
        bits=[(s*s+pi[s])%2 for s in range(T)]
        for u in range(T):
            j=decoded.index(u)
            w=[2**hamming(s,j) for s in range(T)]
            ok(sum(w)==3**m and max(w)==2**m)
            z=sum(a*b for a,b in zip(w,bits))
            ok(rnd(rnd(F(z,3**m)/de)*de*3**m)%2==bits[j])
        ok(T+m < 10*m+32)
pairs=[(a,b) for a,b in product((0,1),repeat=2) if a+b==1]
ok(F(sum(a*b for a,b in pairs),len(pairs))-F(1,2)**2 == -F(1,4))


# 2. Exact finite-basis catalogue: dependent columns, pivot keys and system.
def solve(A, y):
    n=len(y)
    a=[[F(v) for v in row]+[F(w)] for row,w in zip(A,y)]
    for j in range(n):
        k=next(k for k in range(j,n) if a[k][j])
        a[j],a[k]=a[k],a[j]
        c=a[j][j]
        a[j]=[x/c for x in a[j]]
        for i in range(n):
            if i!=j:
                c=a[i][j]
                a[i]=[x-c*z for x,z in zip(a[i],a[j])]
    return [r[-1] for r in a]

C=[(1,0,1),(0,1,2),(2,1,4),(1,3,7),(1,0,1)]
theta=(F(2,3),F(7,5),F(11,7))
vals=[sum(a*b for a,b in zip(row,theta)) for row in C]
red=[row[:2] for row in C]
th=solve(red[:2], vals[:2])
ok(all(sum(a*b for a,b in zip(r,th))==v for r,v in zip(red,vals)))
for row,v in zip(red,vals):
    possible=[x for x in product(range(-4,5), repeat=2) if sum(a*b for a,b in zip(x,th))==v]
    ok(bool(possible))
    ok(sum(a*b for a,b in zip(min(possible),th))==v)
# Catalogue coefficient encoding (all signs incl endpoints).
for u in range(8):
    ok(2*(2**u)+1 <= 2**(u+2))


# 3. Adaptive branch law and shared first coordinate signed convolution.
P=16
nuis=list(product((0,1),repeat=3))
a=(3,5,7)  # first coordinate contrast
ai=2
brows=((1,7,3),(6,2,5),(4,1,7))
bi=(9,3,8)
def cell(z): return z%3
def shift(z, d, k=1): return tuple((x+k*y)%P for x,y in zip(z,d))
mus=[]
worlds=[Counter(),Counter()]
for y in range(3):
    mu=Counter(((sum(x*t for x,t in zip(xs,a))+1)%P,
                (sum(x*t for x,t in zip(xs,brows[y]))+2)%P) for xs in nuis)
    mus.append(mu)
    for bit in (0,1):
        for z,c in mu.items():
            w=shift(z,(ai,bi[y]),bit)
            if cell(w[0]) == y:
                worlds[bit][(y,w)] += c
for bit in (0,1):
    direct=Counter()
    for xs in nuis:
        A=(1+sum(x*t for x,t in zip(xs,a))+bit*ai)%P
        y=cell(A)
        B=(2+sum(x*t for x,t in zip(xs,brows[y]))+bit*bi[y])%P
        direct[(y,(A,B))]+=1
    ok(worlds[bit]==direct and sum(direct.values())==len(nuis))
restricted=F(0)
for y,mu in enumerate(mus):
    translated=Counter({shift(z,(ai,bi[y])):c for z,c in mu.items()})
    restricted += sum(abs(mu[z]-translated[z]) for z in mu.keys()|translated.keys()
                      if cell(z[0])==y)/F(2*len(nuis))
ok(restricted==tv(*worlds))
for j in range(-2*P,2*P+1):
    ok(sum(sum(c for z,c in mu.items() if cell((z[0]+j*ai)%P)==y)
           for y,mu in enumerate(mus))==len(nuis))
# Arbitrary finite signed test kernel; restriction before summing pays one norm.
k={-2:F(1,8),-1:F(-1,8),0:F(3,4),1:F(3,8),2:F(-1,8)}
diff={j:k.get(j,F(0))-k.get(j-1,F(0)) for j in range(-2,4)}
for subset_mask in range(8):
    total=F(0)
    for y,mu in enumerate(mus):
        if not ((subset_mask>>y)&1):
            continue
        conv=defaultdict(F)
        for j,v in diff.items():
            for z,c in mu.items():
                conv[shift(z,(ai,bi[y]),j)]+=v*F(c,len(nuis))
        total+=sum(abs(c) for z,c in conv.items() if cell(z[0])==y)
    ok(total<=sum(abs(v) for v in diff.values()))
# Three-round virtual path partition, arbitrary off-support parsing.
for j in range(-P,P+1):
    for xs in nuis:
        good=0
        A=(1+sum(x*t for x,t in zip(xs,a))+j*ai)%P
        for y,z in product(range(3),range(4)):
            B=(2+sum(x*t for x,t in zip(xs,brows[y]))+j*bi[y])%P
            good += (cell(A)==y and B%4==z)
        ok(good==1)
# Exact derivative-series constants at tau=2^-14.
tau=F(1,2**14)
N=2**14
ok((2*N+1)*96*tau*tau + F(8,N) < 256*tau == F(1,64))
ok(2*F(1,128)+256*tau == F(1,32))
ok(F(1,2)*(2*F(1,128)+256*tau)==F(1,64))


# Character product and Parseval, exactly in Gaussian rational arithmetic on Z/4.
def cmul(x,y):
    return (x[0]*y[0]-x[1]*y[1],x[0]*y[1]+x[1]*y[0])
def cadd(x,y): return (x[0]+y[0],x[1]+y[1])
roots=[(F(1),F(0)),(F(0),F(1)),(F(-1),F(0)),(F(0),F(-1))]
def norm2(z): return z[0]**2+z[1]**2
for vv in product(range(4),repeat=3):
    law=Counter(sum(x*v for x,v in zip(xs,vv))%4 for xs in nuis)
    total=F(0)
    for freq in range(4):
        actual=(F(0),F(0))
        for z,c in law.items():
            a,b=roots[(freq*z)%4]
            actual=cadd(actual,(a*c/8,b*c/8))
        prod=(F(1),F(0))
        for v in vv:
            a,b=roots[(freq*v)%4]
            prod=cmul(prod,((1+a)/2,b/2))
        ok(actual==prod)
        total+=norm2(actual)
    ok(total==4*sum(F(c,8)**2 for c in law.values()))
    for shiftv in range(4):
        law2=Counter({(z+shiftv)%4:c for z,c in law.items()})
        # |character expectation gap| <= 2 TV; exact squared test
        for freq in range(4):
            z=(F(0),F(0))
            for t in range(4):
                aa,bb=roots[(freq*t)%4]
                c=F(law[t]-law2[t],8)
                z=cadd(z,(aa*c,bb*c))
            ok(norm2(z)<=4*tv(law,law2)**2)


# 4. Unconditional size-biased forcing and local-key mean tower.
N=4
perms=list(permutations(range(N)))
banks=list(product(perms,repeat=2))
def tup(bank,g): return tuple(axis[g] for axis in bank)
def force(bank,g,u):
    out=[]
    for A,x in zip(bank,u):
        A=list(A)
        j=A.index(x)
        A[g],A[j]=A[j],A[g]
        out.append(tuple(A))
    return tuple(out)
def h(g,u): return F((g+2*u[0]+3*u[1])%5,4)
def energy(bank): return sum(h(g,tup(bank,g)) for g in range(N))
lhs=defaultdict(F)
mean=sum(energy(A) for A in banks)/len(banks)
for A in banks:
    lhs[energy(A)] += energy(A)/len(banks)
rhs=defaultdict(F)
for g in range(N):
    for u in product(range(N),repeat=2):
        forced=Counter(force(A,g,u) for A in banks)
        expected={A for A in banks if tup(A,g)==u}
        ok(set(forced)==expected)
        ok(set(forced.values())=={N**2})
        for A in banks:
            B=force(A,g,u)
            ok(sum(tup(A,z)!=tup(B,z) for z in range(N))<=3)
            ok(abs(energy(A)-energy(B))<=3)
        for B,c in forced.items():
            rhs[energy(B)]+=h(g,u)*F(c,N**2*len(banks))
ok(dict(lhs)==dict(rhs))
ok(sum(rhs.values())==mean)
for g in range(N):
    fibers=defaultdict(list)
    for u in product(range(N),repeat=2):
        fibers[(u[0]%2,u[1]%2)].append(h(g,u))
    local_mu={w:sum(v)/len(v) for w,v in fibers.items()}
    ok(sum(local_mu[(u[0]%2,u[1]%2)] for u in product(range(N),repeat=2)) ==
       sum(h(g,u) for u in product(range(N),repeat=2)))
# e>8/3 and e<3 by rational factorial series/tail
ok(sum(F(1,factorial(j)) for j in range(5))>F(8,3))
ok(sum(F(1,factorial(j)) for j in range(5))+F(1,96)<3)


# 5. Pivot projection from a fixed local carrier with many catalogue rows.
# Values at two endpoints and fixed denominator -> rank at most 2dv+1.
coeffs=[(1,0,0),(0,1,0),(0,0,1),(2,-3,5),(7,2,-4),(11,-8,1)]
for vals in product(range(-2,3),repeat=2):
    a=(vals[0],vals[1],1)
    D=[sum(x*y for x,y in zip(a,c)) for c in coeffs]
    ok(D[:3]==list(a))
    ok(all(z==sum(x*y for x,y in zip(D[:3],c)) for z,c in zip(D,coeffs)))
# Exact entropy subadditivity certificate using products of integer powers.
# H(S)-sum I(bit; S) = sum H(bit|S)-H(bits|S), conditional counts.
for vv in product(range(1,4),repeat=3):
    fibers=defaultdict(list)
    for xs in nuis:
        fibers[sum(x*v for x,v in zip(xs,vv))].append(xs)
    for xs in fibers.values():
        N=len(xs)
        numerator=N**(2*N)  # (3-1)N log N
        denominator=1
        for j in range(3):
            counts=Counter(a[j] for a in xs)
            for c in counts.values():
                denominator*=c**c
        ok(numerator>=denominator)


# 6. Payload-dependent pair-key fiber regrouping: exact marginal and detour.
def keypair(g,u):
    return ((u[0]+g)%2, (u[1]+g)%2)  # distinct endpoint keys allowed
def blocktag(A, block):
    return (tuple(tuple(sorted(axis[g] for g in block)) for axis in A),
            tuple(keypair(g,tup(A,g)) for g in block))
partitions=[((0,j),tuple(z for z in range(4) if z not in (0,j))) for j in range(1,4)]
def splice(A, B, block):
    return tuple(tuple(b[g] if g in block else a[g] for g in range(4))
                 for a,b in zip(A,B))
for part in partitions:
    # Enumerate only distinct within-block reorderings (4 at most for M=2,b=2).
    full=defaultdict(F)
    for A in banks:
        alternatives=[]
        for block in part:
            Bs=set()
            for bits in product((0,1),repeat=2):
                B=[list(axis) for axis in A]
                for j,bit in enumerate(bits):
                    if bit:
                        x,y=block
                        B[j][x],B[j][y]=B[j][y],B[j][x]
                B=tuple(tuple(axis) for axis in B)
                if blocktag(B,block)==blocktag(A,block):
                    Bs.add(B)
            ok(A in Bs)
            alternatives.append(list(Bs))
            for B in Bs:
                ok(all(keypair(g,tup(B,g))==keypair(g,tup(A,g)) for g in block))
        for B,C in product(*alternatives):
            for x,y in product((0,1),repeat=2):
                actual=A
                if x: actual=splice(actual,B,part[0])
                if y: actual=splice(actual,C,part[1])
                ok(all(keypair(g,tup(actual,g))==keypair(g,tup(A,g)) for g in range(4)))
                full[actual]+=F(1,len(banks)*len(alternatives[0])*len(alternatives[1])*4)
    ok(set(full)==set(banks))
    ok(set(full.values())=={F(1,len(banks))})
# Conditional on actual bank and q, partner uniform; list may depend on actual W.
for A in banks:
    for i in range(4):
        chosen={i, (tup(A,i)[0]+1)%4}
        detours=0
        for part in partitions:
            block=next(b for b in part if i in b)
            detours+=any(z!=i and z in block for z in chosen)
        ok(F(detours,3)==F(len(chosen-{i}),3))
# True vs alternate list hit exact advantage identity.
for i,j in permutations(range(4),2):
    for mask in range(16):
        L={z for z in range(4) if (mask>>z)&1}
        for x in (0,1):
            true,alt=(i,j) if x==0 else (j,i)
            succ=F(1,2)+F(int(true in L)-int(alt in L),2)
            ok(2*succ-1==int(true in L)-int(alt in L))
# Key-fiber collision upper bound by maximum mass exactly.
for counts in product(range(1,5),repeat=4):
    Pm=[F(c,sum(counts)) for c in counts]
    ok(sum(v*v for v in Pm)<=max(Pm))


# 7. Public copy DAG ancestry/incidence coloring, including late chunk freeze.
for C,J,lam,Fanin in ((4,3,2,3),(8,2,3,2),(4,4,1,3)):
    T=C*J
    roots=[set([t]) for t in range(T)]
    committed={}
    for j in range(J):
        current={t:set(roots[t]) for t in range(j*C,(j+1)*C)}
        for ell in range(lam):
            new={}
            for t in current:
                choices=sorted(s for s in list(committed)+list(current) if s<t)
                refs=[t]+choices[-(Fanin-1):]
                out=set()
                for s in refs:
                    out |= current[s] if s in current else committed[s]
                new[t]=out
            current=new
        committed.update(current)
    for k in range(J):
        lag=J-1-k
        G=Fanin**(lam*(lag+1))
        active=set(range(k*C,(k+1)*C))
        for t,d in committed.items():
            ok(len(d&active)<=G)
            if t<k*C:
                ok(not d&active)
        inf={s:{t for t,d in committed.items() if s in d} for s in active}
        ok(sum(map(len,inf.values()))<=(lag+1)*C*G)
        R=8*(lag+1)*G
        low=[s for s in active if len(inf[s])<=R]
        adj={s:{t for t in low if t!=s and inf[t]&inf[s]} for s in low}
        color={}
        for s in low:
            ok(len(adj[s])<=R*(G-1))
            used={color[t] for t in adj[s] if t in color}
            c=next(c for c in range(len(low)+1) if c not in used)
            color[s]=c
        for s,t in combinations(low,2):
            if color[s]==color[t]:
                ok(not inf[s]&inf[t])


# 8. All conservative finite exponents / monotonicity inequalities.
for m in (128,2048,4096,32768,65536):
    T=2**m
    ok(3**5<2**8)
    ok(2*(4*m+1)<2**(2*m//5))  # (2), stricter integer exponent
    ok(6*m<10*m+31)
for m in (2048,4096,32768,65536):
    p,dk=10*m+32,2*m
    H,L,DV,u=8*m**7,8*m**7,5*m**5,512*m
    d=2*H*L*(DV+1)
    pa=p+u+(m+1)+3  # worst R<=T
    l=pa+m+3
    gamma=L.bit_length()+L*dk*p+L*L*(u+2)
    B=max(H*DV*p,H*L*(DV+1)*(l+1))
    Bstar=B+2*H*gamma
    Lstar=d*(l+1)+2*B+14
    Dstar=d*(l+1)+Bstar+(m+3*m.bit_length())+16
    K=16*(m**3+1)*(Lstar+Dstar+1)
    ok(p<=12*m and dk*p<=24*m*m)
    ok(l+1<=2**10*m)
    ok(d<=2**10*m**19 and gamma<=2**17*m**15)
    ok(B<=2**20*m**20 and Bstar<=2**22*m**22)
    ok(Lstar<=2**22*m**20 and Dstar<=2**23*m**22)
    ok(K<=2**30*m**25)
    # R symbolic upper: evaluate R=1 and R=T (linear in constant factors)
    for R in (1,2**m):
        s0=2*R*DV+1
        ok(s0<=2**4*R*m**5)
        Ns=2**37*s0*l
        Kl=2**46*(4*K+1)*d*s0*l*l
        ok(Ns<=2**51*R*m**6)
        ok(Kl<=2**116*R*m**51)
    Ka=8*(H*L*(DV+1)*(l+1)+m+3*m.bit_length()+16)
    ok(Ka+1<=2**14*H*L*(DV+1)*m)
    ok(F(128,2**14)==F(1,128))
    ok(F(3,5)-F(3,128)>F(1,4)+F(3,4)*F(42,100))
    ok(1-2*F(2,15)-F(1,32)>F(3,5))
ok(128*(48+3)<8192)
ok(153+51*11==714<2048)
ok(16919+51*15==17684<32768)
ok(169+65*12+2<5*4096//16)
ok(16935+65*16+2<5*65536//16)
ok(2048>2*51 and 4096>2*65)  # ln2 > 1/2, monotone margins
ok(128+8192+116+51*15 < 32768)  # more than sufficient locator detour
# Direct exact polynomial thresholds, without floating logarithms.
ok(2**153*2048**51<2**2048)
ok(2**16919*32768**51<2**32768)
ok(2**(169+2)*4096**65<2**(5*4096//16))
ok(2**(16935+2)*65536**65<2**(5*65536//16))
print(f"Phase 34 PASS: {checks:,} exact checks")
