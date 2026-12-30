"""Phase 39 exact finite certificates; Python standard library only."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product, permutations
from math import comb, factorial

checks = 0


def ck(v):
    global checks
    assert v
    checks += 1


def ceil_log(n):
    assert n >= 1
    return (n - 1).bit_length()


def nearest(v, tie="up"):
    v = F(v)
    lo = v.numerator // v.denominator
    rem = v - lo
    if rem < F(1, 2):
        return lo
    if rem > F(1, 2):
        return lo+1
    if tie == "up":
        return lo+1
    if tie == "down":
        return lo
    return lo + (lo & 1)  # ties to even, also for negative words


def dist_half(v):
    v = F(v)
    return abs(v - (v.numerator // v.denominator) - F(1, 2))


def snap(v, eta, tie="up"):
    v = F(v)
    lo = v.numerator // v.denominator
    boundary = F(lo)+F(1, 2)
    return nearest(boundary, tie) if abs(v-boundary)<=eta/8 else nearest(v,tie)


def clipped(v, p):
    return max(0, min(p,v))


# 1. Rank and adaptive cascade obstructions, including both signs of ties.
A = [[F(3,5), F(6,5)], [F(6,5), F(12,5)]]
R = [[nearest(x) for x in row] for row in A]
ck(A[0][0]*A[1][1] == A[0][1]*A[1][0])
ck(R[0][0]*R[1][1] - R[0][1]*R[1][0] == 1)
for l in range(4, 65):
    eta = F(1, 2**l)
    kapp = eta/64
    for x in (0,1):
        y = F(1,2)-kapp+F(x,4)
        ck(nearest(y)==x)
        # An arbitrary second marker uses the rounded first word.
        ck(snap(y,eta)==1)
        ck((nearest(y)!=snap(y,eta))==(x==0))
        ck((0<dist_half(y)<=eta)==(x==0))
    # Reverse sign and tie-down, exact ties unaffected in all conventions.
    ck(snap(F(1,2)+kapp,eta,"down")==0)
    ck(nearest(F(1,2)+kapp,"down")==1)
    for tie in ("up","down","even"):
        for j in range(-4,5):
            b = F(j)+F(1,2)
            for offset in range(-80,81):
                y = b+eta*F(offset,32)
                for err in (-eta/32, F(0), eta/32):
                    real, sur = nearest(y,tie),snap(y+err,eta,tie)
                    ck(abs(F(sur)-y)<=1)
                    ck(real==sur or 0<dist_half(y)<=eta)
                    if offset==0:
                        ck(real==sur)
# A fully specified virtual adaptive toy: off-branch strict cliffs are
# irrelevant if the original path has no mismatch; arbitrary feedback.
def tree_word(x,r,pre,eta):
    # Uses the entire, possibly mismatched, prefix.
    j = (sum((i+1)*int(v) for i,v in enumerate(pre))+r+3*x)%5-2
    b = F(j)+F(1,2)
    return b + eta*F((17*x+11*r+3*sum(pre))%97-48,32)

for tie,eta,depth in product(("up","down","even"),
                              (F(1,256),F(1,4096)),range(2,7)):
    for x in (0,1):
        for es in product((-1,0,1),repeat=depth):
            actual,sim=[],[]
            bad=False
            for r in range(depth):
                y = tree_word(x,r,actual,eta)
                z = tree_word(x,r,sim,eta)
                if actual==sim:
                    ck(y==z)
                actual.append(nearest(y,tie))
                sim.append(snap(z+es[r]*eta/32,eta,tie))
                bad |= 0<dist_half(y)<=eta
                ck(actual==sim or bad)
            f = sum((i+1)*v for i,v in enumerate(actual))&1
            fs = sum((i+1)*v for i,v in enumerate(sim))&1
            ck(f==fs or actual!=sim)
            ck(actual==sim or bad)


# 2. Physical strict-cliff screen. Use rational Taylor enclosure and
# explicit binomial polynomial witnesses on small alphabets; the general
# pigeonhole + nonvanishing argument is analytic, not a float search.
def exp_interval(x, n=12):
    """Exact enclosure for 0<=x<=1/2, geometric majorant of tail."""
    x=F(x)
    assert 0<=x<=F(1,2)
    term=F(1)
    ser=term
    for k in range(1,n+1):
        term*=x/k
        ser+=term
    nxt=term*x/(n+1)
    return ser, ser+nxt/(1-x/(n+2))


ck(sum(F(1,factorial(i)) for i in range(3))+F(2,9)<F(11,4))
ck(F(11,4)**2<8)
for m in (16,18,32,128):
    T=1<<m
    Delta=F(1,T**4)
    for j in range(12):
        low,up=exp_interval(j*Delta)
        ck(1+j*Delta<=low<=up<=2)
        ck(up-1-j*Delta<=(j*Delta)**2 if j else up==1)
        ck(up-1<=2*j*Delta)
    # Exact symbolic coefficients of (b-1)^k, and positive enclosure
    # when b=e^Delta. This realizes the sign-cancellation precursor.
    elo,ehi=exp_interval(Delta)
    for k in range(1,9):
        co=[(-1)**(k-j)*comb(k,j) for j in range(k+1)]
        ck(sum(co)==0)
        b=1+Delta
        ck(sum(c*b**j for j,c in enumerate(co))==Delta**k)
        ck(0<Delta**k<=(elo-1)**k<=(ehi-1)**k<=(2*Delta)**k)
        # Ratio near half with constant cancellation, no payload copy.
        kap=(ehi-1)**k/T
        ck(kap<F(1,T))
# Exponent comparison for general ultracliff pigeonhole witness: check
# log-domain inequalities, not construction of 2^(2^m) integers.
for v in list(range(8,40))+[64,128,256]:
    m=2*v*v
    n=1<<(m//4)
    Lam=1<<(m//16)
    T=1<<m
    p=10*m+32
    ck(2*n+2<T)
    ck(n>Lam+8)
    ck(m+2<=2*m)
    ck(n*T**4<1<<(p-1))
    ck(2*v<1<<(p-1))
    ck(m//4<m*4)
    ck(Lam>m+2)
    # n>8 implies 2n/(2^n-1)<1/2 by induction; certificate at base.
    ck(4*9<2**9-1)
# All heads' physical marker integer recovery at ordinary precision.
for m in list(range(16,257))+[512,1024,2048,4096]:
    T=1<<m
    ck(2*3**m*(4*m+1)<T**4)
    ck(m*m*T**4<1<<(10*m+31))
    ck(100*m>m+1)
for m in range(2,5):
    T=1<<m
    for j in range(T):
        weights=[1<<((j^s).bit_count()) for s in range(T)]
        ck(sum(weights)==3**m)
        ck([i for i,w in enumerate(weights) if w&1]==[j])
        for marker in range(T):
            v=int(marker==1)
            num=weights[marker]*v
            obs=F(nearest(F(T**4*num,3**m)),T**4)
            ck(nearest(obs*3**m)%2==int(j==marker)*v)


# 3. Global denominator locality and moving-denominator mixed difference.
for n in range(3,10):
    for b in (F(3,2),F(2),F(3),F(17,3)):
        p0=list(range(n))
        p1=p0[:]
        p1[1],p1[2]=p1[2],p1[1]
        def weights(p):
            return tuple(b if i==1 and p[i]==1 else F(1) for i in range(n))
        w0,w1=weights(p0),weights(p1)
        ck(p0[0]==p1[0] and w0[0]==w1[0]==1)
        ck(sum(w0)==n-1+b and sum(w1)==n)
        ck(1/sum(w0)!=1/sum(w1))
        c=b-1
        y=lambda x,z: 1/(n+c*(x+z))
        mixed=y(1,1)-y(1,0)-y(0,1)+y(0,0)
        ck(mixed==2*c*c/(n*(n+c)*(n+2*c))>0)
# Same (N,Z) does not determine per-term normalized-weight rounding.
for m in range(2,41):
    T=1<<m
    Q=T**8
    W=T**4
    n1=2*W
    n2=2*W
    ck(n1==n2)
    a=2*nearest(F(Q,7))-nearest(F(2*Q,7))
    if m%3:
        ck(abs(a)==1)
        ck(abs(F(W*a,Q))==F(1,T**4))
    else:
        ck(a==0)
# A weight with fixed local key can change its rounded normalized
# coefficient owing to another payload-dependent key.
ck(nearest(F(4,2))==2)
ck(nearest(F(4,4))==1)


# 4. Surrogate quotient subtraction, rank and orientation locality.
for p in range(2,6):
    B=1<<p
    low=F(1,8)
    high=F(8)
    eta=F(1,64)
    k=6+p+3+5
    scale=1<<k
    choices=(low,F(1,3),F(5,7),F(1),F(17,6),high)
    for a in product(choices,repeat=3):
        c=[nearest(x*scale) for x in a]
        at=[F(j,scale) for j in c]
        Z=sum(a)
        Zt=sum(at)
        ck(Z>=3*low and Zt>0)
        ck(all(abs(x-y)<=F(1,2*scale) for x,y in zip(a,at)))
        for v in product((-B,0,1,B),repeat=3):
            Y=sum(x*y for x,y in zip(a,v))/Z
            Yt=sum(x*y for x,y in zip(at,v))/Zt
            ck(Y-Yt==sum((x-y)*(w-Yt) for x,y,w in zip(a,at,v))/Z)
            ck(abs(Yt)<=B and abs(Y-Yt)<=eta/32)
            for tie in ("up","down","even"):
                ck(nearest(Y,tie)==snap(Yt,eta,tie) or 0<dist_half(Y)<=eta)


def rank(mat):
    rows=[list(map(F,r)) for r in mat]
    nr,nc=len(rows),len(rows[0])
    r=0
    for c in range(nc):
        pivot=next((i for i in range(r,nr) if rows[i][c]),None)
        if pivot is None:
            continue
        rows[r],rows[pivot]=rows[pivot],rows[r]
        v=rows[r][c]
        rows[r]=[x/v for x in rows[r]]
        for i in range(r+1,nr):
            z=rows[i][c]
            rows[i]=[a-z*b for a,b in zip(rows[i],rows[r])]
        r+=1
        if r==nr:
            break
    return r

# Two endpoint key banks, multiple virtual query coefficient maps,
# all arrays linear in 2R*d_v value fields plus denominator offset.
for R0 in (1,2,3):
    dv=2
    basis_rows=[]
    for q in range(7):
        c0=[1+(3*q+2*i*i+q*i)%11 for i in range(R0)]
        c1=[1+(q*q+7*i+q*i)%13 for i in range(R0)]
        offset=sum(c1)-sum(c0)
        basis_rows.append([offset]+[0]*(2*R0*dv))
        for v in range(dv):
            row=[0]*(1+2*R0*dv)
            for i in range(R0):
                row[1+i*dv+v]=-c0[i]
                row[1+R0*dv+i*dv+v]=c1[i]
            basis_rows.append(row)
    for seed in range(20):
        word=[1]+[((seed+7*k)%23)-11 for k in range(2*R0*dv)]
        image=[sum(a*b for a,b in zip(row,word)) for row in basis_rows]
        direct=[]
        for q in range(7):
            c0=[1+(3*q+2*i*i+q*i)%11 for i in range(R0)]
            c1=[1+(q*q+7*i+q*i)%13 for i in range(R0)]
            direct.append(sum(c1)-sum(c0))
            for v in range(dv):
                direct.append(sum(c1[i]*word[1+R0*dv+i*dv+v]-
                                  c0[i]*word[1+i*dv+v] for i in range(R0)))
        ck(image==direct)
    columns=list(map(list,zip(*basis_rows)))
    ck(rank(columns)<=2*R0*dv+1)

# Exact integer augmentation over every payload cube; all row values
# and key coefficients may change by bit, queries after a read depend
# on rounded words. This also checks first-mismatch coupling with actual
# rational normalized sums and a real-to-fine surrogate with varying Z.
for seed in range(32):
    n=4
    for bits in product((0,1),repeat=n):
        actual,sim=[],[]
        eta=F(1,64)
        scale=1<<16
        event=False
        for r in range(4):
            q=sum((i+1)*(w+17) for i,w in enumerate(actual))+seed+r
            qs=sum((i+1)*(w+17) for i,w in enumerate(sim))+seed+r
            def arrays(q):
                a0=[F(2+(q+3*i)%11,3+(q*i)%5) for i in range(n)]
                a1=[F(2+(2*q+5*i)%13,4+(q+i)%7) for i in range(n)]
                v0=[(q*0+seed+i)%7-3 for i in range(n)]
                v1=[(seed+3*i)%7-3 for i in range(n)]
                return (a0,a1,v0,v1)
            def sum_pair(q,fine):
                a0,a1,v0,v1=arrays(q)
                if fine:
                    a0=[nearest(a*scale) for a in a0]
                    a1=[nearest(a*scale) for a in a1]
                z0=sum(a0)
                n0=sum(a*v for a,v in zip(a0,v0))
                z=z0+sum(x*(b-a) for x,a,b in zip(bits,a0,a1))
                num=n0+sum(x*(b*w-a*v) for x,a,b,v,w in zip(bits,a0,a1,v0,v1))
                aa=[(a1 if x else a0)[i] for i,x in enumerate(bits)]
                vv=[(v1 if x else v0)[i] for i,x in enumerate(bits)]
                ck(z==sum(aa) and num==sum(a*v for a,v in zip(aa,vv)))
                return F(num,z)
            y=sum_pair(q,False)
            ysame=sum_pair(q,True)
            zs=sum_pair(qs,True)
            ck(abs(y-ysame)<=eta/32)
            if actual==sim:
                ck(q==qs and ysame==zs)
            actual.append(nearest(y))
            sim.append(snap(zs,eta))
            event |= 0<dist_half(y)<=eta
            ck(actual==sim or event)


# 5. Post-normalization denominator-face catalogue on rational factors.
for keys in [(F(1),F(2),F(3)), (F(1,3),F(7,5),F(11,2))]:
    for f in range(1,6):
        Q=1<<f
        cuts=sorted({a*Q/(F(j)+F(1,2)) for a in keys for j in range(Q)})
        ck(len(cuts)<=len(keys)*Q)
        ck(2*len(cuts)+1<=2*len(keys)*Q+1)
        for tie in ("up","down","even"):
            def cvec(z):
                return tuple(clipped(nearest(a*Q/z,tie),Q) for a in keys)
            for i,c in enumerate(cuts):
                # Every point face is encoded separately.
                ck(cvec(c)==tuple(clipped(nearest(a*Q/c,tie),Q) for a in keys))
                if i+1<len(cuts):
                    e=cuts[i+1]
                    ck(cvec((3*c+e)/4)==cvec((c+3*e)/4))
                else:
                    ck(cvec(c+1)==cvec(c+2))
            ck(cvec(cuts[0]/4)==cvec(cuts[0]/2))
            # For each actual key bank, global normalizer is exactly
            # one face; fixed face coefficients are local over payloads.
            for bank in product(keys,repeat=3):
                Z=sum(bank)
                coeff=cvec(Z)
                coeff_map=dict(zip(keys,coeff))
                for val in product((-2,0,3),repeat=3):
                    direct=sum(nearest(a*Q/Z,tie)*v for a,v in zip(bank,val))
                    local=sum(coeff_map[a]*v for a,v in zip(bank,val))
                    ck(direct==local)
# Rational normalized all-value half-grid gap.
for q in range(1,65):
    for num in range(-2*q,2*q+1):
        y=F(num,q)
        d=dist_half(y)
        ck(d==0 or d>=F(1,2*q))


# 6. Genuine irrational subclasses: exact dominance and parity moments.
for g in (1,3,5):
    n=g+3
    tiny=F(1,4096)
    for v in product((-4,0,3),repeat=n):
        yg=F(sum(v[:g]),g)
        y=F(sum(v[:g]))+tiny*sum(v[g:])
        y/=g+tiny*(n-g)
        ck(dist_half(yg)>=F(1,2*g))
        ck(abs(y-yg)<=8*(n-g)*tiny/g<F(1,4*g))
        ck(dist_half(y)>F(1,4*g))
for m in list(range(16,257))+[512,1024,2048,4096,32768,65536]:
    p=10*m+32
    T=1<<m
    ck(8*(1<<p)*T < (1<<(32*m)))
    ck(T//2-1> T//4 and (T//2-1)&1)
    ck(40*m*T**4<1<<(p-1))
    ck(40*m<T and 40*m-1>=32*m)
    # T distinct indices, sum odd; full-rank example's legal grid words.
    ck((T*(T-1)//2+1)%2==1)
    ck(T*T**4<1<<(p-1))
    ck(128*m<T**4)  # 8 sqrt(2m) < T^2
    if m>=512:
        ck(20**2<2*m)  # 5/sqrt(2m)<1/4
        ck(400<2*m*T*T)     # 10/(T sqrt(2m))<1/2
# Small exact Taylor intervals for all words under odd index parity.
# T here is a toy, alpha much smaller than the polynomial bounds.
for n in (4,8):
    ids=list(range(n-1))+[n]
    ck(len(set(ids))==n and sum(ids)&1)
    alpha=F(1,2**20)
    intervals=[exp_interval(alpha*j,5) for j in ids]
    patterns=product((-2,0,1),repeat=n)
    for word in patterns:
        zlo=sum(a for a,b in intervals)
        zhi=sum(b for a,b in intervals)
        # Every relevant half-grid boundary, using exact signed interval sums.
        for a in range(min(word)-1,max(word)+1):
            C=[2*v-2*a-1 for v in word]
            c0=sum(C)
            c1=sum(c*j for c,j in zip(C,ids))
            ck(c1&1)
            lo=sum(c*(s if c>=0 else t) for c,(s,t) in zip(C,intervals))
            hi=sum(c*(t if c>=0 else s) for c,(s,t) in zip(C,intervals))
            ck(lo<=hi)
            if c0:
                ck(lo>F(1,2) or hi<-F(1,2))
            else:
                ck(lo>=alpha/2 or hi<=-alpha/2)
            g=min(abs(lo),abs(hi))/(2*zhi)
            ck(g>=alpha/(8*n))
            ck(zlo>=n and zhi<=2*n)
# Vandermonde certificate for general distinct positive bases.
for n in (3,4,6,8):
    x=[F(100+i,100) for i in range(n)]
    W=[[a**b for a in x] for b in range(1,n+1)]
    ck(rank(W)==n)
    norm=[[v/sum(row) for v in row] for row in W]
    ck(rank(norm)==n)


# 7. All parameter exponents are integer checks. Do NOT instantiate
# 2^Lambda (double-exponential bit strings); charge its bit-length exactly.
for m in list(range(16,129))+[256,512,1024,2048,4096,8192,16384,32768,65536]:
    p=10*m+32
    H=8*m**7
    dv=5*m**5
    M=m**3
    gamma=2*m*p+512*m+2
    ck(p<=12*m and gamma<=2**8*m*m)
    ck(F(2*(2*m)*p+1,m*m)<=49)
    if m>=64:
        ck(F(2*(2*m)*p+1,m**3)<=1)
    for Lam in (1,1024*m,1<<(m//16)):
        L0=Lam+512*m
        k=Lam+p+150*m+5
        u=k+150*m+1
        ck(p+150*m-k==-Lam-5)
        ck(u==Lam+p+300*m+6)
        for lgD,logh,logR in ((1,1,0),(min(16,m),min(192,m),min(8,m)),
                             (m,min(3264,m),m)):
            D,h,R0=1<<lgD,1<<logh,1<<logR
            R=1<<min(m,logh+logR)
            l=p+u+ceil_log(2*R)+m+6
            d=D*H*(dv+1)
            B=d*(l+1)
            Bstar=B+D*H*gamma
            Lstar=d*(l+1)+2*B+14+2*lgD
            Dstar=d*(l+1)+Bstar+m+ceil_log(M)+lgD+16
            K=16*(M*h+1)*(Lstar+Dstar+1)
            s0=2*h*R0*dv+1
            invth=2**42*D**3*s0*l
            Ns=invth//8
            Kstar=64*h*(8*K+1)*d*(l+1)*256*D*invth
            bound=2**93*h**4*R0*D**7*m**32*L0**3
            ck(l+1<=L0)
            ck(d<=2**6*D*m**12)
            ck(Bstar<=2**7*D*m**12*L0)
            ck(Lstar<=2**8*D*m**12*L0)
            ck(Dstar<=2**8*D*m**12*L0)
            ck(K<=2**15*h*D*m**15*L0)
            ck(8*K+1<=2**19*h*D*m**15*L0)
            ck(s0<=16*h*R0*m**5)
            ck(invth<=2**46*D**3*h*R0*m**5*L0)
            ck(Ns<=2**43*D**3*h*R0*m**5*L0)
            ck(Kstar<=2**85*h**3*R0*D**6*m**32*L0**3)
            ck(256*h*D*Kstar<=bound)
            ck(h*Ns<=bound)
            ck(F(128*2**26*D*D*s0*l,invth)==F(1,512*D))
            ck(K//(8*(M*h+1))>=2*Dstar)
            ck(h+1<=M*h+1)
        if Lam==1024*m:
            ck(L0<=2**11*m)
            ck(2**93*L0**3*m**32<=2**126*m**35)
# Strong error form and strict-cliff discrepancy.
ck(F(1,64)+F(1,64)+F(1,512)+F(1,256)<F(1,16))
ck(F(1,16)+F(1,8)+F(1,64)+F(1,16)==F(17,64))
ck((1-F(17,64)-F(1,32))/2==F(45,128))
ck(F(45,128)-F(1,10)==F(161,640)>F(1,4))
ck(F(45,128)-F(7,50)>F(1,5))
ck(F(4,3)*F(128,127)*F(1,10)<F(7,50))
ck(F(3,4)*F(127,128)*F(1,5)>F(1,8))
# Conservative thresholds, checked at each dyadic boundary; analytic
# doubling dominates the respective additive coefficient thereafter.
for S,m0 in [(1,2048),(192,4096),(3264,65536)]:
    for j in range(ceil_log(m0),25):
        m=1<<j
        ck(512*m <= 1<<(m//16))
        ck(8*(96+4*S+32*(j+1))<3*m)
        ck(96+4*S+32*j+10*(m//16)<m)
        ck(3*m>8*32)
for S,m0 in [(1,2048),(192,4096),(3264,32768)]:
    for j in range(ceil_log(m0),25):
        m=1<<j
        ck(16*(126+4*S+35*(j+1))<9*m)
        ck(9*m>16*35)
# Public-copy lift arithmetic (including J=1 half case).
for lag,g in product((1,2,16),(1,2,16,128)):
    R0=8*lag*g
    q0=8*lag*g*g+1
    ck(q0<=16*lag*g*g)
    ck(8*q0*2*2**93*R0<=2**105*lag*lag*g**3)
    ck(4*8*q0*2*2**93*R0<=2**107*lag*lag*g**3)
for h in (2,4,16,256):
    for n in range(128*h,128*h+4*h):
        ret=n//h*h
        ck(128*ret>=127*n and 2*ret>=n)
for S,m0 in [(1,4096),(192,8192),(3264,65536)]:
    for j in range(ceil_log(m0),25):
        m=1<<j
        ck(512*m<=1<<(m//64))
        ck(4*(116+4*S+46*(j+1))<m)
        ck(64*(146+4*S+49*(j+1))<19*m)
        ck(m>4*46 and 19*m>64*49)
print(f"Phase 39: {checks:,} exact checks PASS")
