#!/usr/bin/env python3
"""Phase 35 exact finite certificates.  Standard library only.
Analytical inequalities are proved in the report; tests use rational/integer
certificates for the finite identities, couplings, and stated exponents.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations, product, combinations
from math import factorial

checks = 0


def ok(cond):
    global checks
    assert cond
    checks += 1


def nearest(v):
    v = F(v)
    return (2*v.numerator+v.denominator)//(2*v.denominator)


def tv(A,B):
    sa,sb=sum(A.values()),sum(B.values())
    return sum(abs(F(A[k],sa)-F(B[k],sb)) for k in A.keys()|B.keys())/2


def ham(a,b): return (a^b).bit_count()


# 1. Three genuine dense reads: two selector hops and a mask.
# Tiny T=16,k=1, four masks. L0=4 for finite enumeration.
T,k,D,L0=16,1,2,4
Nmask=D*D
delta=F(1,T**4)
Z2=3**k+T-D
Z3=3**(2*k)+T-Nmask
fixed={(a,j):[Counter(),Counter()] for a,j in product(range(D),range(Nmask))}
adaptive=[Counter(),Counter()]
def word(num,den): return nearest(F(num,den)/delta)
for U in range(D):
    for ptr in product(range(D),repeat=D):
        target=U*D+ptr[U]
        domains=[range(0,L0,2) if j==target else range(L0) for j in range(Nmask)]
        for masks in product(*domains):
            for X in (0,1):
                sm=sum(masks)+X
                first=(word(U*T,T),word(sum(ptr),T),word(sm,T))
                ok(first[0]*delta==U)
                for a in range(D):
                    wp=[2**ham(i,a) for i in range(D)]
                    ok(sum(wp)+T-D==Z2)
                    pn=sum(w*v for w,v in zip(wp,ptr))
                    second=(word(U*T,Z2),word(pn,Z2),word(sm,Z2))
                    pv=nearest(second[1]*delta*Z2)
                    ok(pv==pn and pv%2==ptr[a])
                    for j in range(Nmask):
                        wm=[2**ham(i,j) for i in range(Nmask)]
                        ok(sum(wm)+T-Nmask==Z3)
                        mn=X+sum(w*v for w,v in zip(wm,masks))
                        third=(word(U*T,Z3),word(sum(ptr),Z3),word(mn,Z3))
                        rec=nearest(third[2]*delta*Z3)
                        ok(rec==mn)
                        path=(first,second,third)
                        fixed[(a,j)][X][path]+=1
                        if a==U and j==U*D+(pv%2):
                            ok(rec%2==X)
                            adaptive[X][path]+=1
                        if X==0 and j!=target and masks[j]>0:
                            alt=list(masks); alt[j]-=1
                            ok(sum(alt)+1==sum(masks))
                            # Equal selected/neutral weight identity for actual exp
                            # base as well as ideal powers; arbitrary positive rational bases.
                            for base in (F(3,2), F(2), F(5,2)):
                                ww=[base**ham(i,j) for i in range(Nmask)]
                                ok(1+sum(x*y for x,y in zip(ww,alt))==
                                   sum(x*y for x,y in zip(ww,masks)))
for a,b in fixed.values():
    ok(tv(a,b)<=F(1,Nmask)+(1-F(1,Nmask))/L0)
ok(tv(*adaptive)==1)

# Uniform cycle length, not an efficient inverse lookup.
for N in (4,5,6):
    count=Counter()
    for A in permutations(range(N)):
        i,j=0,1
        while A[i]!=0:
            i=A[i]; j+=1
        count[j]+=1
    ok(set(count.values())=={factorial(N-1)})
    ok(len(count)==N)


# Oracle nonlocality, preserving key pairs alone doesn't preserve actual keys.
A=(0,1,2,3); B=(1,0,2,3)
ok(A[3]==B[3] and (A[0]%2)!=(B[0]%2))
ok(2**ham(3,A[0]%2)!=2**ham(3,B[0]%2))
kp=((0,1),(1,0),(0,2),(2,1))
x0=(0,0,0,0); x1=(1,0,0,0)
ok(tuple(kp[g][x0[g]] for g in range(4))!=tuple(kp[g][x1[g]] for g in range(4)))
# Exact output representative descriptor: distinct raw stats same ratio.
cube=list(product(range(1,5),range(0,5)))
def desc(z):
    y=F(z[1],z[0])
    return min(v for v in cube if F(v[1],v[0])==y)
ok((1,1)!=(2,2) and desc((1,1))==desc((2,2)))
for z in cube:
    ok(F(desc(z)[1],desc(z)[0])==F(z[1],z[0]))
# Catalogue pivot integer-cap certificate (dependent third column).
coeff=[(1,0,1),(0,1,2),(2,-1,0),(-2,2,2)]
th=(F(2,3),F(7,5),F(11,7))
values=[sum(a*b for a,b in zip(row,th)) for row in coeff]
basis=values[:2]
for row,v in zip(coeff,values):
    ok(row[2]==row[0]+2*row[1])
    ok(sum(a*b for a,b in zip(row[:2],basis))==v)
    ok(max(abs(x) for x in row[:2])<=2)


# 2. Virtual shifted path conservation, for arbitrary finite tree.
P=16
nuis=list(product((0,1),repeat=3))
paths=list(product(range(2),range(3),range(2)))
def inc(prefix):
    k=len(prefix)
    a=sum((j+2)*z for j,z in enumerate(prefix))
    # coefficients/offset/target difference for this prefix
    return ((2+a)%P,(1+k+2*a)%P,(3+2*k+a)%P), (5+3*k+a)%P, (1+2*k+3*a)%P

def node(prefix,xs,j):
    a,o,t=inc(prefix)
    return (o+sum(x*v for x,v in zip(xs,a))+j*t)%P

def tuple_path(y,xs,j):
    return tuple(node(y[:r],xs,j) for r in range(4))

def cell(y,z):
    return tuple(z[r]%v for r,v in enumerate((2,3,2)))==y

def elect(xs,j):
    y=()
    for mod in (2,3,2):
        y+=(node(y,xs,j)%mod,)
    return y
for j in range(-2*P,2*P+1):
    for xs in nuis:
        valid=[y for y in paths if cell(y,tuple_path(y,xs,j))]
        ok(valid==[elect(xs,j)])
# TV branch decomposition at real shifts 0,1.
worlds=[Counter(),Counter()]
mus={}
for y in paths:
    mus[y]=Counter(tuple_path(y,xs,0) for xs in nuis)
    for z in (0,1):
        for xs in nuis:
            v=tuple_path(y,xs,z)
            if cell(y,v): worlds[z][(y,v)]+=1
for z in (0,1):
    direct=Counter((elect(xs,z),tuple_path(elect(xs,z),xs,z)) for xs in nuis)
    ok(worlds[z]==direct and sum(direct.values())==len(nuis))
# Signed shift kernel restriction: pays total norm ONCE for all branches.
ker={-2:F(1,8),-1:F(-1,8),0:F(3,4),1:F(3,8),2:F(-1,8)}
diff={j:ker.get(j,F(0))-ker.get(j-1,F(0)) for j in range(-2,4)}
for chosen in (paths,paths[:3],paths[::2]):
    total=F(0)
    for y in chosen:
        conv=defaultdict(F)
        for j,c in diff.items():
            for xs in nuis:
                conv[tuple_path(y,xs,j)]+=c/len(nuis)
        total+=sum(abs(v) for z,v in conv.items() if cell(y,z))
    ok(total<=sum(abs(v) for v in diff.values()))
for D in (4,8,64,1024):
    tau=F(1,2**14*D)
    n=2**14*D
    ok((2*n+1)*96*tau*tau+F(8,n)<256*tau==F(1,64*D))
    ok(F(1,2)*(2*F(1,128*D)+256*tau)==F(1,64*D))


# 3. Ordered block forcing with locally generated auxiliary laws.
# n=4 labels, b=2, two groups. Force ordered pair, preserve uniform
# residual law, regenerate donor aux with its independent tape.
N=4
perms=list(permutations(range(N)))
def force(A,g,u):
    A=list(A)
    for k,w in enumerate(u):
        j=A.index(w); i=2*g+k
        A[i],A[j]=A[j],A[i]
    return tuple(A)
def labels(A,g): return A[2*g:2*g+2]
for g in (0,1):
    for u in permutations(range(N),2):
        out=Counter(force(A,g,u) for A in perms)
        ok(set(out)=={A for A in perms if labels(A,g)==u})
        ok(set(out.values())=={12})
        for A in perms:
            B=force(A,g,u)
            ok(sum(labels(A,h)!=labels(B,h) for h in (0,1))<=3)
# Nonuniform auxiliary from independent 8-point tape. Exact size-biased
# law via target tilt and independently regenerated non-target auxiliary.
def auxprob(A,g):
    return F(sum(labels(A,g))+1,8)
def weight(g,u,a):
    return F((g+u[0]+2*u[1]+a)%5,4)
def energy(A,bits):
    return sum(weight(g,labels(A,g),bits[g]) for g in (0,1))
prior={}
for A in perms:
    for bits in product((0,1),repeat=2):
        pr=F(1,len(perms))
        for g in (0,1):
            p=auxprob(A,g)
            pr*=p if bits[g] else 1-p
        prior[(A,bits)]=pr
ok(sum(prior.values())==1)
lhs=defaultdict(F)
for (A,bits),pr in prior.items():
    lhs[energy(A,bits)]+=pr*energy(A,bits)
rhs=defaultdict(F)
for g in (0,1):
    for u in permutations(range(N),2):
        # auxiliary law conditional on forced local labels only
        p=F(sum(u)+1,8)
        for bit in (0,1):
            tilt=F(1,12)*(p if bit else 1-p)*weight(g,u,bit)
            for A in perms:
                B=force(A,g,u)
                for tape in range(8):
                    oth=int(tape<8*auxprob(B,1-g))
                    bits=(bit,oth) if g==0 else (oth,bit)
                    rhs[energy(B,bits)]+=tilt*F(1,len(perms)*8)
ok(dict(lhs)==dict(rhs))
ok(sum(F(1,factorial(j)) for j in range(5))>F(8,3))
ok(sum(F(1,factorial(j)) for j in range(5))+F(1,96)<3)


# 4. Persistent-tag regrouping through TWO levels; canonical and actual
# distributions distinct variables. Finite exact one-axis illustration.
def pairkeys(A):
    return tuple((a%2,2+(a%2)) for a in A)
def tag(A,x): return (pairkeys(A),x)
def keys(Z): return tuple(k[bit] for k,bit in zip(*Z))
def splice(A,B,block):
    return tuple(B[i] if i in block else A[i] for i in range(len(A)))
part=((0,1),(2,3))
base={(A,x):F(1,24*16) for A in perms for x in product((0,1),repeat=4)}
stage1=defaultdict(F)
sel1=defaultdict(F)
can1=defaultdict(F)
for (A,x),p in base.items():
    Z=tag(A,x)
    alts=[]
    for block in part:
        B=list(A); i,j=block; B[i],B[j]=B[j],B[i]; B=tuple(B)
        peers=[A]+([B] if tag(B,x)==Z else [])
        alts.append(peers)
    for B,C in product(*alts):
        for s,t in product((0,1),repeat=2):
            pr=p/F(4*len(alts[0])*len(alts[1]))
            # local endpoint data for two groups plus actual new orientations
            Y=(A,x,B,C,s,t)
            stage1[Y]+=pr
            can1[(A,Z)]+=pr
            actual=A
            if s: actual=splice(actual,B,part[0])
            if t: actual=splice(actual,C,part[1])
            ok(tag(actual,x)==Z and keys(tag(actual,x))==keys(Z))
            for block in part:
                ok({actual[i] for i in block}=={A[i] for i in block})
            sel1[(actual,x)]+=pr
ok(dict(sel1)==base)
ok(dict(can1)=={(A,tag(A,x)):p for (A,x),p in base.items()})
# Stage 2: sample local OLD experiments from a persistent Z fiber
# (all four positions in one new block). This state includes prior
# auxiliary endpoint data and prior orientation, not just labels.
fibers=defaultdict(list)
for Y,p in stage1.items():
    fibers[tag(Y[0],Y[1])].append((Y,p))
sel2=defaultdict(F)
can2=defaultdict(F)
c2=F(0)
# Avoid enumerating pairs of entire archives more than needed; exact
# distribution via independent conditional sampling within each fiber.
for Z,pop in fibers.items():
    total=sum(p for Y,p in pop)
    for Y,p in pop:
        can2[(Y[0],Z)]+=p
        for V,q in pop:
            pr=p*q/total
            ok(tag(V[0],V[1])==Z)
            sel2[Y]+=pr/2
            sel2[V]+=pr/2
            # Old-group inverse placement collision, before new orientation.
            c2+=pr*F(sum(Y[0].index(u)//2==V[0].index(u)//2 for u in range(4)),4)
ok(dict(sel2)==dict(stage1))
ok(dict(can2)==dict(can1))
# Positional full block swap with fixed mapping between slots:
for A in perms:
    B=A[2:]+A[:2]
    ok(all(A.index(u)//2 != B.index(u)//2 for u in range(4)))
# Independent-partition detour exactly (h-1)/(n-1) on arbitrary lists.
parts=[((0,j),tuple(i for i in range(4) if i not in (0,j))) for j in range(1,4)]
for i in range(4):
    for mask in range(16):
        L={j for j in range(4) if (mask>>j)&1}
        hit=sum(bool((set(next(g for g in p if i in g))-{i})&L) for p in parts)
        ok(F(hit,3)==F(len(L-{i}),3))
# New orientation analytic advantage on distinct endpoints with a terminal list.
for x,y in permutations(range(4),2):
    for mask in range(16):
        L={j for j in range(4) if mask>>j&1}
        for z in (0,1):
            a,b=(x,y) if z==0 else (y,x)
            succ=F(1,2)+F(int(a in L)-int(b in L),2)
            ok(2*succ-1==int(a in L)-int(b in L))


# 5. Exact entropy ledger by integer products, no floating logarithms.
# Here underlying reference (A,Z) is uniform over 384 labeled events.
events=[(A,tag(A,x)) for A,x in base]
n=len(events)
def Hproduct(x,y):
    """2^(n H(Y|X)), exact Fraction for equiprobable events."""
    cx=Counter(x); cxy=Counter(zip(x,y))
    num=1; den=1
    for c in cx.values(): num*=c**c
    for c in cxy.values(): den*=c**c
    return F(num,den)
Z=[z for a,z in events]
G0=[tuple(a.index(u) for u in range(4)) for a,z in events]
G1=[tuple(i//2 for i in g) for g in G0]
G2=[(0,)*4 for _ in events]
J01=Hproduct(list(zip(G1,Z)),G0)
J12=Hproduct(list(zip(G2,Z)),G1)
J02=Hproduct(list(zip(G2,Z)),G0)
ok(J01*J12==J02)
mprod=F(1)
for Gj,Gnext in ((G0,G1),(G1,G2)):
    marg=F(1)
    for q in range(4):
        marg*=Hproduct(list(zip(Gnext,Z)),[g[q]%2 for g in Gj])
    mprod*=marg
    ok(marg>=Hproduct(list(zip(Gnext,Z)),Gj))
# Sum deficits (raised to n*4) at h=2 bounded by joint entropy deficit.
dp=F(2**(2*n*4),1)/mprod
ok(1<=dp<=F(2**(2*n*4),1)/J02)
J0=Hproduct(G2,G0); Zprod=Hproduct([0]*n,Z)
ok(J0==factorial(4)**n)
ok(J02*Zprod>=J0)
# Match level-2 collision computed by actual nested sampling with the
# reference conditional marginal of label's old-group index.
c_ref=F(0)
for q in range(4):
    fs=defaultdict(Counter)
    for a,z in events:
        fs[z][a.index(q)//2]+=1
    for vals in fs.values():
        n0=sum(vals.values())
        c_ref+=F(sum(c*c for c in vals.values()),n0*n*4)
ok(c2==c_ref)
# Maximum atom bound in (15): h=256,S=8, test integer histograms;
# 2^(N D(P||uniform)) >= 2^(2 cmax) if pmax>=1/16.
h=256
for c in ([1]*256,[1]*16,[1]*8,[32]+[1]*255,[16,1,1],[10,9,8,7],[64]*4,
          [9]*64+[20],[100,3,2,1], [8]*32):
    N=sum(c); cmax=max(c)
    ok(sum(F(v,N)**2 for v in c)<=F(cmax,N))
    if 16*cmax>=N:
        dprod=F(h**N,N**N)
        for v in c: dprod*=v**v
        ok(dprod>=2**(2*cmax))


# 6. Multi-layer public dependency incidence, exact ancestor sets.
for C,J,lam,Fanin in ((4,3,2,3),(8,2,3,2),(4,4,1,3)):
    T=C*J
    final={}
    for j in range(J):
        current={t:{t} for t in range(j*C,(j+1)*C)}
        for ell in range(lam):
            new={}
            for t in current:
                choices=sorted(s for s in list(final)+list(current) if s<t)
                refs=[t]+choices[-(Fanin-1):]
                new[t]=set().union(*(current[s] if s in current else final[s] for s in refs))
            current=new
        final.update(current)
    for k in range(J):
        lag=J-1-k
        target=set(range(k*C,(k+1)*C)); G=Fanin**(lam*(lag+1))
        for t,ds in final.items():
            ok(len(ds&target)<=G)
            if t<k*C: ok(not ds&target)
        inf={s:{t for t,ds in final.items() if s in ds} for s in target}
        ok(sum(map(len,inf.values()))<=(lag+1)*C*G)
        R=8*(lag+1)*G
        ok(all(sum(bool(inf[s]&inf[z]) for z in target if z!=s)<=R*(G-1)
               for s in target if len(inf[s])<=R))


# 7. Exact cap and nonvacuity exponents.
def clog(x): return (x-1).bit_length()
for m in (128,2048,4096,8192,16384,32768,131072,2**20):
    ok(3**5<2**8 and 2*(4*m+1)<2**(2*m//5))
    k=(m-2)//2
    ok(2**(2*k)+2**k+2<=2**m)
    ok(3*k+2<=2*m)
    ok(6*m<10*m+31)
# Check cap envelopes at extremal ranges; symbolic b,R0 factors
# evaluated at 1 and a moderate nontrivial choice.
for m in (2048,4096,8192,32768,131072):
    dk,p=2*m,10*m+32
    H,L,dv,u=8*m**7,8*m**7,5*m**5,512*m
    d=m*H*L*(dv+1); D=2**clog(m)
    l=p+u+(m+1)+3+m+3
    gamma=clog(L+1)+L*dk*p+L*L*(u+2)
    B=max(m*H*dv*p,d*(l+1))
    Bstar=B+m*H*gamma
    Lstar=d*(l+1)+2*B+14+2*clog(D)
    Dstar=d*(l+1)+Bstar+m+3*m.bit_length()+clog(D)+16
    ok(p<=12*m and dk*p<=24*m**2 and D<=2*m)
    ok(l+1<=2**10*m and d<=2**10*m**20 and gamma<=2**17*m**15)
    ok(B<=2**20*m**21 and Bstar<=2**22*m**23)
    ok(Lstar<=2**22*m**21 and Dstar<=2**23*m**23)
    for b,R0 in ((1,1),(32,79)):
        K=16*(m**3*b+1)*(Lstar+Dstar+1)
        s0=2*b*R0*dv+1
        Ns=2**37*D**3*s0*l
        Kl=2**46*D**3*(4*K+1)*d*s0*l*l
        ok(K<=2**30*b*m**26 and s0<=2**4*b*R0*m**5)
        ok(Ns<=2**54*b*R0*m**9 and Kl<=2**118*b*b*R0*m**56)
        ok(b*(128*D*2*Kl+1)<=2**127*2*b**3*R0*m**57)
    d1=H*L*(dv+1)
    Ka=8*(d1*(l+1)+m+3*m.bit_length()+16)
    ok(Ka+1<=2**14*d1*m)
    ok(F(2*dk*p+1,m*m)<=49)
    ok(F(2*dk*p+1,m**3)<=1)
    ok(F(4,3)*F(128,127)*F(1,10)<F(7,50))
    ok(1-2*F(7,50)-F(10,128)>F(16,25))
    ok(F(16,25)>F(1,4)+F(3,4)*F(42,100))
for delta in (3,4,31,256,4096):
    for chi in (0,1,49):
        S=max(8,128*(chi+2),2*clog(128*delta))
        ok(S>=8 and S>=128*(chi+2))
        ok(2**(S//2)>=128*delta)
        ok(F(delta,2**(S//2))+F(4*(chi+2),S)<=F(5,128))
        D=2**clog(delta)
        ok(F(delta-1,32*D)+F(delta-1,128*D)+F(5,128)<=F(10,128))
def static_bounds(m,delta,S,Cb):
    return (130+57*clog(m)+(3*delta-5)*S,
            90+Cb+46*clog(m)+(2*delta-2)*S)
for m,delta,S,Cb in ((2048,3,1,25),(4096,3,384,33),(32768,3,6528,417)):
    ok(max(static_bounds(m,delta,S,Cb))<m)
for m in (2048,4096,8192,32768):
    delta=(m-140-57*clog(m))//3
    ok(delta>=3 and max(static_bounds(m,delta,1,25))<m)
for m in (4096,4097,8192,8193,32768,131072,2**20):
    ok(130+57*clog(m)<F(m,4))
    ok(90+417+46*clog(m)<F(m,2))
    for S0,Cb in ((384,33),(6528,417)):
        Sm=max(S0,2*clog(128*m))
        delta=m//(4*Sm)
        if delta>=3:
            S=max(S0,2*clog(128*delta))
            ok(max(static_bounds(m,delta,S,Cb))<m)
def public_bounds(m,delta,S,Cb):
    return (147+71*clog(m)+(3*delta-5)*S+2,
            107+Cb+60*clog(m)+(2*delta-2)*S+2)
for m,S,Cb in ((4096,1,25),(16384,384,33),(131072,6528,417)):
    ok(max(public_bounds(m,3,S,Cb))<5*m//16)
for m in (8192,8193,16384,32768,131072,2**20):
    ok(147+71*clog(m)+2<F(3*m,16))
    ok(107+417+60*clog(m)+2<F(3*m,16))
    for S0,Cb in ((1,25),(384,33),(6528,417)):
        Sm=1 if S0==1 else max(S0,2*clog(128*m))
        delta=m//(24*Sm)
        if delta>=3:
            S=1 if S0==1 else max(S0,2*clog(128*delta))
            ok(max(public_bounds(m,delta,S,Cb))<5*m//16)
# Ceil-log monotonic margins at jumps: test first jump and doubling slack.
ok(130+57*13<F(4097,4))
ok(90+417+46*13<F(4097,2))
ok(147+71*14+2<F(3*8193,16))
ok(107+417+60*14+2<F(3*8193,16))
ok(4096//4>57 and 8192*3//16>71)
print(f"Phase 35 PASS: {checks:,} exact checks")
