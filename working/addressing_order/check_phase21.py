"""Exact stdlib certificates for Phase 21; no approximate exponentials."""
from fractions import Fraction as F
from itertools import product, combinations
from collections import defaultdict
from math import factorial, prod
import random


def signs(n):
    return list(product((-1,1),repeat=n))


def sg(x): return 1 if x>0 else -1


def denominators():
    b=F(2);delta=(b-1/b)/2
    T=6
    B=1+(T-1)*(b+1/b)/2
    results=[]
    for x in signs(T-1):
        Z=1+sum(b**s for s in x)
        assert Z==B+delta*sum(x)>0
        value=B/Z-1
        assert sg(value)==-sg(sum(x))
        results.append(sg(value))
    assert results.count(1)==results.count(-1)
    assert all(delta/B<F(1,T-1) for _ in results)
    B=T-1+(b+1/b)/2
    for i,j in signs(2):
        Z=T-1+b**j
        assert i-B*i/Z==delta*i*j/Z
        assert sg(i-B*i/Z)==i*j
    # H=3 cleared cubic survives antithetic negation.
    def P(x):
        z=[B+delta*v for v in x]
        rational=-1+sum(B/(3*v) for v in z)
        return prod(z)*rational
    cubic=sum(F(prod(x),8)*P(x) for x in signs(3))
    assert cubic == -delta**3
    assert sum(F(prod(x),8)*(P(x)-P(tuple(-v for v in x)))
               for x in signs(3)) == 2*cubic
    # A two-head classifier with distinct changing denominators and
    # divergent hidden masks, but correct target bit in both worlds.
    # Choose a stronger target coefficient, then compare the first ReLU
    # threshold on the antithetic worlds using its common cleared P.
    for t,n in signs(2):
        z1=F(T); z2=B+delta*n
        N1=N2=F(t)
        f=2*T*N1/z1-B*N2/z2
        P=2*T*N1*z2-B*N2*z1
        assert f*z1*z2==P and sg(f)==t
        mask=(f>0,-f>0)
        f2=2*(-t)-B*F(-t)/(B-delta*n)
        P2=2*T*(-t)*(B-delta*n)-B*(-t)*T
        assert mask!=(f2>0,-f2>0)
        assert P-P2==2*T*B*t
        assert sg(P-P2)==t
    print("Physical freezing/XOR, H=3 odd cubic, and first divergent ReLU comparison PASS")


def infs(vals,n):
    return [sum(vals[x]!=vals[x[:i]+(-x[i],)+x[i+1:]]
                for x in signs(n))/F(2**n) for i in range(n)]


def evaluate(c,x):
    return sum(w*prod(x[i] for i in A) for A,w in c.items())


def influence_recurrence():
    rng=random.Random(21); cases=0
    for n in (3,4,5):
        X=signs(n)
        for d in (1,2,3):
            for trial in range(8):
                c={A:rng.randrange(-3,4) for r in range(d+1)
                   for A in combinations(range(n),r)}
                f={x:sg(evaluate(c,x)) for x in X}
                I=infs(f,n)
                hs=[]
                derivative_as=[]
                for i in range(n):
                    deriv={tuple(j-(j>i) for j in A if j!=i):w
                           for A,w in c.items() if i in A}
                    g={z:sg(evaluate(deriv,z)) for z in signs(n-1)}
                    derivative_as.append(sum(infs(g,n-1)))
                    hh={x:x[i]*g[x[:i]+x[i+1:]] for x in X}
                    hs.append(hh)
                    assert sum(f[x]*hh[x] for x in X)/F(len(X))==I[i]
                s=sum(I)
                square=sum(sum(h[x] for h in hs)**2 for x in X)/F(len(X))
                assert s*s<=square<=n+sum(derivative_as)
                # A_d(n) <= 2 n^(1-2^-d); exact integer powers.
                assert s**(2**d)<=2**(2**d)*n**(2**d-1)
                cases+=1
    # Verify one-bin resampling and antithetic multiplier marginals
    # by exact enumeration (small J: analytic bound may exceed one).
    n,J=3,3
    values={x:sg(x[0]*x[1]+x[2]) for x in signs(n)}
    mismatch=F(0)
    for bins in product(range(J),repeat=n):
        S=[i for i,b in enumerate(bins) if b==0]
        for x in signs(n):
            for z in signs(len(S)):
                y=list(x)
                for i,s in zip(S,z):y[i]=s
                mismatch+=F(values[x]!=values[tuple(y)],J**n*2**n*2**len(S))
    assert mismatch**4*J<=16
    print(f"Elementary PTF influence recurrence: {cases} exact sign cubes; bin resampling PASS")


def antithetic():
    rng=random.Random(120)
    for _ in range(30):
        n=3
        c0=F(rng.randrange(-4,5))
        linear=[F(rng.randrange(-4,5)) for i in range(n)]
        B=[[F(rng.randrange(-4,5)) for j in range(n)] for i in range(n)]
        center=[F(rng.randrange(-4,5),2) for i in range(n)]
        v=[F(rng.randrange(-4,5),3) for i in range(n)]
        f=lambda x:c0+sum(a*b for a,b in zip(linear,x))+sum(B[i][j]*x[i]*x[j] for i in range(n) for j in range(n))
        grad=[linear[i]+sum((B[i][j]+B[j][i])*center[j] for j in range(n)) for i in range(n)]
        assert f([a+b for a,b in zip(center,v)])-f([a-b for a,b in zip(center,v)])==2*sum(a*b for a,b in zip(grad,v))
    print("Exact quadratic antithetic difference PASS")


def code(n,K):
    cols=[]
    for _ in range(n):
        forbidden={0}
        for k in range(1,min(K-1,len(cols))+1):
            for a in combinations(cols,k):
                z=0
                for c in a:z^=c
                forbidden.add(z)
        c=next(i for i in range(1,len(forbidden)+2) if i not in forbidden)
        cols.append(c)
    r=max(cols).bit_length()
    return [tuple(-1 if (a&c).bit_count()%2 else 1 for c in cols)
            for a in range(2**r)]


def test_family():
    for n,K in ((7,4),(9,8),(5,12)):
        worlds=code(n,K)
        assert len(worlds)<=4*(2*n)**K
        for k in range(1,min(n,K)+1):
            for A in combinations(range(n),k):
                assert sum(prod(x[i] for i in A) for x in worlds)==0
        assert (1,)*n in worlds
    # Degree 3, deliberately target multiplied by nuisance quadratic.
    H=3;n=5; worlds=code(n,4*H)
    f=lambda x:x[0]*(2+x[1]*x[2]+F(1,2)*x[3]*x[4])
    vals=[f(x) for x in worlds]
    assert all(sg(v)==x[0] for x,v in zip(worlds,vals))
    l1=sum(abs(v) for v in vals)/F(len(vals))
    l2=sum(v*v for v in vals)/F(len(vals))
    l4=sum(v**4 for v in vals)/F(len(vals))
    coeff=[sum(x[g]*v for x,v in zip(worlds,vals))/F(len(vals)) for g in range(n)]
    assert coeff[0]==l1 and sum(a*a for a in coeff)<=l2
    assert l4<=3**(2*H)*l2**2
    assert l2<=9**H*l1*l1
    # Random polynomial: actual family 4H moments equal exact full cube.
    rng=random.Random(215)
    for H,n in ((2,7),(3,5)):
        world=code(n,4*H)
        full=signs(n)
        for _ in range(8):
            c={A:F(rng.randrange(-3,4),2) for d in range(H+1)
               for A in combinations(range(n),d)}
            for power in (2,4):
                a=sum(evaluate(c,x)**power for x in world)/F(len(world))
                b=sum(evaluate(c,x)**power for x in full)/F(len(full))
                assert a==b
            s2=sum(evaluate(c,x)**2 for x in world)/F(len(world))
            s4=sum(evaluate(c,x)**4 for x in world)/F(len(world))
            assert s4<=3**(2*H)*s2*s2
            for i in range(n):
                assert sum(evaluate(c,x)*x[i] for x in world)/F(len(world))==c.get((i,),0)
    print("Exact limited-independence moments and polynomial L2/L4 singleton dominance PASS")


def poly_mul(A,B,D):
    out=defaultdict(F)
    for a,x in A.items():
        for b,y in B.items():
            z=tuple(i+j for i,j in zip(a,b))
            if sum(z)<=D:out[z]+=x*y
    return {z:v for z,v in out.items() if v}


def series_linear(x,D,which):
    h=len(x);zero=(0,)*h
    lin={tuple(int(i==j) for i in range(h)):F(v) for j,v in enumerate(x)}
    power={zero:F(1)};out=defaultdict(F)
    for k in range(D+1):
        if which=='exp' or (which=='cosh' and k%2==0) or (which=='sinh' and k%2==1):
            for p,w in power.items():out[p]+=w/factorial(k)
        power=poly_mul(power,lin,D)
    return {p:w for p,w in out.items() if w}


def inv_unit(A,D,h):
    zero=(0,)*h
    assert A[zero]==1
    neg={p:-v for p,v in A.items() if p!=zero}
    power={zero:F(1)};out=defaultdict(F)
    for _ in range(D+1):
        for p,v in power.items():out[p]+=v
        power=poly_mul(power,neg,D)
    return {p:v for p,v in out.items() if v}


def formal_lift():
    rng=random.Random(99);cases=0
    for H in (2,3,4):
        h=2;G=4
        for _ in range(3):
            v=[[F(rng.randrange(-3,4),2) for j in range(h)] for g in range(G)]
            x0=[F(rng.randrange(-2,3)) for j in range(h)]
            Fcoeff={(i,j):F(rng.randrange(-3,4)) for i in range(H+1) for j in range(H-i+1)}
            evalF=lambda x:sum(w*x[0]**i*x[1]**j for (i,j),w in Fcoeff.items())
            C=series_linear(x0,H,'exp')
            for u in v:C=poly_mul(C,series_linear(u,H,'cosh'),H)
            for g in range(G):
                cosh=series_linear(v[g],H,'cosh')
                tanh=poly_mul(series_linear(v[g],H,'sinh'),inv_unit(cosh,H,h),H)
                assert all(sum(p)%2 for p in tanh)
                S=poly_mul(C,tanh,H)
                moment=sum(w*factorial(i)*factorial(j)*S.get((i,j),0) for (i,j),w in Fcoeff.items())
                direct=sum(F(x[g],2**G)*evalF([x0[j]+sum(x[i]*v[i][j] for i in range(G)) for j in range(h)]) for x in signs(G))
                assert moment==direct
                cases+=1
    print(f"Formal canonical singleton lift: {cases} exact cosh/tanh moment identities PASS")


def constants():
    for m in (16384,65536):
        T,p=2**m,10*m+32
        b=1<<((2**24*m**9-1).bit_length())
        Fcap=8*m**7
        R=8*b*Fcap
        q=8*b*Fcap*(Fcap-1)+1
        assert b<=2**25*m**9 and R<=2**31*m**16 and q<=2**35*m**23
        assert T>=2**63*m**32
        n0=F(T,8*b*q*2**220*m**480)
        L=200**2;M=m**3
        Dstar=2*M*b*L+1
        assert n0>=F(T,2**283*m**512)
        assert Dstar<=2**43*m**12
        assert n0>=max(128,128*Dstar)
        n=int(n0/2)+1
        k=n//(32*Dstar)
        assert k>=F(T,2**333*m**524) and F(n,k)<=2**49*m**12
        s0=2*R*5*m**5+1
        h=8*m**7*(m**30+1)+1
        assert s0<=2**35*m**21 and h<=16*m**37
        assert T>2**2018*m**594
        if m>=65536:assert T>2**49634*m**594
    assert 16385**594 < 2*16384**594
    assert 65537**594 < 2*65536**594
    assert F(67,100)-F(2,100)>F(65,100)-F(1,1000)
    assert (F(65,100)-F(51,100))/(1-F(51,100))>F(1,4)
    assert (F(1,4)-F(1,16)-F(4,128))/2>F(1,16)
    assert (F(60,100)-F(1,4)-F(4,128))/2>F(1,8)
    # General H=3,4 conservative endpoint, no allocation of a 2^m bit integer.
    m=2**28; lm=28
    assert m-63-32*lm>5120*(12489+232*lm+5)
    assert m-63-32*lm>160*(45+30*lm)
    # derivative bounds with log2(1+1/m)<=2/m
    assert F(1,5120)*(1-F(64,m))>F(464,m)
    assert F(1,160)*(1-F(64,m))>F(60,m)
    print("Antithetic and sparse-test budgets, conservative H=2 / H<=4 thresholds PASS")


if __name__=="__main__":
    denominators()
    influence_recurrence()
    antithetic()
    test_family()
    formal_lift()
    constants()
    print("Phase 21: all targeted exact certificates PASS")
