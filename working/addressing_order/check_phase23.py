"""Phase 23 exact certificates (standard library only).

Author: Zijian Zeng
Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
ORCID: 0000-0002-6038-5155
Email: ShawnZengAI@outlook.com
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb, gcd, factorial, prod


def nearest(x):
    x = F(x)
    a = x.numerator // x.denominator
    return a + int(x-a > F(1,2) or (x-a == F(1,2) and a%2))


def distribution(coeff, mod=None):
    law=Counter({0:1})
    for d in coeff:
        nxt=Counter()
        for x,c in law.items():
            nxt[x]+=c
            nxt[(x+d)%mod if mod else x+d]+=c
        law=nxt
    return law


def shift(law,a,mod=None):
    return Counter({(x+a)%mod if mod else x+a:c for x,c in law.items()})


def tv(a,b):
    assert sum(a.values())==sum(b.values())
    return F(sum(abs(a[x]-b[x]) for x in a.keys()|b.keys()),
             2*sum(a.values()))


def carry_windows():
    # Exact deterministic window toy, no enumeration of all payloads needed.
    T,Q=64,16
    low=Q//8
    nuisance=[Q+1]*low+[Q]*(T-1-low)
    assert gcd(*nuisance)==1  # no character annihilating all nuisances
    law=distribution(nuisance)
    assert tv(law,shift(law,Q//2))==1
    assert all(d>=Q>Q//2 for d in nuisance)
    assert (Q*1-(Q+1)*1)==-1  # nuisance columns generate Z^2
    for z,S0 in product((0,1),law):
        S=S0+z*Q//2
        y=F(S,Q)-F(Q-1,2*Q)
        quotient=nearest(y)
        assert quotient==S//Q
        assert (S-Q*quotient>=Q//2)==bool(z)
        assert (2*S)%(2*Q)==2*(S%Q)
    # Uniform nuisance signs near square-root modulus; finite toy TV and error.
    # Larger legal m use the proved Chebyshev inequalities below.
    n,Q=255,128
    offset=Q//4-n//2
    residues=Counter()
    for L in range(n+1):
        residues[(offset+L)%Q]+=comb(n,L)
    shifted=shift(residues,Q//2,Q)
    errors=sum(c for x,c in residues.items() if x>=Q//2)
    errors+=sum(c for x,c in shifted.items() if x<Q//2)
    assert F(errors,2**(n+1))<F(1,16)
    assert tv(residues,shifted)>F(7,8)
    for m in (16,17,96):
        T=1<<m
        Q=1<<((m+1)//2+5)
        assert T%(2*Q)==0 and Q*Q>=1024*T
        assert F(64*T,Q*Q)<=F(1,16)
        assert 2*T*Q+T*T < 2**(10*m+31)
    print("exact deterministic and noisy carry windows, gcd/rounded pair obstructions: PASS")


def rounding_and_real_barrier():
    # Abstract real high-frequency isolability despite a constant rounded word.
    n,L=12,4
    coeff=[F(1,2**(L*(g+1))) for g in range(n)]
    assert sum(coeff)<F(1,4)
    assert nearest(sum(coeff))==nearest(0)==0
    for i in range(n):
        xi=2**(L*(i+1)-1)
        phases=[v*xi for v in coeff]
        assert phases[i]==F(1,2)
        assert all(z.denominator==1 for z in phases[:i])
        assert sum(z*z for z in phases[i+1:])<=F(1,4)*F(1,2**(2*L)-1)
    # Binomial cancellation exact rational analogue of exp(j alpha).
    # In the physical proof b=exp(alpha)>1; binomial identity holds by
    # polynomial identity. Rational b lets all certificates be exact.
    m=16
    T=1<<m
    Delta=F(1,T**4)
    base=1+Delta
    s=sum((-1)**(m-j)*comb(m,j)*base**j for j in range(m+1))
    assert s==(base-1)**m>0
    Z=2*sum(base**j for j in range(m+1))+T-2*(m+1)
    assert Z>=T and s/Z <= F(1,T**(4*m))
    assert nearest(F(1,2)+s/Z)==1 and nearest(F(1,2)-s/Z)==0
    assert max(comb(m,j) for j in range(m+1))<=T
    assert m*Delta<1
    # Polynomial identity checked by multiplying (x-1) independently.
    coeff=[1]
    for _ in range(m):
        out=[0]*(len(coeff)+1)
        for j,c in enumerate(coeff):
            out[j]-=c
            out[j+1]+=c
        coeff=out
    assert coeff==[(-1)**(m-j)*comb(m,j) for j in range(m+1)]
    print("real high-frequency and finite-word superpolynomial boundary cancellation: PASS")


def mod_parseval_and_phase():
    # Root-of-unity orthogonality: sum_{k=0}^{P-1} zeta^{k r}
    # is exactly P if P|r, otherwise zero (geometric series).
    def rootsum(P,r): return P if r%P==0 else 0

    # Algebraic real numbers a+b sqrt(2), enough for all cosines at P=4,8.
    def cos8(k):
        return [(F(1),F(0)),(F(0),F(1,2)),(F(0),F(0)),(F(0),F(-1,2)),
                (F(-1),F(0)),(F(0),F(-1,2)),(F(0),F(0)),(F(0),F(1,2))][k%8]

    def positive(a,b):
        if not b: return a>0
        if not a: return b>0
        if a>0 and b>0: return True
        if a<0 and b<0: return False
        if a>0: return a*a>2*b*b
        return 2*b*b>a*a

    for P in (4,8):
        for coeff in product(range(4),repeat=3):
            mu=distribution(coeff,P)
            N=sum(mu.values())
            mags=[]
            for k in range(P):
                A=B=F(0)
                for x,c in mu.items():
                    for y,d in mu.items():
                        a,b=cos8((8//P)*k*(x-y))
                        A+=c*d*a
                        B+=c*d*b
                mags.append((A/N**2,B/N**2))
            assert sum(a for a,b in mags)==F(P*sum(c*c for c in mu.values()),N*N)
            assert sum(b for a,b in mags)==0
            for target in range(1,P):
                other=shift(mu,target,P)
                delta=tv(mu,other)
                diff={x:mu[x]-other[x] for x in range(P)}
                exact=sum(c*d*rootsum(P,x-y)
                          for x,c in diff.items() for y,d in diff.items())
                assert exact==P*sum(c*c for c in diff.values())
                if delta==0: continue
                # Theorem A: a phase >delta/512 and squared Fourier magnitude
                # >delta^2/(16P). All comparisons exact in Q(sqrt(2)).
                assert any(F(min(k*target%P,(-k*target)%P),P)>delta/512
                           and positive(A-delta**2/(16*P),B)
                           for k,(A,B) in enumerate(mags))
    # Trapezoid Fourier-coefficient L1 bound (exact constants).
    for delta in (F(1),F(1,4),F(1,100),F(1,10**6)):
        tau=delta/512
        J=(1/tau).__ceil__()
        assert tau<=F(1,8)
        assert 256*tau+32+48<=112
        assert (2*J+1)*96*tau*tau+F(8,J)<=236*tau
        assert 236*tau<256*tau==delta/2
        assert 2*(delta/4)+256*tau<2*delta
    print("finite Parseval, algebraic phase witnesses, exact flat-passband constants: PASS")


def sine_rank_and_polynomial_lift():
    # Sine orthogonality in odd cyclic groups: certify the Gram polynomial
    # at a primitive root by exact division by its cyclotomic polynomial.
    def divrem(a,b):
        a=list(a)
        quotient=[0]*max(0,len(a)-len(b)+1)
        while len(a)>=len(b):
            j=len(a)-len(b)
            assert a[-1]%b[-1]==0
            c=a[-1]//b[-1]
            quotient[j]=c
            for k,v in enumerate(b):
                a[j+k]-=c*v
            while a and a[-1]==0:
                a.pop()
        return quotient,a
    phis={}
    for P in (9,17,33):
        for n in range(1,P+1):
            if P%n or n in phis: continue
            pol=[-1]+[0]*(n-1)+[1]
            for k in sorted(phis):
                if n%k==0 and k<n:
                    pol,rem=divrem(pol,phis[k])
                    assert not rem
            phis[n]=pol
        phi=phis[P]
        for a in range(1,(P+1)//2):
            for b in range(1,(P+1)//2):
                exponents=Counter()
                for q in range(P):
                    for k,sgn in ((a-b,1),(b-a,1),(a+b,-1),(-a-b,-1)):
                        exponents[(k*q)%P]+=sgn
                # Sum of each progression is P iff its step is zero mod P;
                # otherwise each element of its cyclic subgroup occurs
                # equally often and their sum at a primitive root is zero.
                val=sum(sgn*(P if k%P==0 else 0)
                        for k,sgn in ((a-b,1),(b-a,1),(a+b,-1),(-a-b,-1)))
                assert val==2*P*int(a==b)
                polynomial=[exponents[j] for j in range(P)]
                polynomial[0]-=val
                while polynomial and polynomial[-1]==0: polynomial.pop()
                _,rem=divrem(polynomial,phi)
                assert not rem
    # Integer-root lift and exact ratio bounds.
    for W in range(1,5):
        def poly(x):
            return prod(x-k for k in range(-W,W+1))
        def dist(x):
            return abs(x-nearest(x))
        tau=F(1,2048)
        for target in (F(1,2048), F(1,2), F(-W)+F(1,8)):
            assert dist(target)>=tau and abs(poly(target))>=tau*F(1,2**(2*W))
            for num in range(-16*W,16*W+1):
                z=F(num,16)
                assert abs(poly(z))<=dist(z)*(2*W)**(2*W)
                assert abs(poly(z)/poly(target))<=(4*W)**(2*W)*dist(z)/tau
        # Coefficients and direct multilinear tensor evaluation of F_W(a.u).
        cs=[1]
        for root in range(-W,W+1):
            out=[0]*(len(cs)+1)
            for j,c in enumerate(cs):
                out[j]-=root*c
                out[j+1]+=c
            cs=out
        assert cs[0]==0 and len(cs)==2*W+2
        a=(F(1,3), F(2,7))
        u=(F(3,2), F(-4,5))
        dot=sum(x*y for x,y in zip(a,u))
        total=sum(cs[j]*sum(prod(a[i]*u[i] for i in inds)
                           for inds in product((0,1),repeat=j))
                  for j in range(1,len(cs)))
        assert total==poly(dot)
    # Common carrier random-retention constants, no numerical entropy test.
    for L in (0,1,10,200):
        rho=F(1,8*(1+L))
        assert rho*L<=F(1,8)
        assert F(3,4)*rho*F(1,4)>=F(1,64*(1+L))
    print("exact character rank explosion and bounded-wrap tensor lift: PASS")


def modular_allocation():
    # All residue bits may carry: e.g. modulo four high bit of x+y is AND.
    for x,y in product((0,1),repeat=2):
        word=(x+y)%4
        assert word//2==x*y
    for Q in (3,4,6,8,9,12):
        coeff=(1,2,Q//2)
        mu=distribution(coeff,Q)
        for target in range(1,Q):
            delta=tv(mu,shift(mu,target,Q))
            assert 0<=delta<=1
    # Nonzero target residues 6,8 modulo 12 can have zero product modulo 12;
    # the common-prime reduction is essential.
    assert 6%12 and 8%12 and (6*8)%12==0
    for p, exponent, target in ((2,2,6),(3,1,8),(3,2,12)):
        Q=p**exponent*5
        e=0
        while target%p**(e+1)==0:
            e+=1
        assert e<exponent
        assert (target//p**e)%p
        for g in (Q,2*Q,-3*Q):
            assert g%p**e==0 and (g//p**e)%p==0
    # Two possible allocations: different raw query-specific divisibilities,
    # common prime. Tensor product vectors diagonal mod p -> full real rank.
    for p,Q in ((2,12),(3,18),(5,50)):
        raw_a=((p,Q),(2*Q,p))
        raw_b=((Q,p),(p,2*Q))
        # divide each row by p (in these examples Q multiple of p^2)
        A=[[v//p for v in r] for r in raw_a]
        B=[[v//p for v in r] for r in raw_b]
        Y=[A[0][0]*A[1][1],A[0][1]*A[1][0]]
        Z=[B[0][0]*B[1][1],B[0][1]*B[1][0]]
        assert Y[0]%p and Y[1]%p==0
        assert Z[1]%p and Z[0]%p==0
        assert (Y[0]*Z[1]-Y[1]*Z[0])%p
    # Random retention removes at most K0 nonzero nuisance residues with
    # probability >= 15/16 conditional on target retention.
    for K0 in (1,3,8,32,128):
        rho=F(1,16*K0)
        assert (1-rho)**K0>=F(15,16)
    assert F(15,16)*F(42,100)==F(39375,100000)
    assert (F(39375,100000)-F(6,128)-F(1,16))/2>F(1,8)
    # Sharper mask count (replace e by 3 for exact finite checks).
    for Mb in range(1,12):
        for a in range(1,Mb+1):
            assert comb(Mb,a)<=F(3*Mb,a)**a
    # Equal allocation multiplicities for fixed masks across axes.
    nslots=[[1,2],[2,1]]
    counts=[]
    from itertools import permutations
    for j in range(2):
        a,b=nslots[0][j],nslots[1][j]
        alloc=Counter(tuple(sorted(x[:a])) for x in permutations(range(a+b)))
        assert len(alloc)==factorial(a+b)//(factorial(a)*factorial(b))
        assert len(set(alloc.values()))==1
        counts.append(len(alloc))
    assert prod(counts)==9
    print("composite/prime-power residues, integer determinant, thinning and mask count: PASS")


def explicit_constants():
    # m are powers of two; check endpoint exponential inequalities using
    # integer exponents rather than computing impractically long witnesses.
    for m in (2048,4096,8192,16384,32768,65536,2**22):
        lm=m.bit_length()-1
        assert m==1<<lm
        p=10*m+32
        b=1<<((2**24*m**9-1).bit_length())
        assert b<=2**25*m**9 and b.bit_length()-1<=m
        assert b.bit_length()-1+2<=m and p<=11*m
        B0=m**2*(5*m**5)*(2*p+b.bit_length()-1+2)
        assert B0<=115*m**8 and b>=2**16*B0
        Fref=8*m**7
        R=8*b*Fref
        q0=8*b*Fref*(Fref-1)+1
        d=8*m**7*5*m**5
        s0=R*5*m**5
        assert R<=2**31*m**16 and q0<=2**35*m**23
        assert 8*b*q0<=2**63*m**32
        assert d<=2**6*m**12 and s0<=2**35*m**21
        Q=m**4
        K0=Q*Q*(d*((Q-1).bit_length())+4)
        assert (Q-1).bit_length()<=m
        assert K0<=2**7*m**21
        assert 8*b*q0*16*K0<=2**74*m**53
        assert 7+lm+74+53*lm < m  # n0min >= 128 K, K<=m
        assert 25+6+35+74+8==148
        assert 12+21+53+4+1==91
        assert 148+91*lm<m
        assert 2*m*p<=24*m*m
        assert 8*4*24==768
        assert 32*768==24576
        if m>=2048:
            assert 148+768+91*lm<m
        if m>=32768:
            assert 148+24576+91*lm<m
        if m>=65536:
            assert 148+(91+3072)*lm<m and 2*(91+3072)<m
        if m>=2**22:
            assert 148+(91+98304)*lm<m and 2*(91+98304)<m
        # Prime power Q <= T^1/4: count at the exact power bound.
        assert 7+74+45*lm < m//2  # eligible floor
        assert 12+21+45==78
        if m>=4096:
            assert 148+768+78*lm<m//2
        if m>=65536:
            assert 148+24576+78*lm<m//2
        # Bounded wraps W<=4, polynomial degree nine.
        Lstar=d*(p+m+4)+8
        assert Lstar<=2**10*m**13
        Lprime=16**16*Lstar*2048**2
        assert Lprime<=2**96*m**13
        assert 9*s0**9<=2**319*m**189
        assert 9*d**9<=2**58*m**108
        assert 2+97+319+58+4+5+63+7==555
        assert 13+189+108+32==342
        if m>=8192:
            assert 555+400+342*lm+4<m
        if m>=32768:
            assert 555+12304+342*lm+4<m
    print("all modular and wrap-budget explicit endpoint inequalities: PASS")


if __name__=="__main__":
    carry_windows()
    rounding_and_real_barrier()
    mod_parseval_and_phase()
    sine_rank_and_polynomial_lift()
    modular_allocation()
    explicit_constants()
    print("Phase 23: PASS (exact targeted certificates, not proof by enumeration)")
