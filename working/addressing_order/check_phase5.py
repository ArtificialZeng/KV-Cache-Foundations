#!/usr/bin/env python3
"""Lean exact certificates for phase5_report.md.

No numeric softmax approximation or statistical experiment is a proof.
The analytic coupling, arrangement and entropy arguments are in the memo.
"""
from fractions import Fraction as F
from itertools import product, permutations
from math import comb, factorial, isqrt

def nearest(x):
    # Ties to even, as for Python's exact Fraction rounding.
    return round(x)

def check_mixtures():
    cases = 0
    for T in (2, 4, 8):
        for delta in (F(1, 8*(T+1)), F(1, 2**(20*T))):
            assert 0 < delta < F(1,4*(T+1))
            for y in product((0,1), repeat=T):
                S = sum(y)
                for u in range(T):
                    row = [(1-delta)/T + delta*(t==u) for t in range(T)]
                    assert sum(row) == 1 and min(row)>0
                    a = nearest(sum(row[t]*T*y[t] for t in range(T)))
                    b = nearest(sum(row[t]*(T*y[t]+(t<T//2)) for t in range(T)))
                    guess = int(a==T) if a in (0,T) else b-a
                    assert a==S and guess==y[u]
                    cases+=1
    packed=0
    # Uniform answer packing, deliberately small group length to exercise crossings.
    T=4; b=2
    for perm in permutations(range(T)):
        for y in product((0,1), repeat=T):
            vals=[[T*2**(a%b)*y[t] if a//b==j else 0
                   for j in range((T+b-1)//b)] for t,a in enumerate(perm)]
            out=[sum(v[j] for v in vals)//T for j in range((T+b-1)//b)]
            assert all((out[a//b]>>(a%b))&1==y[t] for t,a in enumerate(perm))
            packed+=1
    return cases,packed

def arrangement(B,r):
    return sum(2**j*comb(B,j) for j in range(min(B,r)+1))

def check_arrangement():
    # A rank-one line with six distinct thresholds has all 13 sign cells incl ties.
    th=[F(i,3) for i in range(-3,3)]
    def signs(x): return tuple((x>v)-(x<v) for v in th)
    xs=[th[0]-1]+[z for pair in zip(th,[(a+b)/2 for a,b in zip(th,th[1:])]+[th[-1]+1]) for z in pair]
    assert len(set(map(signs,xs)))==arrangement(6,1)==13
    # Independent arrangements on three coordinates attain the product law.
    assert len(set(product(*[set(map(signs,xs))]*3)))==13**3
    for B in range(1,13):
        for r in range(1,6):
            assert arrangement(B,r)==arrangement(B-1,r)+2*arrangement(B-1,r-1)
            assert arrangement(B,r)<=(1+2*B)**r
    # Generalized Vandermonde with positive rational bases: exact subminors.
    # Actual transcendental case is justified by Rolle induction in text.
    def det(A):
        A=[list(map(F,row)) for row in A]; d=F(1)
        for i in range(len(A)):
            p=next((j for j in range(i,len(A)) if A[j][i]),None)
            if p is None:return F(0)
            if p!=i:A[i],A[p]=A[p],A[i];d=-d
            pivot=A[i][i];d*=pivot
            for j in range(i+1,len(A)):
                c=A[j][i]/pivot
                for k in range(i+1,len(A)):A[j][k]-=c*A[i][k]
                A[j][i]=0
        return d
    from itertools import combinations
    xs=[F(11+i,10) for i in range(4)]
    ts=[1,3,7,9]
    minors=0
    for s in range(1,5):
        for I in combinations(xs,s):
            for J in combinations(ts,s):
                assert det([[x**t for t in J] for x in I])>0
                minors+=1
    return minors

def check_signs():
    # All affine sign functionals on two label bits, two independent replicas.
    signs=[tuple((-1)**((sum(((a>>j)&1)*((v>>j)&1) for j in range(2))+b)%2)
                 for a in range(4)) for v in range(4) for b in range(2)]
    coeff=[F(1,3),F(-2,5),F(7,11)]
    noise=[sum(coeff[t-1]*s[0]*s[t] for t in range(1,4)) for s in signs]
    mean=sum(noise)/len(noise)
    var=sum(z*z for z in noise)/len(noise)
    assert mean==0 and var==sum(c*c for c in coeff)
    joint=[(a+b)/2 for a,b in product(noise,repeat=2)]
    assert sum(joint)==0 and sum(z*z for z in joint)/len(joint)==var/2
    # Equal scores, target mass 1/4, four orthogonal sign replicas cancel
    # every distractor exactly. Toy validation only, not a growing-width result.
    walsh=[[(-1)**((a&h).bit_count()%2) for h in range(4)] for a in range(4)]
    cases=0
    for y in product((-1,1),repeat=4):
        out=[F(sum(y[a]*walsh[a][h] for a in range(4)),4) for h in range(4)]
        for a in range(4):
            assert sum(out[h]*walsh[a][h] for h in range(4))==y[a]
            cases+=1
    return len(joint),cases

def B2(m,M):
    n=2*m//M
    assert n>=3
    h=n//2; T=2**m; lam=196*m
    if n%2:
        return F(T*factorial(2*h),2**(h+1)*factorial(h)*lam**h)**2
    return F(T*T*2**(2*h-3)*factorial(h-1)**2,3*lam**(2*h-1))

def ceil_sqrt(x):
    a=isqrt(x.numerator//x.denominator)
    return a+(a*a*x.denominator<x.numerator)

def reps(m,M,mult=14):
    return max(m,ceil_sqrt(mult*mult*B2(m,M)))

def check_parameters():
    assert 10**10<2**5*9**9  # h2(0.1)<0.5
    assert F(20,96)+F(64,96**2)<F(1,4)
    assert F(20,44)+F(64,44**2)+F(45,2**44)<F(1,2)
    assert 96+1<2**96//20
    # e^(-4m) < 2^(-4m), n>=3.
    m=16
    assert F(4*m,2**(3*m))+F(8,2**(2*m))<F(1,10000)
    # Both terms decrease for every larger m. Score error at m=16
    # (bound on the analytic monotone majorants in (11)).
    em=F(1,2**18); delta=F(1,2**28)
    assert 98*m*(2*em+em*em)+delta*(1+em)/2<F(1,64)
    assert F(16,15)*F(4096,4095)**2<F(9,8)
    assert F(1,10000)+F(9,112)<F(81,1000)
    # Bad-seed score bound with sqrt(n)<=2m; m*delta decreases.
    er=m*delta
    assert 98*m*(1+er)**2+delta*(1+er)/2<100*m
    # Check direction error via a deliberately loose sqrt(n)<=2m.
    assert 8*m*F(1,2**(7*m))+m*delta<em
    assert (2**(m+12))<=2**(10*m)
    for M in range(5,10): assert 2**(M+1)<196*M
    assert F(2**11,196*10)*F(2,3)<1
    assert F(2**12,196*11)<sum(F(2,3)**j/factorial(j) for j in range(4))
    thresholds={5:16,6:16,7:16,8:16,9:18,10:25,11:28}
    bases=0
    for M,m0 in thresholds.items():
        widths=[]
        for m in range(m0,66 if M==11 else m0+M):
            n=2*m//M
            r=reps(m,M)
            assert r*r>=14**2*B2(m,M) and (M*r)**2<2**m
            if r>m: assert (r-1)**2<14**2*B2(m,M)
            # Exact squared recurrence, no floating-point evaluation.
            ratio2=F(2**M*n,196*(m+M))**2*F(m,m+M)**(n-1)
            assert ratio2==B2(m+M,M)/B2(m,M)
            if M!=11 or m>=55: assert ratio2<1
            assert F(m+M,m)**2<2**M
            assert 100*m*2*m<min(2**(9*m+19),2**(10*m)) # largest query in fixed-point range
            widths.append(M*r);bases+=1
        print(f"M={M}: m0={m0}, base widths={widths}")
    assert 8*reps(17,8)==136
    for m in range(33,66):
        r=reps(m,11,80)
        assert r*r>=80**2*B2(m,11) and (13*r)**2<2**m
        bases+=1
    for M in (12,13):
        assert F(M-11,2*M)+F(11,M)*(F(1,10000)+F(9,640))<F(9,100)
    return bases

def check_family_failure():
    # The explicit large-length family-converse criterion (17), not a
    # converse for arbitrary record-local encoders.
    assert F(25,49*12)<F(1,20)
    assert F(1,10000)+F(1,32)+F(64,900)<F(1,6)
    assert F(5,6)*F(7,8)**2/6>F(1,10)
    assert (1+F(1,4096))**2<2
    assert F(199,200)*F(2**12*39,196*21*3*12)>F(21,20)
    def H2(m,M):
        n=2*m//M
        T=2**m
        Bprime=B2(m,M)*(F(3,4) if n%2==0 else 1)
        return F(T-1,T)**2*F(19,20)**2*F(199,200)**(n-3)*Bprime
    assert H2(203,12)>=(128*203)**2
    for m in range(385,397):
        assert H2(m,12)>=(128*m)**2
    # Fourth moment over truly independent binary nuisance payloads.
    v=[F(1,2),F(-2,3),F(4,5),F(7,6)]
    z=[sum(a*b for a,b in zip(v,s)) for s in product((-1,1),repeat=len(v))]
    V=sum(x*x for x in z)/len(z)
    assert V==sum(x*x for x in v)
    assert sum(x**4 for x in z)/len(z)==3*V*V-2*sum(x**4 for x in v)
    # Triple-wise independence of affine bits on distinct label triples,
    # and pairwise independence of differences from a target.
    from itertools import combinations
    words=[tuple((v&a).bit_count()%2^b for a in range(8)) for v in range(8) for b in (0,1)]
    for I in combinations(range(8),3):
        assert len({tuple(w[i] for i in I) for w in words})==8
    return len(z)

if __name__=="__main__":
    cases,packed=check_mixtures()
    minors=check_arrangement()
    joint,walsh=check_signs()
    bases=check_parameters()
    fourth=check_family_failure()
    print(f"PASS: {cases} exact near-rank-one reads; {packed} packed permutation/payload cases")
    print(f"PASS: arrangement cells incl ties; {minors} positive rational Vandermonde minors")
    print(f"PASS: {joint} exact sign-transcript variance cases; {walsh} equal-score signed reads")
    print(f"PASS: {bases} parameter residue bases, finite-word and error inequalities")
    print(f"PASS: family-specific converse constants, {fourth} fourth-moment payload cases")
    print("Analytic claims require the memo's proofs; no claim of an arbitrary-W or growing-M solution.")
