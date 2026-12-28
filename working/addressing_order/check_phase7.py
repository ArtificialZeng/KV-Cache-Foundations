#!/usr/bin/env python3
"""Lean exact arithmetic certificates for phase7_report.md.

The analytic concentration, KL, and asymptotic conclusions are proved in
the memo. Finite tests check identities, small witnesses and all stated
integer/rational constants. No empirical accuracy or float rounding.
"""
from fractions import Fraction as F
from itertools import product, permutations, combinations
from collections import Counter, defaultdict

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def rank(A):
    A=[list(map(F,row)) for row in A]
    if not A:return 0
    m,n=len(A),len(A[0]);i=0
    for j in range(n):
        p=next((k for k in range(i,m) if A[k][j]),None)
        if p is None:continue
        A[i],A[p]=A[p],A[i];v=A[i][j]
        A[i]=[x/v for x in A[i]]
        for k in range(m):
            if k!=i:
                f=A[k][j];A[k]=[x-f*y for x,y in zip(A[k],A[i])]
        i+=1
        if i==m:break
    return i

def inverse(A):
    n=len(A)
    B=[list(map(F,row))+[F(i==j) for j in range(n)] for i,row in enumerate(A)]
    for i in range(n):
        p=next(j for j in range(i,n) if B[j][i]);B[i],B[p]=B[p],B[i]
        v=B[i][i];B[i]=[x/v for x in B[i]]
        for j in range(n):
            if j!=i:
                v=B[j][i];B[j]=[x-v*y for x,y in zip(B[j],B[i])]
    return [r[n:] for r in B]

def check_small_ball():
    cases=0
    # Interval endpoints included: exact finite checks of deliberately
    # equal, uneven, large/small and signed coefficients.
    for coeff in ([1]*8,[F(1,3)]*8,[1,1,-1,2,-3,0,F(1,2),F(2,3)],
                  [1,2,4,8,F(1,32),F(1,32),0,1]):
        for a in map(F,(F(1,4),F(1),F(3,2),F(4))):
            vals=sorted(dot(coeff,z) for z in product((-1,1),repeat=len(coeff)))
            E=sum(min(1,(F(b)/a)**2) for b in coeff)
            for x in set(vals):
                prob=F(sum(x<=v<=x+2*a for v in vals),len(vals))
                assert prob*prob*E<=16
                cases+=1
    assert F(23,24)**2>F(9,10)
    assert F(10,9)*F(8,3)<3
    for h in range(20):
        assert F(2*h+1,2*h+2)**2<=F(h+1,h+2)
    return cases

def check_clearing():
    # Exact positive unnormalized weights; rational arithmetic stands
    # for the algebraic identity for exp(scores), not an exp approximant.
    k=3;d=2;T=4
    for u in range(4):
        for r in range(k):
            theta=F(r-u,3);g=[F(u+1,2),F(r-2,3)]
            w=[[F(1+(u+t+sgn)%5,1+(t+2*sgn)%3) for sgn in (0,1)] for t in range(T)]
            v=[[[F(t+sgn+1,3),F(u-t*sgn,5)] for sgn in (0,1)] for t in range(T)]
            raw=[[w[t][i]*(dot(g,v[t][i])-theta) for i in (0,1)] for t in range(T)]
            for y in product((0,1),repeat=T):
                den=sum(w[t][b] for t,b in enumerate(y))
                out=[sum(w[t][b]*v[t][b][h] for t,b in enumerate(y))/den for h in range(d)]
                c=sum((a+b)/2+(b-a)*F(2*y[t]-1,2) for t,(a,b) in enumerate(raw))
                assert c==den*(dot(g,out)-theta)
    return 4*k*2**T

def check_pair_density():
    T=3;M=2
    inputs=list(product(list(permutations(range(T))),repeat=M))
    marg=Counter();joint=Counter()
    for ps in inputs:
        a=[tuple(p[t] for p in ps) for t in range(T)]
        marg[a[0]]+=1;joint[a[0],a[1]]+=1
    for a,b in product(product(range(T),repeat=M),repeat=2):
        prob=F(joint[a,b],len(inputs))
        ref=F(1,T**(2*M))
        assert prob<=F(T,T-1)**M*ref
        if all(x!=y for x,y in zip(a,b)):assert prob==F(T,T-1)**M*ref
        else:assert prob==0
    # Nonlinear arbitrary bounded local row functions, exact second moment.
    X=[sum(F((t+p[0][t]*p[1][t]+p[1][t])%6,5)
           for t in range(T) if p[0][t]!=0) for p in inputs]
    mu=sum(X)/len(inputs)
    assert sum((x-mu)**2 for x in X)/len(X)<=mu+(F(T,T-1)**M-1)*mu**2
    return len(inputs)

def check_independent_unique():
    T=3;N=2*T
    vals=[]
    for i in range(T):
        for nuisance in product(range(1,N),repeat=T-1):
            a=list(nuisance);a.insert(i,0)
            x=sum(F((t+a[t])%5,4) for t in range(T) if t!=i)
            vals.append(x)
            assert a.count(0)==1
    mu=sum(vals)/len(vals)
    nus=[sum(F((t+a)%5,4) for a in range(1,N))/(N-1) for t in range(T)]
    assert mu==F(T-1,T)*sum(nus)
    assert sum((x-mu)**2 for x in vals)/len(vals)<=mu+1
    assert F(N-1,N)*F(T,T-1)<=2
    return len(vals)

def check_subspace_and_sampling():
    # Five-dimensional local key-pair span for dv=2, with block leverage.
    Q=5;k=2;d=2
    B=[]
    for q,r in product(range(Q),range(k)):
        gp=[F(q+1,2),F(r+1,3)];wp=F(q+2,3);wm=F(2*q+1,4);theta=F(q-r,5)
        tau=F(1+q+r,2)
        B.append([wp*g/(2*tau) for g in gp]+[-wm*g/(2*tau) for g in gp]+[-theta*(wp-wm)/(2*tau)])
    # Produce a basis of the column space.
    basis=[]
    for col in zip(*B):
        if rank(list(zip(*(basis+[col]))))>len(basis):basis.append(col)
    assert len(basis)<=2*d+1
    D=list(zip(*basis));Gram=[[dot(a,b) for b in basis] for a in basis];Ginv=inverse(Gram)
    diag=[dot(v,[dot(row,v) for row in Ginv]) for v in D]
    assert sum(diag)==len(basis)
    cases=0
    for V in product((-1,0,1),repeat=2*d):
        x=[dot(row,V+(1,)) for row in B]
        norm=dot(x,x)
        if not norm:continue
        for q in range(Q):
            assert sum(v*v for v in x[q*k:(q+1)*k])<=norm*sum(diag[q*k:(q+1)*k])
        cases+=1
    assert sum(sum(diag[q*k:(q+1)*k])>=F(1,2) for q in range(Q))<=2*len(basis)
    # Exact forced-membership reference probability = E list size / (rho Q).
    Q=4;rho=F(1,3)
    exp=F(0);ref=F(0)
    for bits in product((0,1),repeat=Q):
        S=[i for i,b in enumerate(bits) if b];L=S[:2]
        prob=rho**sum(bits)*(1-rho)**(Q-sum(bits))
        exp+=prob*len(L)
        ref+=prob*len(L)/(Q*rho)
    assert ref==exp/(Q*rho)
    # Distinct large blocks and small clipped energy can be charged once.
    blocks=[(F(2),F(1,3)),(F(1,4),F(1,5)),(F(3),F(4)),(F(1,2),F(1,7))]
    E=sum(min(1,v*v) for b in blocks for v in b)
    bad=F(0)
    for bits in product((0,1),repeat=Q-1):
        p=rho**sum(bits)*(1-rho)**(Q-1-sum(bits))
        chosen=[blocks[i+1] for i,b in enumerate(bits) if b]
        if any(abs(v)>=1 for b in chosen for v in b) or sum(v*v for b in chosen for v in b if abs(v)<1)>1:
            bad+=p
    assert bad<=rho*E
    return cases

def check_augmented_orbit():
    # Small candidate permutations, common augmented derivative vector
    # up to a row-dependent sign, label-dependent offsets.
    T=3;d=2
    cases=0
    for u in range(T):
        def eta(t,a):return (-1)**(t+a+u)
        def delta(t):return [F(1+t+u,10), F(t-u,7),F(1,20)]
        def off(t,a):return [F(t+a,3),F(t-a,5),F(1+t+a)]
        for pi in permutations(range(T)):
            for x in product((-1,1),repeat=T):
                target=pi.index(u)
                z=[eta(t,a)*x[t] for t,a in enumerate(pi)]
                # Positive last coordinate for both alternatives.
                aug=[tuple(off(t,a)[j]+z[t]*eta(t,a)*delta(t)[j] for j in range(d+1)) for t,a in enumerate(pi)]
                assert all(row[-1]>0 for row in aug)
                summed=[sum(row[j] for row in aug) for j in range(d+1)]
                ideal=[sum(off(t,a)[j] for t,a in enumerate(pi))+sum(x[t]*delta(t)[j] for t in range(T))
                       for j in range(d+1)]
                assert summed==ideal and z[target]*eta(target,u)==x[target]
                cases+=1
    return cases

def check_relu_facets():
    cases=0
    for k in range(1,6):
        relu=lambda x:sum(max(0,y) for y in x)-1
        for mask in product((0,1),repeat=k):
            s=sum(mask)
            if not s:continue
            x=[F(1,s) if b else F(-1) for b in mask]
            eps=F(1,10*k)
            assert relu(x)==0
            assert relu([a+eps*b for a,b in zip(x,mask)])>0
            assert relu([a-eps*b for a,b in zip(x,mask)])<0
            cases+=1
    return cases

def check_constants():
    assert 4**2>2**2+3**2
    assert F(4,5)-F(1,5)>0
    assert (F(4,5)-F(1,5))/(1-F(1,5))==F(3,4)
    assert F(3,4)-F(1,200)-F(1,32)-F(1,32)>F(2,3)
    assert 9>2**3
    assert 384*801<2**19
    assert F(60,32)+F(192,32**2)<3
    assert F(60)+F(192,96)==62
    assert 10**10<2**5*9**9
    assert F(15,16)**2/6>F(7,48)
    assert 2**16>F(65*35,11)*58
    assert F(17,16)**8<2
    assert 12801<2**14 and 1-F(3,32)-F(42,48)==F(1,32)
    assert 1-F(3,32)-F(42,64)==F(1,4)
    # ln 2 > 2/3 using two first terms of its atanh(1/3) series.
    assert 2*(F(1,3)+F(1,81))>F(2,3)
    assert 2**195>(307584*(195**4+1))**4 and F(196,195)**16<2
    table={0:(109,44),1:(131,65),2:(154,87),4:(204,136)}
    for a,(m2,m3) in table.items():
        for b,m,C in [(2,m2,81),(3,m3,22)]:
            assert 2**m-1>=256*m**(a+b)
            assert 2**(m-C)>m**(3*a)*(m**4+1)
            assert F(m+1,m)**(3*a+4)<2 and F(m+1,m)**(a+b)<2
    for m,b in [(17,2),(22,3)]:assert 2**m-1>=256*m**b
    return len(table)*2

if __name__=="__main__":
    print("PASS: exact closed-interval small-ball cases",check_small_ball())
    print("PASS: denominator-clearing and payload-alternation cases",check_clearing())
    print("PASS: permutation-pair density profiles",check_pair_density())
    print("PASS: independent-label conditional unique-query profiles",check_independent_unique())
    print("PASS: key-pair subspace/leverage witnesses",check_subspace_and_sampling())
    print("PASS: augmented orbit couplings",check_augmented_orbit())
    print("PASS: distinct ReLU decision-facet witnesses",check_relu_facets())
    print("PASS: exact finite separation-table bases",check_constants())
    print("Analytic proofs required. General polylog-width ReLU remains open.")
