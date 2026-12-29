#!/usr/bin/env python3
"""Targeted exact witnesses for Phase 12. No floating point, no timing benchmark.

The general theorems are analytic; these rational/integer tests check the
new ratio/conditioning identities, sample support, constants and countermodels.
Base-two rational exponentials in small tests stand for exact log-base-two
scores; they do not approximate natural-exponential network predictions.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product, permutations
from math import comb


def dot(x, y):
    return sum((a*b for a,b in zip(x,y)), F(0))


def mean(xs):
    return sum(xs,F(0))/len(xs)


def variance(xs):
    a=mean(xs)
    return mean([(x-a)**2 for x in xs])


def vadd(x,y):
    return tuple(a+b for a,b in zip(x,y))


def vsub(x,y):
    return tuple(a-b for a,b in zip(x,y))


def scale(a,x):
    return tuple(a*b for b in x)


def steering_and_weak_codes():
    # The greedy ball certificate for all lengths, and the margin calibration.
    assert 17**16 * 16 < 16**16 * 2**8
    for m in (16,17,32,64,1024):
        delta=F(1,2**(9*m))
        assert (1-delta)*10*m-160*m*delta>m
    # Small complete permutations with exact first-read weights, then the
    # exact score gaps (log-base-two units) suffice to certify the sign.
    codes=[(-1,-1,-1,-1),(-1,-1,1,1),(1,1,-1,-1),(1,1,1,1)]
    cases=0
    for pi in permutations(range(4)):
        for u in range(4):
            b=[F(2)**int(4*dot(codes[u],codes[a])) for a in pi]
            w=[x/sum(b) for x in b]
            q2=tuple(4*sum(w[t]*codes[a][j] for t,a in enumerate(pi)) for j in range(4))
            scores=[dot(q2,codes[a]) for a in pi]
            i=pi.index(u)
            assert all(abs(s)<=16 for s in scores)
            assert all(scores[i]-s>2 for t,s in enumerate(scores) if t!=i)
            cases+=1
    c=(1,1,1,1,1,1,1,1); d=(-1,-1,1,1,1,1,1,1)
    h=2; x=scale(F(1,2),vadd(c,d))
    assert dot(x,c)==dot(x,d)==len(c)-h
    assert dot(x,c)**2==F(len(c)-h,len(c))*dot(x,x)*dot(c,c)
    # Exact first normalized signed-replica vector moments; independent signs.
    v=[F(1,2),F(2),F(3,4)]; code=[(1,1),(1,-1),(-1,1)]; r=2
    mags=[]
    for bits in product((-1,1),repeat=len(v)*r):
        coeff=[v[i]*F(sum(bits[i*r:(i+1)*r]),r) for i in range(len(v))]
        e=tuple(sum(coeff[i]*code[i][j] for i in range(len(v))) for j in range(2))
        mags.append(dot(e,e))
    mu=mean(mags)
    assert mu==2*sum(x*x for x in v)/r
    assert mean([x*x for x in mags])<=3*mu**2
    assert F(sum(x>mu/4 for x in mags),len(mags))>=F(3,16)
    print('steering:',cases,'exact score-gap cases; midpoint and signed-replica moments')


def swap_fractional():
    # Fixed independent swap signs, denominator positive, clipped score.
    # Integral of threshold disagreement equals clipped-magnitude change.
    A=F(2); n=3; J=3
    def fn(z):
        num=F(1)+2*z[0]+3*z[1]-4*z[2]
        den=F(7)+z[0]-z[1]+2*z[2]
        assert den>0
        return max(-A,min(A,num/den))
    levels=sorted(set([-A,A]+[fn(z) for z in product((-1,1),repeat=n)]))
    total=F(0); weighted=F(0); count=0
    for z,bins,y in product(product((-1,1),repeat=n),product(range(J),repeat=n),product((-1,1),repeat=n)):
        zp=tuple(y[i] if bins[i]==0 else z[i] for i in range(n))
        x,v=fn(z),fn(zp)
        total+=abs(x-v)
        integral=sum((hi-lo)*int((x>(lo+hi)/2)!=(v>(lo+hi)/2)) for lo,hi in zip(levels,levels[1:]))
        assert integral==abs(x-v)
        weighted+=integral; count+=1
    assert weighted==total and J*(total/count)**2<=(2*A)**2
    # Target-forced bin membership changes conditional expectation by J.
    acc=F(0); forced=F(0); nforced=0; count2=0
    for old,new,b in product((-1,1),(-1,1),range(J)):
        change=abs(A*old-A*(new if b==0 else old))
        acc+=change; count2+=1
        if b==0:
            forced+=change; nforced+=1
    assert acc/count2==A/J and forced/nforced==A
    # Clipping an unseen anchor does not control its smaller key multiple.
    L=F(16); multiplier=A/(2*L)
    assert min(A,L)==min(A,2*L)
    assert multiplier*L==A/2 and multiplier*2*L==A
    print('fractional-linear swaps:',count,'exact coupling atoms; forced-target loss J verified')


def sample_identities():
    # Position-dependent, label-dependent local keys and values on two
    # independent actual permutations, query-specific first queries, arbitrary
    # signed scalar/vector baselines. All finite weights are rational.
    T=3; M=2; n=2; Ps=list(permutations(range(T)))
    queries=list(product(range(M),range(T)))
    marks={}; count=0; negden=0
    for A in product(Ps,repeat=M):
        rows=[(A[0][t],A[1][t]) for t in range(T)]
        keys=[(a[0]-1,t-a[1]) for t,a in enumerate(rows)]
        vals=[(F(t+a[0]-2),F(2*a[1]-t+1)) for t,a in enumerate(rows)]
        for q in queries:
            q1=(q[0]+1,q[1]-1)
            b=[F(2)**int(dot(q1,k)) for k in keys]
            # Query-specific affine W+b encoded as candidate vector.
            cs=[scale(b[t],(vals[t][0]+2*vals[t][1]+q[1],vals[t][1]-vals[t][0]+q[0])) for t in range(T)]
            b0=[F(t+1,2)+F(a[0],3)-F(a[1],5) for t,a in enumerate(rows)]
            c0=[(F(t-q[1],3)+F(a[1],7),F(t+q[0],5)-F(a[0],2)) for t,a in enumerate(rows)]
            base_sum=sum(range(T))
            B0=sum(F(t+1,2) for t in range(T))+F(base_sum,3)-F(base_sum,5)
            C0=(sum(F(t-q[1],3) for t in range(T))+F(base_sum,7),sum(F(t+q[0],5) for t in range(T))-F(base_sum,2))
            assert sum(b0)==B0 and tuple(sum(c[j] for c in c0) for j in range(n))==C0
            Z=sum(b); N=tuple(sum(c[j] for c in cs) for j in range(n)); q2=scale(1/Z,N)
            db=[b[t]-b0[t] for t in range(T)]; dc=[vsub(cs[t],c0[t]) for t in range(T)]
            X=[T*x/Z for x in db]
            Ys=[[T*dot(vsub(dc[t],scale(db[t],q2)),k)/Z for t in range(T)] for k in keys]
            xbars=[]; ybars=[[] for _ in keys]
            for I in product(range(T),repeat=2):
                Zhat=B0+F(T,2)*sum(db[t] for t in I)
                Nhat=tuple(C0[j]+F(T,2)*sum(dc[t][j] for t in I) for j in range(n))
                assert (Zhat-Z)/Z==mean([X[t] for t in I])-mean(X)
                xbars.append(mean([X[t] for t in I]))
                for j,k in enumerate(keys):
                    Yu=mean([Ys[j][t] for t in I])-mean(Ys[j])
                    assert dot(vsub(Nhat,scale(Zhat,q2)),k)/Z==Yu
                    if Zhat>0:
                        err=dot(scale(1/Zhat,Nhat),k)-dot(q2,k)
                        assert err==Yu*Z/Zhat
                        if abs((Zhat-Z)/Z)<F(1,2) and abs(Yu)<F(1,2):
                            assert abs(err)<1
                    ybars[j].append(mean([Ys[j][t] for t in I]))
                negden+=Zhat<=0
                mark=(q,I,tuple(rows[t] for t in I))
                val=(Zhat,Nhat)
                if mark in marks: assert marks[mark]==val
                marks[mark]=val; count+=1
            assert mean(xbars)==mean(X) and variance(xbars)==variance(X)/2
            for ys,bs in zip(Ys,ybars):
                assert mean(bs)==mean(ys) and variance(bs)==variance(ys)/2
    assert len(marks)<=len(queries)*T**2*T**(2*M)
    print('local common sample:',count,'exact ratio/variance identities;',negden,'nonpositive candidate denominators, safely handled')


def amplification_and_baselines():
    # Exact binomial majority bound at the declared odd block count.
    for m in (16,17,32,64):
        g=2*m+17
        tail=sum((F(comb(g,k)*7**(g-k),8**g) for k in range(g//2+1,g+1)),F(0))
        assert tail**2<=F(1,2**g)<F(1,(256*2**m)**2)
    # A moving rare term: public centered baselines cannot lower the
    # *average* variance of the innovation below T-1.
    for T in (4,8,16):
        for baseline in ([0]*T,list(range(T)),[(-1)**t*T for t in range(T)]):
            variances=[]
            for i in range(T):
                Y=[F(T*(t==i)-baseline[t]) for t in range(T)]
                variances.append(variance(Y))
            assert mean(variances)==T-1+variance(list(map(F,baseline)))
    # Bounded true score and arbitrarily high zero-baseline variance, but
    # deterministic baseline removes a purely public cancellation.
    for L in (1,100,10**20):
        Y=[F(L),-F(L)]*4
        assert mean(Y)==0 and variance(Y)==L*L
        assert variance([x-y for x,y in zip(Y,Y)])==0
    # Reference-hit loss budget, including two e^-64 bounds < 1/4096.
    assert F(3,4)-F(1,16)-F(1,256)-F(2,4096)-F(1,64)>F(2,3)
    # e^(3/2)<6 from e<11/4; 2^(3/2)<3.
    assert F(11,4)**3<36 and 2**3<9
    assert 12809**4<2**55
    print('median amplification, rare-innovation baseline lower bound, geometric and hit constants: exact')


def exact_rank(rows):
    piv={}
    for row in rows:
        v=list(map(F,row))
        for i in sorted(piv):
            if v[i]:
                c=v[i]
                v=[a-c*b for a,b in zip(v,piv[i])]
        if any(v):
            i=next(i for i,x in enumerate(v) if x)
            piv[i]=[x/v[i] for x in v]
    return len(piv)


def balanced_control_variates():
    # Characterization of the entire constant-global-sum local nullspace.
    for T,M in ((3,1),(3,2),(3,3),(4,2)):
        cols=[(t,a) for t in range(T) for a in product(range(T),repeat=M)]
        idx={a:i for i,a in enumerate(cols)}
        rows=[]; base=None
        for bank in product(list(permutations(range(T))),repeat=M):
            z=[0]*len(cols)
            for t in range(T):z[idx[t,tuple(bank[j][t] for j in range(M))]]=1
            if base is None:base=z
            else:rows.append([a-b for a,b in zip(z,base)])
        assert len(cols)-exact_rank(rows)==T+M*(T-1)
    # Every active position has a balanced sign. Check orthogonality of
    # centered fluctuation against row constants and common potentials,
    # and residual energy for a nontrivial balanced vector baseline.
    T=4; signs=(1,-1,1,-1); Ps=list(permutations(range(T)))
    vals=[]; E=[]; vmean=[F(0)]*T
    def center(x):return [a-mean(x) for a in x]
    for pi,rho in product(Ps,repeat=2):
        i=pi.index(0); si=signs[i]
        v=center([F(T*si*(t==i)) for t in range(T)])
        vmean=vadd(vmean,v)
        a=[F(t+t%2,3)+F(pi[t]**2,4)-F(rho[t],7) for t in range(T)]
        b0=[F(t*t,5)-F(pi[t],2)+F(rho[t]**2,3) for t in range(T)]
        X=center([1-b for b in b0]);Y=center([T*si*(t==i)-a[t]-si*(1-b0[t]) for t in range(T)])
        residual=vsub(v,center(a))
        assert tuple(vadd(Y,scale(si,X)))==tuple(residual)
        assert dot(residual,residual)<=2*(dot(X,X)+dot(Y,Y))
        vals.append(dot(residual,residual)/T)
        E.append(max(1,dot(X,X)/T,dot(Y,Y)/T))
    assert tuple(scale(F(1,len(Ps)**2),vmean))==signs
    assert mean(vals)>=T-2 and mean(E)>=F(T-2,4)
    print('permutation-balanced control variates: four exact nullspace dimensions and irreducible innovation witness')


def det(A):
    A=[list(map(F,row)) for row in A]; n=len(A); ans=F(1)
    for i in range(n):
        j=next((j for j in range(i,n) if A[j][i]),None)
        if j is None:return F(0)
        if j!=i:A[i],A[j]=A[j],A[i];ans=-ans
        p=A[i][i];ans*=p
        for j in range(i+1,n):
            r=A[j][i]/p
            A[j]=[a-r*b for a,b in zip(A[j],A[i])]
    return ans


def rank_witness():
    for T in (3,5,8):
        b=[1+F(u,T*T) for u in range(1,T+1)]
        E=[[a**t for t in range(T)] for a in b]
        v=F(1)
        for i in range(T):
            for j in range(i+1,T):v*=b[j]-b[i]
        assert det(E)==v>0
        assert det([[x/sum(row) for x in row] for row in E])>0
        assert all(row[-1]<3 for row in E)
    # Exact dictionary factorization with changing label-derived keys and
    # many different public first queries: two key types suffice.
    for pi in permutations(range(4)):
        vals=[(F(t),F(a)) for t,a in enumerate(pi)]
        x=[(sum(a%2==l for a in pi),tuple(sum(vals[t][j] for t,a in enumerate(pi) if a%2==l) for j in range(2))) for l in (0,1)]
        for q in range(1,9):
            e=[F(2)**(-q),F(2)**q];w=[e[a%2] for a in pi]
            Z=sum(e[l]*x[l][0] for l in (0,1));assert Z==sum(w)>0
            N=tuple(sum(e[l]*x[l][1][j] for l in (0,1)) for j in range(2))
            assert N==tuple(sum(w[t]*vals[t][j] for t in range(4)) for j in range(2))
            for theta in (F(-1),F(1,2),F(2)):
                # Cleared score threshold without approximation or rounding.
                assert (N[1]/Z+q*N[0]/Z>theta)==(N[1]+q*N[0]-theta*Z>0)
    print('exact-rank dictionary: changing local keys plus full-rank Vandermonde witness')


def ceil_log2(x):
    assert x>0
    return (x-1).bit_length()


def budgets(m,M,B):
    T=2**m; h=4*m**4+1; K=8*m**4
    L0=(100*(K+1))**2; P=(200*4*m**4)**4
    Ds=8*(M+1)*(B+ceil_log2(M*T)+h*(M+5)*m+64)
    U=P*(Ds+162*L0+2)
    Up=max(h*h*U,4*(M+1)*(B+ceil_log2(M*T*h)+64))
    Q=h*(2*Up+1)
    assert h<=5*m**4 and L0<=810000*m**8 and P<=2**40*m**16
    return Ds,U,Up,Q


def finite_certificates():
    ms=(16,17,32,64,128,1024,2048,4096,131072)
    for m in ms:
        T=2**m; dk=2*m; p=10*m+32; A=100*m
        for M in (1,46,64,m*m,m**3):
            E=2**((m+1)//2); g=2*m+17
            B=64*E*g*M*m
            Ds,U,Up,Q=budgets(m,M,B)
            assert B<=256*E*m**5 and Ds<=2**14*E*m**11 and U<=2**68*E*m**27
            assert Up<=2**74*E*m**35 and Q<=2**78*E*m**39
            if m>=64:assert B<=M*T
            # Exact log of arrangement factor; avoid constructing 2**(dk*p).
            logterm=dk*p+(2*M*T*(2*A+1)).bit_length()
            assert logterm<=26*m*m
            Br=m*m*(m**4+1)*logterm
            Lstar=m**4
            ell=ceil_log2(1024*M*T*(T+1))
            assert ell<=4*m
            Bc=16*Lstar*ell*M*m
            for B in (Br,Bc):
                assert B<=64*m**9
                Ds,U,Up,Q=budgets(m,M,B)
                assert Ds<=2**11*m**12 and U<=2**68*m**28
                assert Up<=2**74*m**36 and Q<=2**78*m**40
                if m>=128:assert B<=M*T
    for m in (2048,2049):assert 2**(m//2-128)>m**43
    assert 2**(1024-128)>1024**44
    # Conservative geometric exponent integer floor and endpoint.
    assert F(29,32)-F(165,4*46)==F(7,736)
    assert F(29,32)-F(165,4*64)>F(1,4)
    assert 2**((7*131072)//736-98)>131072**44
    assert 2**(4096//4-98)>4096**44
    # Monotonicity of log bound: a*m*ln2 > polynomial exponent,
    # ln2>2/3 is enough at all of the quoted starting points.
    assert F(1,2)*2048*F(2,3)>43
    assert 1024*F(2,3)>44
    assert F(7,736)*131072*F(2,3)>44
    assert F(1,4)*4096*F(2,3)>44
    print('explicit conservative applicability/nonvacuity thresholds and rank budgets: PASS')


if __name__=='__main__':
    steering_and_weak_codes()
    swap_fractional()
    sample_identities()
    amplification_and_baselines()
    balanced_control_variates()
    rank_witness()
    finite_certificates()
    print('Phase 12 targeted certificates: PASS')
