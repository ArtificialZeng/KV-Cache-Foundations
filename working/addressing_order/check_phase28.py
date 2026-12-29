#!/usr/bin/env python3
"""Phase 28: exact finite certificates for distributed polynomial allocation."""
from fractions import Fraction as F
from itertools import product, permutations, combinations
from math import comb
import random


def mm(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]


def mv(a,x):
    return [sum(v*y for v,y in zip(row,x)) for row in a]


def transpose(a):
    return list(map(list,zip(*a)))


def rank(a):
    a=[list(map(F,row)) for row in a]
    if not a: return 0
    r=0
    for col in range(len(a[0])):
        p=next((i for i in range(r,len(a)) if a[i][col]),None)
        if p is None: continue
        a[r],a[p]=a[p],a[r]
        v=a[r][col]; a[r]=[x/v for x in a[r]]
        for i in range(r+1,len(a)):
            z=a[i][col]
            if z: a[i]=[x-z*y for x,y in zip(a[i],a[r])]
        r+=1
        if r==len(a): break
    return r


def inverse(a):
    n=len(a)
    mat=[list(map(F,row))+[F(i==j) for j in range(n)] for i,row in enumerate(a)]
    for col in range(n):
        p=next(i for i in range(col,n) if mat[i][col])
        mat[p],mat[col]=mat[col],mat[p]
        v=mat[col][col];mat[col]=[x/v for x in mat[col]]
        for i in range(n):
            if i==col: continue
            z=mat[i][col]
            if z: mat[i]=[x-z*y for x,y in zip(mat[i],mat[col])]
    return [row[n:] for row in mat]


def cube(k,a=F(3,5)):
    return [[((1+a)/2)**(k-(u^v).bit_count())*((1-a)/2)**((u^v).bit_count())
             for v in range(1<<k)] for u in range(1<<k)]


def rnd(x,delta):
    y=x/delta
    z=y.numerator//y.denominator
    return delta*(z+int(y-z>=F(1,2)))


def walsh_and_gating():
    for T in (4,8,16):
        k=T.bit_length()-2;n=T//2;a=F(3,5);P=cube(k,a)
        S=[(-1)**x.bit_count() for x in range(n)]
        Pi=[[P[i][j]*S[i]*S[j]/a**k for j in range(n)] for i in range(n)]
        assert mm(P,Pi)==[[F(i==j) for j in range(n)] for i in range(n)]
        # Orthogonal noise spectrum and Frobenius norm.
        for msk in range(n):
            ch=[(-1)**((x&msk).bit_count()) for x in range(n)]
            assert mv(P,ch)==[a**msk.bit_count()*y for y in ch]
        assert sum(v*v for row in P for v in row)==(1+a*a)**k
        # Actual causal denominator corrections for duplicate keys:
        # first half entire, second half only prefix of duplicate cube.
        ex=[[4**(k-(x^y).bit_count()) for y in range(n)] for x in range(n)]
        D=[F(sum(ex[t]),sum(ex[t])+sum(ex[t][:t+1])) for t in range(n)]
        assert all(F(1,2)<=v<=1 for v in D)
        Delta=F(1,T**4)
        for x in product((-1,1),repeat=n):
            h=mv(P,x); arc=[S[t]*h[t] for t in range(n)]
            exact=[2*S[t]*y/a**k for t,y in enumerate(mv(P,arc))]
            # full-context normalized read includes zero-valued first
            # half; actual weights on suffix are P/2
            assert [y/2 for y in exact]==list(x)
            hh=[rnd(D[t]*h[t],Delta) for t in range(n)]
            vv=[rnd(S[t]*hh[t]/D[t],Delta) for t in range(n)]
            oo=[rnd(y/2,Delta) for y in mv(P,vv)]
            est=[2*S[t]*oo[t]/a**k for t in range(n)]
            assert all(abs(est[t]-x[t])<=8*T*Delta and est[t]*x[t]>0 for t in range(n))
            # Distributed quadratic polarization is identical.
            plus=[S[t]*(h[t]+1)**2 for t in range(n)]
            minus=[S[t]*(h[t]-1)**2 for t in range(n)]
            assert [(u-v)/4 for u,v in zip(mv(P,plus),mv(P,minus))]==mv(P,arc)
        # Gates from a fixed balanced suffix label alphabet vary
        # independently of the fixed prefix source record.
        gates=[]
        for ids in combinations(range(n),n//2):
            g=[int(i in ids) for i in range(n)]
            c=mv(P,[P[t][0]*g[t]/2 for t in range(n)])
            gates.append(c)
        assert rank(gates)==n
        # Each prefix-pair mixed finite difference is nonzero.
        for t in range(n):
            w=[D[t]*q for q in P[t]]
            tau=min(w)/2
            for i,j in combinations(range(n),2):
                def quad(u,v): return (w[i]*u+w[j]*v)**2
                def relu(u,v): return max(F(0),w[i]*u+w[j]*v-tau)
                assert quad(1,1)-quad(1,0)-quad(0,1)+quad(0,0)==2*w[i]*w[j]
                assert relu(1,1)-relu(1,0)-relu(0,1)+relu(0,0)==tau
            # Single ReLU exact AND, full-degree witness.
            vals=[]
            for bits in product((0,1),repeat=n):
                val=max(0,sum(q*z for q,z in zip(w,bits))-(sum(w)-tau))
                assert val==tau*int(all(bits))
                vals.append(val*(-1)**(n-sum(bits)))
            assert sum(vals)==tau
        # All-positive dense decode preserves quadratic interaction.
        for i,j in combinations(range(n),2):
            assert all(sum(P[q][t]*D[t]**2*P[t][i]*P[t][j] for t in range(n))>0
                       for q in range(n))
    # Small exact collision for rational 2:1 positive-temperature cube:
    # highest coefficient equals two neighbor coefficients. Not a
    # collision claim for the transcendental physical kernel.
    P=cube(2,F(1,3))
    x=[1,0,0,0];y=[0,1,1,0]
    assert mv(P,x)[0]==mv(P,y)[0] and x[0]!=y[0]
    assert mv(P,x)!=mv(P,y)
    # Strict half-grid cliff where both input points miss the tie.
    for t in (4,8,16,64):
        Delta=F(1,t**4)
        assert (rnd(Delta/2-Delta/t,Delta),rnd(Delta/2+Delta/t,Delta))==(0,Delta)


def orientation_polynomials():
    """Exact Fourier singleton calculation with globally changing means."""
    for n in (2,4,8):
        P=cube(n.bit_length()-1)
        means=[F(i+1,3) for i in range(n)]
        d=[F((-1)**i*(i+1),5) for i in range(n)]
        # Arbitrary label gates across writer rows, independent of signs.
        gate=[F((i%3)-1) for i in range(n)]
        lin=[F(2*i-1,7) for i in range(n)]
        center=mv(P,means)
        analytic=[[sum(P[q][t]*(2*gate[t]*center[t]+lin[t])*P[t][g]*d[g]
                       for t in range(n)) for g in range(n)] for q in range(n)]
        accum=[[F(0) for g in range(n)] for q in range(n)]
        for signs in product((-1,1),repeat=n):
            h=mv(P,[u+v*z for u,v,z in zip(means,d,signs)])
            hm=mv(P,[u-v*z for u,v,z in zip(means,d,signs)])
            out=mv(P,[g*x*x+l*x for g,l,x in zip(gate,lin,h)])
            neg=mv(P,[g*x*x+l*x for g,l,x in zip(gate,lin,hm)])
            assert [u-v for u,v in zip(out,neg)]==[
                2*sum(a*b for a,b in zip(row,signs)) for row in analytic]
            for q in range(n):
                for g in range(n):
                    accum[q][g]+=out[q]*signs[g]/(1<<n)
        assert accum==analytic
    # A quadratic in h with a sign-dependent local coefficient is cubic.
    X=list(product((-1,1),repeat=3))
    p=lambda x: x[2]*(x[0]+x[1])**2
    c=[sum(x[i]*p(x) for x in X)//len(X) for i in range(3)]
    assert c==[0,0,2]
    for x in X:
        assert p(x)==2*x[2]+2*x[0]*x[1]*x[2]
    assert p((1,1,1))-p((-1,-1,-1))!=2*sum(c)


def pmul(a,b):
    p=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b): p[i+j]+=x*y
    return p


def monomial_image_certificate():
    # A global scalar parameter occurs in EVERY factor, not a
    # separate per-record independent carrier. 24 assignments, only
    # five monomials. Check exact image rank and projection trace.
    n=4
    coeff=[[[F(2 if i==j else 0),F((i+1)*(j+2)+1)] for j in range(n)]
           for i in range(n)]
    rows=[]
    ps=list(permutations(range(n)))
    for p in ps:
        out=[F(1)]
        for i,j in enumerate(p): out=pmul(out,coeff[i][j])
        rows.append(out)
    r=rank(rows)
    assert r<=comb(1+n,n)<len(ps)
    # Extract independent columns for exact projector diagonal.
    cols=[]
    for c in transpose(rows):
        if rank(cols+[c])>len(cols): cols.append(c)
    assert len(cols)==r
    V=transpose(cols); G=mm(transpose(V),V); Gi=inverse(G)
    lev=[sum(x*y for x,y in zip(v,mv(Gi,v))) for v in V]
    assert sum(lev)==r and all(0<=x<=1 for x in lev)
    # For theta=0, exact identity allocation dominates (all nonmatch
    # products vanish). Verify leverage inequality and trace budget.
    Y=[v[0] for v in rows]
    i=ps.index(tuple(range(n)))
    assert Y[i]!=0 and sum(v*v for v in Y)==Y[i]**2
    assert lev[i]==1
    for th in (F(1,7),F(2,3),F(-3,5)):
        val=lambda row:sum(v*th**j for j,v in enumerate(row))
        vv=[val(row) for row in rows]
        for j,z in enumerate(vv):
            assert z*z <= lev[j]*sum(t*t for t in vv)
    # Verify unordered-slot allocation lower count with independent axes.
    n=5; a=2; masks=[(0,1),(1,2),(0,2),(0,1),(1,2)]
    counts=[sum(j in row for row in masks) for j in range(3)]
    from math import factorial
    prod=1
    for u in counts:prod*=factorial(u)
    assert F(prod)>=F(n*a,3*3)**(n*a) # e<3 gives safe lower bound


def sign_moments():
    n=5
    cube5=list(product((-1,1),repeat=n))
    # A small explicit 4-wise independent family (fifth coordinate parity).
    tests=[x+(x[0]*x[1]*x[2]*x[3],) for x in product((-1,1),repeat=4)]
    for k in range(1,5):
        for S in combinations(range(n),k):
            assert sum(prod_int(x[i] for i in S) for x in tests)==0
    f=lambda x: 1+2*x[0]-x[1]+3*x[3]
    for r in (1,2,4):
        assert F(sum(f(x)**r for x in tests),len(tests))==F(sum(f(x)**r for x in cube5),len(cube5))
    for i in range(n):
        assert F(sum(f(x)*x[i] for x in tests),len(tests))==F(sum(f(x)*x[i] for x in cube5),len(cube5))
    for d in (1,2,3):
        rng=random.Random(2800+d)
        monos=[s for j in range(d+1) for s in combinations(range(n),j)]
        for _ in range(20):
            coeff=[rng.randrange(-3,4) for S in monos]
            p=lambda x:sum(v*prod_int(x[i] for i in S) for v,S in zip(coeff,monos))
            vals={x:p(x) for x in cube5}
            y={x:int(vals[x]>=0) for x in cube5}
            influence=F(sum(y[x]!=y[x[:i]+(-x[i],)+x[i+1:]]
                            for x in cube5 for i in range(n)),len(cube5))
            assert (influence/2)**(1<<d)<=n**((1<<d)-1)
            L2=F(sum(v*v for v in vals.values()),len(vals))
            L4=F(sum(v**4 for v in vals.values()),len(vals))
            assert L4<=3**(2*d)*L2**2
            single=[F(sum(x[i]*vals[x] for x in cube5),len(cube5)) for i in range(n)]
            assert sum(z*z for z in single)<=L2
    # Full test-cube orientation-correct degree-3 PTF: exact singleton
    # dominance via moment identity (some comparison scores can tie).
    P=lambda x: x[0]*(2+x[1]*x[2])
    moment=F(sum(x[0]*P(x) for x in cube5),len(cube5))
    assert moment==F(sum(abs(P(x)) for x in cube5),len(cube5))>0
    L2=F(sum(P(x)**2 for x in cube5),len(cube5))
    assert L2<=9**3*moment**2


def prod_int(xs):
    p=1
    for x in xs:p*=x
    return p


def distributed_parity():
    # Rational positive-temperature cousin of physical compensated
    # subcube construction. Exact high-rank cube, no uniform prefill.
    for T in (4,8,16,32,64):
        k=T.bit_length()-2
        N=T//2;r=k//2;nA=1<<r
        Delta=F(1,T**4)
        src=[x<<(k-r) for x in range(nA)]
        rows=list(range(nA))  # query words (0^r,y)
        assert nA<=1<<(k-r)
        for bits in product((0,1),repeat=nA):
            raw={s:rnd(F(4**(s>>(k-r)).bit_count()),Delta)*b for s,b in zip(src,bits)}
            out=[]
            for j,y in enumerate(rows):
                # suffix queries duplicate all cube positions in order
                t=N+y
                Z=sum(4**(k-(y^(s%N)).bit_count()) for s in range(t+1))
                h=sum(4**(k-(y^s).bit_count())*v for s,v in raw.items())/Z
                G=F(Z,4**(k-y.bit_count()))
                assert h*G==sum(bits)
                vv=rnd(h,Delta)*rnd(G,Delta)
                val=vv if j==0 else 2*(-1)**j*max(0,vv-j)
                out.append(rnd(val,Delta))
            result=T*rnd(sum(out)/T,Delta)
            assert abs(result-(sum(bits)%2))<F(1,8)
            assert int(result>F(1,2))==sum(bits)%2
        # Fourier orthogonality: parity cannot itself be sign-represented
        # by any degree below nA with a fixed tie convention.
        chi=lambda b:(-1)**sum(b)
        X=list(product((0,1),repeat=nA))
        for j in range(nA):
            for S in combinations(range(nA),j):
                assert sum(chi(b)*prod_int(b[i] for i in S) for b in X)==0
    T=1<<16
    assert 2*F(3,5)**16+F(2,T**3)<F(1,8)
    assert F(3,1)**2<32


def constants():
    m=16
    assert 10<2**4 and (16**m)>8*10**(m-1)
    assert 8*(1<<m) < ((1<<m)**4)//2
    # Good-count fractions, unclipped thinning, and floors.
    assert F(9,20)*F(15,16)>F(42,100)
    assert (F(42,100)-F(1,4)-F(4,128))/2>F(1,16)
    assert 400*F(1,6400)==F(1,16)
    assert 32*6400<2**18 and 8*2**18==2**21
    # (8) s_* and direction dimension bounds use H<=8m^7,d_v<=5m^5
    K=40*m**12
    s=2*5*m**5*(1+comb(K+2,2))
    assert s<=2**19*m**29 and K+1<=2**7*m**12
    # A: all-key bank, global-variable allocation constants.
    assert 5+9+7+18+120+6+8==173
    assert 3*(2+1+18+19)==120 and 12+87==99
    assert 177+99*11<2048
    assert 177+99*14+24*2**21//16384<16384
    assert 177+99*27+24*2**21<2**27
    # B: nested degree-2 sign references then constant thinning.
    assert (800*5)**4<=2**48
    assert 5*48==240 and 6400<2**13
    assert F(4*2*5,800*5)<F(2,100)
    assert 128*24==3072
    assert 3*(2+1+258+19)==840
    assert 5+9+7+258+840+6+8+3072<=4300
    assert 12+600+3*(600+29)<=2500
    assert 4304+2500*17<2**17
    assert 24*2**21<2**26 and 4304+2500*27<2**26
    assert 253+600*17+7<2**17
    # C: finite moment-test family, degree 3 and final depth <=5.
    alpha=F(1,16*5*3*2**3)
    assert alpha==F(1,1920)
    assert (1-alpha)/(5*2**3)-4*3*alpha>=F(1,2*5*2**3)
    m=2**24
    assert F(m,80)>32+30*24+5
    assert F(m,1920)>5+7
    assert 9**3<=2**10
    assert 3*(2+1+4+19)==78
    assert 5+10+7+10+78+6+8+3072<=3200
    assert F(m,1920)>3204+99*24
    # Monotonicity beyond stated m0, using ln2>1/2.
    assert 2*99<2048 and 2*2500<2**17
    assert 2*99*1920<m
    assert 2*30*80<m


def main():
    walsh_and_gating()
    orientation_polynomials()
    monomial_image_certificate()
    sign_moments()
    distributed_parity()
    constants()
    print("Phase 28: PASS — exact inversion, global gates, dense mixed terms, monomial allocation, polynomial moments, thresholds")


if __name__=="__main__":
    main()
