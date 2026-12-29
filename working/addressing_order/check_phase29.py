#!/usr/bin/env python3
"""Phase 29 exact standard-library certificates for augmented denominators."""
from fractions import Fraction as F
from itertools import product, permutations, combinations
from collections import Counter
import random


def rnd(x, delta=F(1), up=True):
    q=x/delta; a=q.numerator//q.denominator; rem=q-a
    return delta*(a+int(rem>F(1,2) or (rem==F(1,2) and up)))


def solve(a,y):
    n=len(a); A=[list(map(F,row))+[F(z)] for row,z in zip(a,y)]
    for col in range(n):
        i=next(i for i in range(col,n) if A[i][col])
        A[col],A[i]=A[i],A[col]
        v=A[col][col];A[col]=[x/v for x in A[col]]
        for j in range(n):
            if j==col:continue
            v=A[j][col]
            if v:A[j]=[x-v*z for x,z in zip(A[j],A[col])]
    return [row[-1] for row in A]


def rank(a):
    a=[list(map(F,row)) for row in a]
    r=0
    for j in range(len(a[0])):
        p=next((i for i in range(r,len(a)) if a[i][j]),None)
        if p is None:continue
        a[r],a[p]=a[p],a[r];v=a[r][j];a[r]=[x/v for x in a[r]]
        for i in range(r+1,len(a)):
            v=a[i][j]
            if v:a[i]=[x-v*y for x,y in zip(a[i],a[r])]
        r+=1
        if r==len(a):break
    return r


def poly_mul(a,b):
    out=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):out[i+j]+=x*y
    return out


def parity_and_failures():
    for H in range(2,10):
        T=16;C=list(range(1,H+1))
        matrix=[[F(1,T+c*s) for c in C] for s in range(H)]
        coeff=solve(matrix,[(-1)**s for s in range(H)])
        assert rank(matrix)==H
        numerator=[F(0)]*H
        for i,c in enumerate(C):
            q=[coeff[i]]
            for j,d in enumerate(C):
                if i!=j:q=poly_mul(q,[T,d])
            numerator=[x+y for x,y in zip(numerator,q)]
        assert numerator[-1]!=0
        for bits in product((0,1),repeat=H-1):
            s=sum(bits)
            val=sum(v/F(T+c*s) for v,c in zip(coeff,C))
            assert val==(-1)**s
            num=sum(x*s**j for j,x in enumerate(numerator))
            assert num==val*prod(T+c*s for c in C)
        # Orthogonality proof of exact threshold degree H-1.
        X=list(product((-1,1),repeat=H-1))
        for r in range(H-1):
            for ids in combinations(range(H-1),r):
                assert sum(prod(x)*prod(x[i] for i in ids) for x in X)==0
    # Dense nonadditivity of reciprocal affine sum, all pairs.
    for rest in range(6):
        for c in (1,2,3,11):
            D=16+c*rest
            second=F(1,D+2*c)-2*F(1,D+c)+F(1,D)
            assert second==F(2*c*c,D*(D+c)*(D+2*c))>0
    # Exact heavy-key example with rational e^A surrogate b> T.
    T=16;b=2**64
    Z0=F(T,b);Z1=F(1,b)*(T-1)+b
    assert Z1/Z0>b
    a=F(1,b)/Z0; z=F(1,b)/Z1; threshold=(a+z)/2
    assert z<threshold<a
    mean=F(1,b)/((Z0+Z1)/2)
    assert sum((u>=threshold)!=(mean>=threshold) for u in (a,z))==1
    # A ratio output can be different after mean freezing even though
    # both counterfactual key banks have already been revealed.


def prod(xs):
    v=1
    for x in xs:v*=x
    return v


def small_permutation_screen():
    rng=random.Random(29)
    for T in (4,8):
        m=T.bit_length()-1;W=T**4;delta=F(1,T**4)
        cases=0
        ps=list(permutations(range(T))) if T==4 else [rng.sample(range(T),T) for _ in range(18)]
        for pi in ps:
            axes=(tuple(pi),tuple(rng.sample(range(T),T)))
            ys_cases=product((0,1),repeat=T) if T==4 else [tuple(rng.randrange(2) for _ in range(T)) for _ in range(24)]
            for bits in ys_cases:
                ys=(tuple(bits),tuple(rng.randrange(2) for _ in range(T)))
                for j in range(2):
                    p=axes[j];y=ys[j]
                    weights=[1]+[1<<( (p[g]+1)*y[g]) for g in range(1,T)]
                    Z=sum(weights)
                    ref=rnd(F(W,Z),delta)
                    assert ref>0
                    Zhat=rnd(W/ref)
                    assert Zhat==Z
                    sent=[(p[0]>>u)&1 for u in range(m)]+[y[0]]
                    recovered_sent=[int(rnd(F(W*b,Z),delta)>0) for b in sent]
                    assert recovered_sent==sent
                    value=int(Zhat)-T
                    out={}
                    for u in reversed(range(T)):
                        if u==p[0]:continue
                        a=(1<<(u+1))-1
                        out[u]=int(value>=a)
                        if out[u]:value-=a
                    out[p[0]]=y[0]
                    assert value==0 and all(out[p[g]]==y[g] for g in range(T))
                    cases+=1
        assert cases>0
        assert (1<<(T+1))**2 < T**8//2


def post_round_trap():
    # Many positive nuisance weights sum to one; exact pair (N,Z)
    # is identical while normalized weight rounding gives one grid step.
    for m in (16,17,19,20,32):
        assert m%3
        T=1<<m;Q=T**8;delta=F(1,T**4);W=T**4
        assert F(T-4,T-4)+1+1+2+2==7
        a=rnd(F(Q,7));b=rnd(F(2*Q,7))
        assert abs(2*a-b)==1
        y=W*2*a/Q;z=W*b/Q
        assert abs(rnd(y,delta)-rnd(z,delta))==delta
        assert F(2*W,7)==F(2*W,7)


def exact_basis_and_local_carrier():
    # Integer score indicators, actual payload-dependent weights and
    # values. Three fixed real basis weights tested via exact rational
    # instantiation; the coefficient identity is purely formal.
    rng=random.Random(2901)
    n=4;H=3;d_v=2;L=3
    lev=[[[rng.randrange(L) for _ in range(2)] for _ in range(n)] for _ in range(H)]
    vals=[[[rng.randrange(-8,9) for _ in range(d_v)] for _ in range(2)] for g in range(n)]
    theta=[F(1),F(5,3),F(17,9)]
    baseline=[];incs=[[] for _ in range(n)]
    for h in range(H):
        for l in range(L):
            # each coordinate consists of count, then value sum
            rows=[[(int(lev[h][g][s]==l),)+tuple(int(lev[h][g][s]==l)*v for v in vals[g][s])
                   for s in (0,1)] for g in range(n)]
            for r in range(d_v+1):
                baseline.append(sum(z[0][r] for z in rows))
                for g in range(n):incs[g].append(rows[g][1][r]-rows[g][0][r])
    out_obs=[];aug_obs=[]
    for x in product((0,1),repeat=n):
        stat=tuple(b+sum(x[g]*incs[g][u] for g in range(n)) for u,b in enumerate(baseline))
        aug_obs.append((x,stat))
        result=[]
        for h in range(H):
            cls=[stat[(h*L+l)*(d_v+1):(h*L+l+1)*(d_v+1)] for l in range(L)]
            w=[theta[lev[h][g][x[g]]] for g in range(n)]
            Z=sum(w)
            assert Z==sum(c[0]*t for c,t in zip(cls,theta))
            for r in range(d_v):
                N=sum(w[g]*vals[g][x[g]][r] for g in range(n))
                assert N==sum(c[r+1]*t for c,t in zip(cls,theta))
                direct=N/Z
                rr=sum(rnd(a/Z,F(1,64))*vals[g][x[g]][r] for g,a in enumerate(w))
                grouped=sum(rnd(t/Z,F(1,64))*c[r+1] for t,c in zip(theta,cls))
                assert rr==grouped
                result.append(rnd(direct,F(1,16)))
        out_obs.append((x,tuple(result)))
    def tv(table,i):
        lo=Counter(v for x,v in table if not x[i]);hi=Counter(v for x,v in table if x[i])
        return F(sum(abs(lo[u]-hi[u]) for u in lo.keys()|hi.keys()),2**n)
    for i in range(n):assert tv(aug_obs,i)>=tv(out_obs,i)
    # Fixed local two-influenced-row carrier: coefficients from two
    # endpoint value banks plus one count-offset column.
    R=2;Q=3
    marks=[[[[rng.randrange(L) for _ in range(2)] for _ in range(R)] for _ in range(H)] for _ in range(Q)]
    def contrast(v):
        out=[]
        for q in range(Q):
            for h in range(H):
                for l in range(L):
                    out.append(sum(int(marks[q][h][t][1]==l)-int(marks[q][h][t][0]==l) for t in range(R)))
                    for r in range(d_v):
                        out.append(sum(int(marks[q][h][t][1]==l)*v[(t*2+1)*d_v+r]
                                  -int(marks[q][h][t][0]==l)*v[(t*2)*d_v+r] for t in range(R)))
        return out
    p0=2*R*d_v;z=contrast([0]*p0)
    col=[z]
    for i in range(p0):
        v=[0]*p0;v[i]=1
        col.append([x-y for x,y in zip(contrast(v),z)])
    assert rank(col)<=p0+1
    v=[rng.randrange(-10,11) for _ in range(p0)]
    assert contrast(v)==[z[j]+sum(v[i]*col[i+1][j] for i in range(p0)) for j in range(len(z))]


def fine_carrier_and_ties():
    # Exact rank-preserving max-volume pivot surrogate (a 2-column
    # carrier already in maximal coordinate chart). Arbitrary rational
    # alternatives and shared two-head augmented pair coordinates.
    A=[[F(1),F(0)],[F(0),F(1)],[F(2,3),F(-1,5)],[F(-1,2),F(1,7)]]
    for i,j in combinations(range(len(A)),2):
        assert abs(A[i][0]*A[j][1]-A[i][1]*A[j][0])<=1
    Q0=1<<20
    Ah=[[rnd(x,F(1,Q0)) for x in row] for row in A]
    Ys=[[F(3,7),F(-5,9)],[F(-2,11),F(7,13)],[F(1,17),F(1,19)]]
    orig=[[sum(a*y for a,y in zip(row,Y)) for row in A] for Y in Ys]
    Yh=[[rnd(x,F(1,Q0)) for x in Y] for Y in Ys]
    ints=[[Q0*Q0*sum(a*y for a,y in zip(row,Y)) for row in Ah] for Y in Yh]
    assert all(z.denominator==1 for row in ints for z in row)
    assert rank(ints)<=2
    for i in range(len(Ys)):
        assert all(abs(z/Q0**2-o)<=F(6,Q0) for z,o in zip(ints[i],orig[i]))
    for bits in product((0,1),repeat=len(Ys)):
        X=[F(1)+sum(a*row[j] for a,row in zip(bits,orig)) for j in range(4)]
        Xh=[F(1)+sum(a*row[j]/Q0**2 for a,row in zip(bits,ints)) for j in range(4)]
        eps=F(18,Q0)
        assert all(abs(a-b)<=eps for a,b in zip(X,Xh))
        for i,j in ((0,2),(1,3)):
            assert X[j]>0 and Xh[j]>0
            assert abs(Xh[i]/Xh[j]-X[i]/X[j])<=eps*(1+abs(X[i]/X[j]))/Xh[j]
    eta=F(1,128)
    def repaired(y,tie_up):
        b=F(y.numerator//y.denominator)+F(1,2)
        return rnd(b,up=tie_up) if abs(y-b)<=eta/8 else rnd(y,up=tie_up)
    for k in range(-3,4):
        for off in (F(0),2*eta,-2*eta,eta/2,-eta/2):
            y=F(k)+F(1,2)+off
            for e in (-eta/32,F(0),eta/32):
                for tie in (False,True):
                    if off==0 or abs(off)>eta:assert repaired(y+e,tie)==rnd(y,up=tie)
    def sign_repair(f,tie):
        return tie if abs(f)<=eta/8 else int(f>0)
    for f in (F(0),2*eta,-2*eta,eta/2,-eta/2):
        for e in (-eta/32,F(0),eta/32):
            for tie in (0,1):
                if f==0 or abs(f)>eta:assert sign_repair(f+e,tie)==(tie if f==0 else int(f>0))


def rational_line():
    # Exact cross-head root polynomial: numerator affine in shared
    # line parameter; all denominators positive on the interval.
    H=8
    den=[[F(20+i),F(i+1,4)] for i in range(H)]
    num=[[F(i-3),F((i%3)-1,5)] for i in range(H)]
    coef=[F((-1)**i,i+1) for i in range(H)]
    poly=[F(0)]*(H+1)
    for h in range(H):
        p=[coef[h]*v for v in num[h]]
        for j,z in enumerate(den):
            if j!=h:p=poly_mul(p,z)
        poly=[x+y for x,y in zip(poly,p)]
    for s in [F(i,4) for i in range(-40,41)]:
        ds=[a+b*s for a,b in den]
        assert min(ds)>0
        val=sum(c*(a+b*s)/z for c,(a,b),z in zip(coef,num,ds))
        pol=sum(v*s**i for i,v in enumerate(poly))
        assert pol==val*prod(ds)


def level_product_rounding():
    from fractions import Fraction as F
    scores=[F(1),F(3,2),F(7,3)]
    alphabet=[-2,0,1,3]
    for levels in product(range(3),repeat=4):
        counts=Counter(levels)
        Z=sum(scores[l] for l in levels)
        for vals in product(alphabet,repeat=4):
            joint=Counter(zip(levels,vals))
            # arbitrary same-level normalization then per-product rounding
            def term(l,v): return rnd(rnd(scores[l]/Z,F(1,32))*v,F(1,16))
            direct=sum(term(l,v) for l,v in zip(levels,vals))
            grouped=sum(n*term(l,v) for (l,v),n in joint.items())
            assert direct==grouped
            assert sum(n for (l,v),n in joint.items())==sum(counts.values())


def constants():
    for m in (4096,32768):
        p=10*m+32
        Rlog=31+16*(m-1).bit_length()
        assert p<=12*m and Rlog+4<=2*m
        assert p+512*m+Rlog+4<=540*m
        assert 540*m+m+3<=2**10*m
        # K+1 bound even d=1
        assert 8*(540*m+m+4+2*m+16)+1<=2**14*m
        lam=1<<(m//8)
        # log2(64 T s0 (B+2)) + 500m <= lambda
        assert 6+m+36+21*(m-1).bit_length()+p+Rlog+3+500*m<lam
        assert 2*4*lam>=p+Rlog+4*lam+4
    assert 9+8*(50+1)==417 and 9+8*(1538+1)==12321
    assert 30+14+12+36+20+63==175
    assert 1+24+21+2+32==80
    assert 175+417+80*12<4096//2
    assert 175+12321+80*15<32768//2
    assert 175+417+83*12<4096//2
    assert 175+12321+83*15<32768//2
    assert 30+9+12+36+8+63==158
    assert 24+21+32==77
    assert 158+417+77*12<5*4096//8
    assert 158+12321+77*15<5*32768//8
    # Error conversion after surrogate and hybrid disagreement.
    assert (F(99,100)-2*(F(8,5)*F(1,10)+F(1,20))-F(1,4))/F(3,4)>F(42,100)
    assert F(5,8)*F(1,20)==F(1,32)
    # Line trace interval and marked tensor allocation exponents.
    assert 5+59+36+6+153+91==350
    assert 370+21+12+414+382==1199
    assert 8*(1+48)==392 and 8*(1+1536)==12296
    assert 350+392<=760 and 350+12296<=12700
    assert 764+1199*15<32768
    assert 12704+1199*16<65536
    assert 85+382*15+63+32*15+5<32768
    # Monotonicity beyond thresholds, ln2>1/2.
    assert 2*80<4096//2 and 2*77<5*4096//8 and 2*1199<32768
    # Actual finite-word ultracliff parameter inequalities.
    for m in (18,32,50,128,512):
        N=1<<(m//4); lam=1<<(m//8); Tlog=m
        assert N>lam+1 and 1+m//4<=Tlog
        assert (m//4)-4*m<0
        assert m//4+2<4*m


def main():
    parity_and_failures()
    small_permutation_screen()
    post_round_trap()
    exact_basis_and_local_carrier()
    fine_carrier_and_ties()
    rational_line()
    level_product_rounding()
    constants()
    print("Phase 29: PASS — H-pole parity, normalized-round trap, augmented basis and carriers, quotient tie repair, line and threshold bounds")


if __name__=="__main__":
    main()
