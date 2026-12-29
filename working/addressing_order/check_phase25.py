"""Phase 25: targeted exact certificates (Python standard library only)."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, factorial, gcd, lcm, prod


def nearest(x, mode="up"):
    x = F(x)
    lo = x.numerator // x.denominator
    r = x-lo
    if r < F(1,2):
        return lo
    if r > F(1,2):
        return lo+1
    if mode == "up":
        return lo+1
    if mode == "down":
        return lo
    if mode == "even":
        return lo+(lo%2)
    return lo+int(lo%3==0)  # cell-dependent, not translation equivariant


def distance(x):
    x=F(x)
    return abs(x-(x.numerator//x.denominator)-F(1,2))


def tv(a,b):
    ca,cb=Counter(a),Counter(b)
    return sum(abs(F(ca[y],len(a))-F(cb[y],len(b))) for y in ca.keys()|cb.keys())/2


def check_entropy_failure():
    U=(F(3,8),F(5,8))
    a=[nearest(v) for v in U]
    b=[nearest(v-F(1,4)) for v in U]
    assert a==[0,1] and b==[0,0]
    assert Counter(a+b)=={0:3,1:1}
    assert 2**2<F(4**4,3**3)<2**4  # 2^(4 H(V)), exactly
    assert 2**4<3**3<2**6
    print("PASS strict rounded entropy loss and positive information")


def check_many_cell_cliff():
    for m in (4,8,16):
        r=1+F(1,1<<(4*m))
        assert sum((-1)**(m-j)*comb(m,j)*r**j for j in range(m+1))==(r-1)**m
    tiny=F(1,2**100)
    for S in range(0,32,2):
        tab={(u,a):nearest(F(S)+F(1,2)+F(a,4)+(2*u-1)*tiny)
             for u,a in product((0,1),repeat=2)}
        assert all(tab[u,a]==S+(u|a) for u,a in tab)
        assert sum((-1)**(v-S) for v in tab.values())*F(1,4)==-F(1,2)
        assert sum((-1)**(tab[u,0]-S) for u in (0,1))*sum((-1)**(tab[0,a]-S) for a in (0,1))==0
        assert tab[1,1]-tab[1,0]-tab[0,1]+tab[0,0]==-1
    N=16
    minus=[nearest(F(2*s)+F(1,2)+F(a,4)-tiny) for s in range(N) for a in (0,1)]
    plus=[nearest(F(2*s)+F(1,2)+F(a,4)+tiny) for s in range(N) for a in (0,1)]
    assert tv(minus,plus)==F(1,2)
    for B in range(4):
        for cuts in combinations(range(1,2*N),B):
            for inv in (0,1):
                predict=lambda i:(sum(c<=i for c in cuts)%2)^inv
                acc=F(sum(predict(i)==0 for i in minus)+sum(predict(i)==1 for i in plus),4*N)
                assert acc<=F(1,2)+F(B,4*N)
    assert nearest(2*tiny*2**80)==0
    for m in (16,18,96,2048):
        T=1<<m;p=10*m+32;Delta=F(1,T**4)
        b=1<<((2*m+1).bit_length());n=T//b
        assert n%4==0 and n>=2*m+2 and b>=2*m+2
        assert n*2**(2*m)<2**p and F(n*2**(2*m))*Delta<=F(1,T)
        assert comb(m,m//2)<=T and 4*T<2**p and F(m)*Delta<1
        assert (2*Delta)**m/T==F(1,T**(4*m))
        assert T**2<2**p
    print("PASS binomial, nonfactorization, exact TV and bounded cut obstruction")


def check_small_permutations():
    T=4
    W=[[2**(2-(q^g).bit_count()) for g in range(T)] for q in range(T)]
    ps=list(permutations(range(T)))
    bits=list(product((0,1),repeat=T))
    expected=[{8:20,16:3,12:1},{16:18,12:6},{16:18,12:6}]
    for scales,den,exp in (((0,2,4),2,expected[0]),
                          ((0,1,2,3,4),2,expected[1]),
                          (tuple(range(9)),4,expected[2])):
        best={p:0 for p in ps}
        for a in product(scales,repeat=T):
            vs=[]
            for q in range(T):
                weights=[(4//den)*W[q][g]*a[g] for g in range(T)]
                obs=[(3+sum(weights[g]*x[g] for g in range(T)))//4 for x in bits]
                row=[]
                for g in range(T):
                    c=Counter()
                    for o,x in zip(obs,bits):
                        c[o]+=1 if x[g] else -1
                    row.append(sum(map(abs,c.values())))
                vs.append(row)
            for p in ps:
                best[p]=max(best[p],min(vs[q][p[q]] for q in range(T)))
        assert dict(Counter(best.values()))==exp
    p=(0,1,3,2);a=(4,4,1,1)
    for q,i in enumerate(p):
        obs=[(3+sum(2*W[q][g]*a[g]*x[g] for g in range(T)))//4 for x in bits]
        assert tv([z for z,x in zip(obs,bits) if not x[i]],
                  [z for z,x in zip(obs,bits) if x[i]])==1
    print("PASS exact rank-one finite screen (3/18/18 perfect permutations)")


def det2(a,b):
    return a[0]*b[1]-a[1]*b[0]


def check_pivot_ties():
    eps=F(1,2**48)
    rows=[(F(1),F(1)),(F(1),F(1)+eps),(F(2),F(2)+3*eps),
          (F(-3),F(-3)-2*eps),(F(4),F(4)+7*eps)]
    i,j=max(combinations(range(len(rows)),2),
            key=lambda ij:abs(det2(rows[ij[0]],rows[ij[1]])))
    det=det2(rows[i],rows[j]);assert det
    A=[(det2(r,rows[j])/det,det2(rows[i],r)/det) for r in rows]
    assert all(abs(a)<=1 for row in A for a in row)
    exact=[];fine=[]
    B=16;T=16;s=2;lam=12;eta=F(1,2**lam)
    Q=1<<(lam+(16*T*s*(B+2)-1).bit_length())
    Aq=[[F(nearest(a*Q),Q) for a in row] for row in A]
    for z in [(F(1,7),F(3,13)),(F(-2,5),F(1,9)),(F(7,3),F(-4,11))]:
        orig=[sum(a*b for a,b in zip(row,z)) for row in rows]
        Y=[orig[i],orig[j]]
        assert orig==[sum(a*b for a,b in zip(row,Y)) for row in A]
        Yq=[F(nearest(v*Q),Q) for v in Y]
        approx=[sum(a*b for a,b in zip(row,Yq)) for row in Aq]
        assert all((a*Q**2).denominator==1 for a in approx)
        assert max(abs(a-b) for a,b in zip(orig,approx))<=F(s*(B+1),2*Q)
        exact.append(orig);fine.append(approx)
    for x in product((0,1),repeat=len(exact)):
        for r in range(len(rows)):
            assert abs(sum(xg*(a[r]-b[r]) for xg,a,b in zip(x,exact,fine)))<=eta/32
    for mode in ("up","down","even","cell"):
        for k in range(-4,5):
            for strict in (F(0),eta*2,-eta*2,F(1,4),-F(1,4)):
                U=F(k)+F(1,2)+strict
                for e in (-eta/32,F(0),eta/32):
                    V=U+e
                    mid=F(V.numerator//V.denominator)+F(1,2)
                    sim=nearest(mid if distance(V)<=eta/8 else V,mode)
                    assert strict==0 or abs(strict)>eta
                    assert sim==nearest(U,mode)
    assert nearest(F(1,2)-eta/64,"up")!=nearest(F(1,2),"up")
    assert (F(67,100)-2*F(1,20)-F(1,4))/F(3,4)>F(42,100)
    assert F(1,32)*F(8,5)==F(1,20)
    print("PASS rank-preserving max-volume quantization and exact tie simulation")


def check_common_carrier():
    dirs=[F(3,2),-F(3,4),F(1,7),F(2)]
    offsets=[F(1,2),F(3,8),F(-2,7),F(-1,2)]
    cuts=sorted({(F(k)+F(1,2)-c)/a for a,c in zip(dirs,offsets)
                 for k in range(-20,21) if -3<=(F(k)+F(1,2)-c)/a<=3})
    points=set(cuts+[F(-3),F(3)])
    ordered=sorted(points)
    points.update((a+b)/2 for a,b in zip(ordered,ordered[1:]))
    for mode in ("up","down","even","cell"):
        sigs={tuple(nearest(c+a*x,mode) for a,c in zip(dirs,offsets)) for x in points}
        assert len(sigs)<=2*len(cuts)+1
    for L in range(1,15):
        for r in range(1,5):
            assert sum(2**j*comb(L,j) for j in range(min(r,L)+1))<=(2*L+1)**r
    print("PASS exact equality-face arrangement count")


def poly_mul(a,b):
    out=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            out[i+j]+=x*y
    return out


def derivative_eval(poly,x,k):
    return sum(F(poly[i]*factorial(i),factorial(i-k))*x**(i-k)
               for i in range(k,len(poly)))


def check_hermite():
    for D,roots,C,ell in ((2,(0,1,-3),(1,3,2),25),
                          (3,(0,2,-1),(5,-1,4),49),
                          (4,(0,3),(7,2),25)):
        G=abs(C[0])*D*prod(abs(r) for r in roots[1:])
        assert gcd(ell,G)==1
        poly=[1]
        for j,r in enumerate(roots):
            for _ in range(ell-int(j==0)):
                poly=poly_mul(poly,[-r,D])
        N=len(poly)-1;den=factorial(ell-1)
        Fs=[]
        for j,r in enumerate(roots):
            x=F(r,D)
            ds=[derivative_eval(poly,x,k)/den for k in range(N+1)]
            assert all(v.denominator==1 for v in ds)
            assert all(v==0 for v in ds[:ell-int(j==0)])
            assert all(v%ell==0 for v in ds[ell:])
            Fs.append(int(sum(ds)))
        assert all(v%ell==0 for v in Fs[1:])
        residue=(D**(ell-1)*prod((-r)**ell for r in roots[1:]))%ell
        assert Fs[0]%ell==residue and gcd(residue,ell)==1
        assert sum(c*v for c,v in zip(C,Fs))%ell!=0
        coeff=[sum(F(poly[i]*factorial(i),factorial(j)*den)
                    for i in range(j,N+1)) for j in range(N+1)]
        for j in range(N+1):
            deriv=(j+1)*coeff[j+1] if j<N else 0
            assert deriv==coeff[j]-F(poly[j],den)
    for L in range(2,81):
        assert lcm(*range(1,L+1))%comb(L,L//2)==0
        assert comb(L,L//2)*(L+1)>=2**L
    for h in (1,10,100,40960):
        L=16*(h+1)**2
        assert L>(h+1)*(4+2*h)+1
    print("PASS Hermite composite-modulus congruences and exact integration identity")


def check_rational_weights():
    # Rational weights, independent per query, genuinely nonadditive final round.
    scores=[(1,2,4),(3,7,9),(4,5,6)]
    base=(F(1,2),F(2,3),F(-1,4))
    diffs=((1,-2,3),(4,1,0),(-1,1,2))
    for q,nums in enumerate(scores):
        den=sum(nums);w=[F(a,den) for a in nums]
        scaled=[sum(a*v for a,v in zip(nums,row)) for row in diffs]
        for x in product((0,1),repeat=3):
            actual=base[q]+sum(b*sum(a*v for a,v in zip(w,row)) for b,row in zip(x,diffs))
            fine=sum(b*y for b,y in zip(x,scaled))
            assert actual==base[q]+F(fine,den)
            for mode in ("up","down","even","cell"):
                assert nearest(actual,mode)==nearest(base[q]+F(fine,den),mode)
        assert all(y.denominator==1 for y in map(F,scaled))
    # Fixed-point weight variant: exact dot products, then final grid round;
    # certified physical copy error (analytic e>2) plus rounding of weights.
    for m in (16,96,2048):
        T=1<<m;delta=F(1,T**4)
        assert F(T,1<<(11*m))+F(T,1<<(8*m+1))<delta/2
        assert 8*m<10*m+32
    print("PASS rational common-denominator reduction and matched fixed-point copy")


def check_pigeonhole():
    # Small exact rational-root noncollision analogue; the real exponential
    # noncollision is established by the qualitative Hermite proof.
    N=8;r=F(17,16)
    vals=[sum((r**j for j,x in enumerate(xs) if x),F(0))
          for xs in product((0,1),repeat=N)]
    assert len(set(vals))==2**N and max(vals)<2*N
    iv=sorted(vals)
    assert min(b-a for a,b in zip(iv,iv[1:]))<=F(2*N,2**N-1)
    for m in (18,32,128,2048):
        T=1<<m;N=1<<(m//4);lam=1<<(m//8)
        assert N>=4*lam and 2-N<-lam
        assert 2*N<T and T%(2*N)==0 and T//(2*N)>2*m+2
        assert F(N,T**4)<1
        if N<=256:
            assert F(2*N,2**N-1)/T<=F(1,2**(N-2))
    print("PASS ultrafine finite-word pigeonhole construction scale")


def check_thresholds():
    for m,logC in ((2048,33),(2048,225),(16384,6177)):
        lam=1<<(m//8)
        assert (1<<(157+logC))*m**77*lam**3 < 1<<m
    for m in (2048,4096,8192,16384,32768):
        T=1<<m;p=10*m+32;B=1<<(p+1);lam=1<<(m//8)
        b=1<<((1<<24)*m**9-1).bit_length()
        Fmax=8*m**7;Rstar=8*b*Fmax;q0=Rstar*(Fmax-1)+1
        smax=(1<<35)*m**21;d=(1<<6)*m**12
        assert b<T and T%b==0 and T>=128*8*b*q0
        assert Rstar<=(1<<31)*m**16 and q0<=(1<<35)*m**23
        assert 8*b*q0<=(1<<63)*m**32 and Rstar*5*m**5<=smax
        B0=m*m*5*m**5*(2*p+b.bit_length()-1+2)
        assert B0<=145*m**8 and b>=(1<<16)*B0
        assert F(B0,b*m**3)+F(8*b*4*m*2*m*p,b*m**3)<769
        bit=(16*T*smax*(B+2)-1).bit_length()
        assert bit<=15*m<=lam
        u=lam+bit;pp=p+2*u+4;l=pp+m+3
        assert u<=2*lam and pp<=8*lam and l<=16*lam
        K=8*(d*(pp+m+4)+(T*m**3-1).bit_length()+16)
        assert K+1<=(1<<9)*d*lam
        Rm=(m-1).bit_length();k=max(3,m//(128*Rm))
        assert 128*Rm<=m and p+m+3<=14*m
        assert 14*m+Rm+(k-1)*(8+2*Rm)<=20*m
        assert 16*(20*m+1)**2 < (1<<13)*m*m
        U=512*m*m;ellmin=16*U**k
        assert (k-1)*(9+2*Rm)<=m
        assert Rm+14*m+8+Rm+800*m+m<1000*m
        assert 2*(ellmin-1)>1000*m+1
        E=17+3*Rm+k*(9+2*Rm)
        assert 10*E<=m and E+9+2*Rm<=m
        Gm=E+3+401*m+(1<<E)*(E+9+2*Rm)
        assert Gm<(1<<(E+3))*m<lam
        assert F(E+3+Rm)<F(m,8)-2
        assert 4*T**5<1<<(11*m)
        assert 5*m>8*154   # 5m/8 - 77 log_2 m increases
    print("PASS all explicit fine-bit, mark, exponential-gap and threshold inequalities")


if __name__=="__main__":
    check_entropy_failure()
    check_many_cell_cliff()
    check_small_permutations()
    check_pivot_ties()
    check_common_carrier()
    check_hermite()
    check_rational_weights()
    check_pigeonhole()
    check_thresholds()
    print("Phase 25: all targeted exact certificates PASS")
