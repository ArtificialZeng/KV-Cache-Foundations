#!/usr/bin/env python3
"""Phase 26 exact finite certificates; no external packages or float decisions."""
from fractions import Fraction as F
from itertools import product, permutations
from math import comb, factorial
import random


def rnd(x, delta=F(1), ties_up=True):
    y = x / delta
    n = y.numerator // y.denominator
    rem = y - n
    return delta * (n + int(rem > F(1, 2) or (ties_up and rem == F(1, 2))))


def det(a):
    a = [list(map(F, row)) for row in a]
    ans = F(1)
    for i in range(len(a)):
        j = next((j for j in range(i, len(a)) if a[j][i]), None)
        if j is None:
            return F(0)
        if j != i:
            a[i], a[j] = a[j], a[i]
            ans = -ans
        v = a[i][i]
        ans *= v
        for j in range(i + 1, len(a)):
            c = a[j][i] / v
            for k in range(i + 1, len(a)):
                a[j][k] -= c * a[i][k]
            a[j][i] = 0
    return ans


def ceil_log(n):
    return (n - 1).bit_length()


def geometry():
    # Exact rational-base Vandermonde stand-in. The same determinant
    # identity holds at real exponential bases >1.
    for n in (2, 3, 4, 8):
        z = [F(65, 64)**t for t in range(n, 2*n)]
        mat = [[u**s for s in range(n)] for u in z]
        d = F(1)
        for i in range(n):
            for j in range(i+1, n):
                d *= z[j]-z[i]
        assert d > 0 and det(mat) == d
        w = [F(65, 64)**((2*n-1)*s) for s in range(2*n)]
        a, b = (w[i]/sum(w) for i in (0, 1))
        h = {(u,v): max(0, a*u+b*v-max(a,b))
             for u,v in product((0,1), repeat=2)}
        assert h[1,1]-h[1,0]-h[0,1]+h[0,0] == min(a,b)
        delta=F(1,(2*n)**4)
        theta=max(rnd(a,delta),rnd(b,delta))
        assert rnd(a+b,delta)-theta >= min(a,b)-delta > 0
    # Hypercube eigenvectors and Frobenius norm with a rational value
    # inside the interval of the physical tanh(1).
    a=F(3,5)
    assert F(1,2)<a<F(4,5)
    for k in range(1,6):
        n=1<<k
        p=[[((1+a)/2)**(k-(x^y).bit_count())*((1-a)/2)**((x^y).bit_count())
            for y in range(n)] for x in range(n)]
        for mask in range(n):
            u=[(-1)**((mask&x).bit_count()) for x in range(n)]
            assert all(sum(p[x][y]*u[y] for y in range(n))==
                       a**mask.bit_count()*u[x] for x in range(n))
        assert sum(v*v for row in p for v in row)==(1+a*a)**k
        assert sum(comb(k,j) for j in range(k+1))==n
        assert F(3,16)*(1+a*a)**k>=F(3,16)*F(5,4)**k
    assert F(17,16)**8 < 2 and sum(F(1,factorial(i)) for i in range(4)) == F(8,3)


def finite_pack():
    count=0
    delta=F(1,4**4)
    for pi in permutations(range(4)):
        for y in product((0,1),repeat=4):
            raw=[585*delta*(2*pi[s]+y[s]) for s in range(4)]
            out=rnd(sum(8**s*raw[s] for s in range(4))/585,delta)/delta
            assert out.denominator==1
            v=int(out); recovered={}
            for _ in range(4):
                digit=v%8;v//=8
                recovered[digit//2]=digit%2
            assert v==0 and all(recovered[pi[s]]==y[s] for s in range(4))
            count+=1
    assert count==384


def packet(a, bits, t):
    A=t*a
    B=[t*q for q in bits]
    ds=[min(q,A-q) for q in B]
    v=min(1,max(0,A-4*sum(ds)-F(1,8)))
    c=tuple(min(v,max(0,2*q-A)) for q in B)
    return v,c


def score(packet_, label):
    v,c=packet_
    e=sum(c[i] if bit==0 else v-c[i] for i,bit in enumerate(label))
    b=c[-1]
    return max(0,b-e-F(1,4))-max(0,v-b-e-F(1,4))


def recovery_certificates():
    # General weighted active packets, including neutral mass and
    # collisions. Tiny exact rational nuisance weights and deterministic
    # fixed-grid rounding. The certificates check no invented bit vector.
    delta=F(1,4096)
    words=list(product((0,1),repeat=3))
    count=0
    for left,right in product(words,repeat=2):
        for active in ((0,0),(1,0),(0,1),(1,1)):
            for w1,w2 in product((F(1),F(1,7),F(1,4096)),repeat=2):
                for neutral in (0,1,7):
                    Z=w1+w2+neutral
                    if not Z: continue
                    a=(w1*active[0]+w2*active[1])/Z
                    bits=[(w1*active[0]*left[j]+w2*active[1]*right[j])/Z
                          for j in range(3)]
                    for rounded in (False,True):
                        aa=rnd(a,delta) if rounded else a
                        bb=[rnd(x,delta) for x in bits] if rounded else bits
                        v,c=packet(aa,bb,2+neutral)
                        assert all(q in (0,v) for q in c)
                        if v:
                            pat=tuple(int(q==v) for q in c)
                            assert pat in [w for w,flag in zip((left,right),active) if flag]
                            for u in product((0,1),repeat=2):
                                y=score((v,c),u)
                                assert (y==0 if u!=pat[:-1] else y>=0 if pat[-1] else y<=0)
                        count+=1
    # A target has extremely small absolute weight but strong relative
    # agreement. Exact model plus both-stage rounding.
    for t in (16,64,256):
        tiny=F(1,t**5)
        delta=F(1,t**4)
        for bits in words:
            Z=t-1+tiny
            A=(1+tiny)/Z
            B=[(v+tiny*(1-v))/Z for v in bits]
            for rounded in (False,True):
                v,c=packet(rnd(A,delta) if rounded else A,
                           [rnd(z,delta) for z in B] if rounded else B,t)
                assert v>F(3,4)
                assert c==tuple(v*x for x in bits)
                assert score((v,c),bits[:-1])*(2*bits[-1]-1)>0
    assert count==13824


def directory():
    # Exhaust all permutations/payloads for T=4, two axes sampled
    # independently through a deterministic seed bank. Tags and masses
    # match Theorem A (rational nuisance surrogate, not decimal exp).
    T=4; m=2; S=4
    lengths=[2,1,1]
    bounds=[0,2,3,4]
    block=[0,0,1,2]
    assert sum(lengths)==T and all(lengths[i]<=2*lengths[i+1] for i in range(m))
    # Public slot tables (all functions in tiny case); exhaustive
    # per-pair collision counts.
    slot_tables=list(product(range(S),repeat=T))
    for u in range(T):
        for v in range(u+1,T):
            assert sum(h[u]==h[v] for h in slot_tables)*S==len(slot_tables)
    # Bijective public bucket maps, with bucket-size preimage count.
    for h in permutations(range(T)):
        for B in (1,2,4):
            assert all(sum(x%B==v for x in h)==T//B for v in range(B))
    randomizer=random.Random(26)
    cases=0
    tiny=F(1,1<<20);delta=F(1,1<<12)
    for pi in permutations(range(T)):
        for bits in product((0,1),repeat=T):
            axes=(pi,tuple(reversed(pi)))
            ys=(bits,tuple(1-b for b in bits))
            hs=[randomizer.sample(range(T),T) for _ in range(2)]
            slots=[randomizer.choice(slot_tables) for _ in range(2)]
            arc={}
            for t in range(T):
                l=block[t]
                if not l: continue
                for j,r in product(range(2),range(S)):
                    active=[int(slots[j][axes[j][s]]==r) for s in range(t+1)]
                    tag=lambda s: (block[s],hs[j][axes[j][s]]%lengths[block[s]+1]) if block[s]<m else (-1,0)
                    qtag=(l-1,t-bounds[l])
                    weights=[F(1) if not active[s] or tag(s)==qtag else tiny
                             for s in range(t+1)]
                    Z=sum(weights)
                    ws=[tuple((axes[j][s]>>k)&1 for k in range(m))+(ys[j][s],)
                        for s in range(t+1)]
                    aa=sum(v*a for v,a in zip(weights,active))/Z
                    bb=[sum(weights[s]*active[s]*ws[s][k] for s in range(t+1))/Z
                        for k in range(m+1)]
                    v,c=packet(rnd(aa,delta),[rnd(x,delta) for x in bb],t+1)
                    if v: assert tuple(int(q==v) for q in c) in [ws[s] for s in range(t+1) if active[s]]
                    arc[t,j,r]=(v,c)
            for j,u in product(range(2),range(T)):
                i=axes[j].index(u);l=block[i];r=slots[j][u]
                label=tuple((u>>k)&1 for k in range(m))
                vals=[score(arc[bounds[h+1]+hs[j][u]%lengths[h+1],j,r],label)
                      for h in range(m)]
                last=axes[j][-1]
                raw=(F(1),tuple(F((last>>k)&1) for k in range(m))+(F(ys[j][-1]),))
                vals.append(score(raw,label))
                result=sum(vals)*(2*ys[j][i]-1)
                assert result>=0  # never an incorrect-sign contribution
                if l==m or all(s==i or block[s]!=l or
                      slots[j][axes[j][s]]!=r or
                      hs[j][axes[j][s]]%lengths[l+1]!=hs[j][u]%lengths[l+1]
                      for s in range(T)):
                    assert result>0
                cases+=1
    assert cases==384*8


def dense_cut_certificate():
    # Exact nonuniform dense-mass addressing matrix, using a rational
    # exponential base at finite size. Matched tag exponent = 1;
    # neutral columns also have exponent = 1, active off-tags are tiny.
    N=16
    tags=tuple(range(4))
    keys=[None]*12+list(tags)
    E=[[F(1) if z is None else F(1,2**(12*(q^z).bit_count()))
        for z in keys] for q in tags]
    W=[[v/sum(row) for v in row] for row in E]
    assert all(max(row)<=F(1,12) for row in W)
    A=[row[-4:] for row in W]
    assert det(A)>0
    assert all(A[i][i]>=F(1,N) for i in range(4))
    err2=sum(A[i][j]**2 for i in range(4) for j in range(4) if i!=j)
    assert err2<F(1,2*N)**2
    # Rounded-weight exact multiply/accumulate, no false label.
    t=64;delta=F(1,t**4);tiny=F(1,t**5);Q=F(1,t**8)
    exponents=[F(1)]*(t-1)+[tiny]
    weights=[rnd(v/sum(exponents),Q) for v in exponents]
    for target in product((0,1),repeat=4):
        a=weights[-2]+weights[-1]
        b=[weights[-2]*q+weights[-1]*(1-q) for q in target]
        v,c=packet(rnd(a,delta),[rnd(x,delta) for x in b],t)
        assert v>F(3,4) and c==tuple(v*q for q in target)


def surrogate_certificates():
    # Exact rational factorization, state feature rounding and denominator
    # evaluation. Compare direct polynomial evaluation with lattice state.
    a=(F(3,4),F(-2,5))
    bs=[(F(1,3),F(-2,7)),(F(-3,5),F(5,8)),(F(4,9),F(1,7))]
    v=(4,-7,9);d=6;Q=256
    exps=[(i,j) for i in range(d) for j in range(d-i)]
    coeff=[a[0]**i*a[1]**j/F(factorial(i)*factorial(j)) for i,j in exps]
    source=[[rnd(x**i*y**j,F(1,Q)) for i,j in exps] for x,y in bs]
    for x,y in bs:
        assert sum(c*x**i*y**j for c,(i,j) in zip(coeff,exps))==sum(
            (a[0]*x+a[1]*y)**j/F(factorial(j)) for j in range(d))
    for t in range(1,4):
        z=[sum(source[s][j] for s in range(t)) for j in range(len(exps))]
        val=[sum(source[s][j]*v[s] for s in range(t)) for j in range(len(exps))]
        E=[sum(c*x for c,x in zip(coeff,row)) for row in source[:t]]
        assert sum(c*zj for c,zj in zip(coeff,z))==sum(E)
        assert sum(c*x for c,x in zip(coeff,val))/sum(E)==sum(
            E[s]*v[s] for s in range(t))/sum(E)
    # Tie repair: arbitrary (cell-dependent) tie-up convention.
    eta=F(1,64)
    for k in range(-3,4):
        for off in (F(0),-2*eta,2*eta,-eta/2,eta/2):
            y=F(k)+F(1,2)+off
            for e in (-eta/32,F(0),eta/32):
                yp=y+e
                j=yp.numerator//yp.denominator
                bd=F(j)+F(1,2)
                rule=lambda z: rnd(z,ties_up=(z.numerator//z.denominator)%2==0)
                est=rule(bd) if abs(yp-bd)<=eta/8 else rule(yp)
                if off==0 or abs(off)>eta: assert est==rule(y)
    # Explicit strict-nonzero cliff witness: small approximation can
    # change exact rounding even with positive, nearly uniform weights.
    eps=F(1,2**30)
    assert rnd(F(1,2)+eps)!=rnd(F(1,2)-eps)


def constants():
    S=256;m=96;T=1<<m;p=10*m+32;w=m+1
    assert 8*S*S*m**3*128<T
    assert (17**8)<2*16**8
    assert 5*(2*m-1)>0
    assert F(46*(2*m-1),16)>5*m
    assert F(94*(2*m-1),16)>11*m
    assert (w+1)*2*F(1,T**3)<F(1,32)
    assert 1-F(1,T**3)-4*w*3*F(1,T**3)-F(1,8)>F(3,4)
    assert (2*m+2)*(F(1,T**10)+F(T,2*T**8)+F(1,2*T**4))<F(1,8)
    assert 16*(w+1)*T<T**6
    assert 2**p>T**10
    assert F(1,T)-F(1,T**4)>F(1,2*T)
    # Check the explicit power/exponent comparison symbolically,
    # avoiding enormous allocated b or Taylor vectors.
    m=32768; j=m//64; r=ceil_log(m)
    assert j>ceil_log(10000*m)
    assert 9*8*6*3<2**11
    b_log=29+3*j+12*r
    assert b_log<m
    assert 28>=16+11
    assert 11*m+b_log+3<1<<j
    s_log=32+3*j+17*r
    assert 4+m+s_log+10*m+32+3<1<<j
    assert 345+53*r+9*j<m
    # Eq. (9): multiply the constants and powers, including
    # floor/k, binomial-band, and the extra (en/k) term.
    assert 5+23+32+4+(5+53+29+80)+59+200<=600
    assert 60+17+37+(75+12+240)+75<=550
    assert 3+3+3+3==12
    assert 604+550*r+12*j<m
    assert b_log+80+240*r+53+3*j+75*r+5<m
    # Dyadic-interval monotonic bounds for all larger m:
    # powers m^e grow slower than 2^(c m); derivative bound ln 2 >1/2.
    assert 2*550 < (1-F(12,64))*m
    assert 2*53 < (1-F(9,64))*m
    m=131072;R=ceil_log(m)
    assert 47+10*R<m//64
    assert 20<m//64
    # Algebraic constants for actual ratio bound and integer precision.
    assert 401+200+11+1+5<10000


def main():
    geometry()
    finite_pack()
    recovery_certificates()
    directory()
    dense_cut_certificate()
    surrogate_certificates()
    constants()
    print("Phase 26: PASS — exact rank, density, no-invention packets, shrinking-block directory, lattice surrogate, ties, constants")


if __name__ == "__main__":
    main()
