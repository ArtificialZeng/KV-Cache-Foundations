#!/usr/bin/env python3
"""Phase 27 exact certificates. Standard library; rational arithmetic only."""
from fractions import Fraction as F
from itertools import permutations, product
from math import comb
import random


def rnd(x, delta=F(1)):
    y=x/delta
    a=y.numerator//y.denominator
    return delta*(a+int(y-a>=F(1,2)))


def ceil_log(x):
    return (x-1).bit_length()


def d2(a,b):
    return sum((x-y)**2 for x,y in zip(a,b))


def determinant(a):
    a=[list(map(F,row)) for row in a]
    v=F(1)
    for i in range(len(a)):
        j=next((j for j in range(i,len(a)) if a[j][i]),None)
        if j is None: return 0
        if j!=i:
            a[j],a[i]=a[i],a[j];v=-v
        p=a[i][i];v*=p
        for j in range(i+1,len(a)):
            k=a[j][i]/p
            for l in range(i+1,len(a)): a[j][l]-=k*a[i][l]
            a[j][i]=0
    return v


def arithmetic_kernel():
    A=tuple(F(i,2) for i in (-3,-1,1,3))
    words=list(product(A,repeat=2))
    for v in words:
        Dmax=sum((abs(x)+F(3,2))**2 for x in v)
        assert Dmax.denominator==1
        E=1<<int(Dmax-len(v))
        Ds=[]
        for c in words:
            D=d2(v,c)
            assert D.denominator==1 and 0<=D<=Dmax
            assert D==sum(x*x for x in v)+sum(x*x for x in c)-2*sum(x*y for x,y in zip(v,c))
            assert ((1<<int(D))%2)==(c==v)
            Ds.append(int(D))
        assert max(Ds)==Dmax
        assert E<=1<<int(Dmax)
        # Normalized rounded numerator and sentinel recovery in a toy
        # exact exponent cube. Here T=256 gives generous precision.
        T=256;W=T**4;Delta=F(1,T**4)
        Q=F(1,T**8)
        for mask in (0,1,5,0xBEEF,(1<<len(words))-1):
            z=[1<<d for d in Ds]
            Z=E+sum(z)
            N=sum(z[i] for i in range(len(z)) if (mask>>i)&1)
            for quantized in (False,True):
                if quantized:
                    ae=rnd(F(E,Z),Q);ne=sum(rnd(F(z[i],Z),Q) for i in range(len(z)) if (mask>>i)&1)
                else:
                    ae=F(E,Z);ne=F(N,Z)
                a=rnd(W*ae,Delta)/W
                b=rnd(W*ne,Delta)/W
                Zr=rnd(E/a)
                Nr=rnd(Zr*b)
                assert Zr==Z and Nr==N
                i=words.index(v)
                assert Nr%2==(mask>>i)&1
    # Symmetric first-tag set: selecting negative-query rows obtains a
    # positive Gram matrix after diagonal scaling.
    codes=list(product((F(-1,2),F(1,2)),repeat=2))
    mat=[[1<<int(d2(tuple(-x for x in a),b)) for b in codes] for a in codes]
    assert determinant(mat)>0
    # All leading principal minors (Sylvester finite certificate).
    for r in range(1,len(codes)+1):
        assert determinant([row[:r] for row in mat[:r]])>0


def layout(m):
    T=1<<m
    n=4*((m//2-2)//4)
    U=1<<(2*n); R=T//U
    lens=[T>>r for r in range(1,m+1)]+[1]
    buckets=[max(1,l//R) for l in lens[1:]]
    assert len(buckets)==m and sum(lens)==T
    return n,U,R,lens,buckets


def directory_screen():
    # Exact toy T=16, n=2, M=4 (dimension audit separately at m>=96).
    # This intentionally tests arithmetic logic not asymptotics.
    rng=random.Random(2701)
    T=16;m=4;n=2;S=8
    A=tuple(F(i,2) for i in (-3,-1,1,3))
    lens=[8,4,2,1,1]
    start=[0,8,12,14,15,16]
    buckets=[4,2,1,1]
    block=[next(j for j in range(len(lens)) if start[j]<=i<start[j+1]) for i in range(T)]
    tags=[(l,v) for l,b in enumerate(buckets) for v in range(b)]+[(-1,0)]
    cs=list(product(A,repeat=n))
    first=[c for c in cs if all(abs(x)==F(1,2) for x in c)]
    assert len(first)==4
    Delta=F(1,T**4);W=T**4
    count=0
    for trial in range(12):
        axes=[rng.sample(range(T),T) for _ in range(4)]
        ys=[[rng.randrange(2) for _ in range(T)] for _ in range(4)]
        hs=[rng.sample(range(T),T) for _ in axes]
        slots=[[rng.randrange(S) for _ in range(T)] for _ in axes]
        fc=first[:];rng.shuffle(fc)
        codec=dict(zip(tags,fc+[c for c in cs if c not in first]))
        arc={}
        for l,B in enumerate(buckets):
            for v in range(B):
                t=start[l+1]+v
                for j in range(4):
                    target=codec[l,v]
                    E=1<<int(sum((abs(x)+F(3,2))**2 for x in target)-n)
                    def tag(s):
                        g=block[s]
                        return (g,hs[j][axes[j][s]]%buckets[g]) if g<m else (-1,0)
                    ws=[0]+[1<<int(d2(target,codec[tag(s)])) for s in range(1,t+1)]
                    Z=E+sum(ws)
                    ar=rnd(W*F(E,Z),Delta)/W
                    assert rnd(E/ar)==Z
                    for r in range(S):
                        masks=[tuple([1]+[(axes[j][s]>>i)&1 for i in range(m)]+[ys[j][s]])
                               if s and slots[j][axes[j][s]]==r else (0,)*(m+2)
                               for s in range(t+1)]
                        out=[]
                        for i in range(m+2):
                            N=sum(ws[s]*masks[s][i] for s in range(t+1))
                            b=rnd(W*F(N,Z),Delta)/W
                            Nr=rnd(Z*b)
                            assert Nr==N
                            out.append(int(Nr)%2)
                        want=[0]*(m+2)
                        for s in range(1,t+1):
                            if tag(s)==(l,v):
                                want=[a^b for a,b in zip(want,masks[s])]
                        assert out==want
                        arc[t,j,r]=tuple(out)
        for j,u in product(range(4),range(T)):
            i=axes[j].index(u);slot=slots[j][u]
            bad=any(s not in (0,i,T-1) and hs[j][axes[j][s]]%buckets[block[s]]==hs[j][u]%buckets[block[s]]
                    and slots[j][axes[j][s]]==slot for s in range(T))
            answers=[]
            for l,B in enumerate(buckets):
                packet=arc[start[l+1]+hs[j][u]%B,j,slot]
                if packet[0] and sum(packet[1+b]<<b for b in range(m))==u:
                    answers.append(packet[-1])
            for s in (0,T-1):
                if axes[j][s]==u: answers.append(ys[j][s])
            if not bad: assert answers==[ys[j][i]]
            count+=1
    assert count==12*4*16


def packet(A,B):
    ds=[min(x,A-x) for x in B]
    v=min(1,max(0,A-4*sum(ds)-F(1,8)))
    return v,tuple(min(v,max(0,2*x-A)) for x in B)


def relu_certificate():
    # Phase 27 relative recovery even where t/Z is very large.
    for t in (32,256,1024):
        E=F(1,t**2)
        delta=F(1,t**4)
        for target in product((0,1),repeat=4):
            for Z in (1+E,F(t//2),F(t)):
                A=F(t)*(1+E)/Z
                B=[t*(x+E*(1-x))/Z for x in target]
                for rounded in (False,True):
                    av=t*rnd(A/t,delta) if rounded else A
                    bv=[t*rnd(x/t,delta) if rounded else x for x in B]
                    v,c=packet(av,bv)
                    assert v>F(3,4)
                    assert c==tuple(v*x for x in target)
    words=[(a,b) for a,b in product((-3,-1,1,3),repeat=2) if a*a+b*b==10]
    assert len(words)==8 and min(d2(x,y) for x in words for y in words if x!=y)==4
    assert F(39,32)**3<2
    m=256;g=(m-1)//2
    assert 24*m<49*g and F(9*g,4)>m
    T=1<<m
    assert 4*(m+1)*F(3,4)**m<F(1,32)
    assert (4*(m+1)+1)/F(T**3)<F(1,32)
    assert (2*m+2)*(F(1,T**10)+F(1,2*T**4))<F(1,8)
    assert T*F(3,8)**m<F(1,2)


def hypercube_screens():
    rng=random.Random(27)
    for T in (4,8,16):
        m=T.bit_length()-1;k=m-1;N=T//2
        # Exact negative-temperature hypercube kernel, Walsh certificate.
        cube=[[1<<(x^y).bit_count() for y in range(N)] for x in range(N)]
        for mask in range(N):
            eig=3**(k-mask.bit_count())*(-1)**mask.bit_count()
            u=[(-1)**((mask&x).bit_count()) for x in range(N)]
            assert all(sum(cube[x][y]*u[y] for y in range(N))==eig*u[x] for x in range(N))
        p=[[F(v,3**k) for v in row] for row in cube]
        assert sum(v*v for row in p for v in row)==F(10,9)**k
        assert max(v for row in p for v in row)==F(2,3)**k
        # Every payload configuration for the small rational cube:
        # parity extracts the matching position through all dense weights.
        for payload in product((0,1),repeat=N):
            assert all(sum(cube[x][s]*payload[s] for s in range(N))%2==payload[x] for x in range(N))
        # Low residue localization, with negative numerator words.
        for r in range(1,k+2):
            mod=1<<r
            for sample in range(20):
                vals=[rng.randrange(-20,21) for _ in range(T)]
                for t in range(N,T):
                    x=t%N
                    full=sum((1<<((x^(s%N)).bit_count()))*vals[s] for s in range(t+1))
                    trunc=sum((1<<((x^(s%N)).bit_count()))*vals[s] for s in range(t+1)
                              if (x^(s%N)).bit_count()<r)
                    assert full%mod==trunc%mod
        # Finite full-prefix packing attempt (two axes). Uses linear in
        # T words asymptotically, not an architectural escape.
        cases=list(permutations(range(T))) if T==4 else [rng.sample(range(T),T) for _ in range(24)]
        word_records=max(1,5*m//(m+1))
        Delta=F(1,T**4);pbits=10*m+32
        x=N-1
        weights=[1<<((x^(s%N)).bit_count()) for s in range(T)]
        Z=sum(weights)
        for pi in cases:
            axes=(pi,tuple(reversed(pi)))
            payloads=[[rng.randrange(2) for _ in range(T)] for _ in axes]
            for j in range(2):
                recovered={}
                for a in range(0,T,word_records):
                    rows=range(a,min(a+word_records,T))
                    raw_int=[Z*(1<<(k-((x^(s%N)).bit_count())))*
                             ((2*axes[j][s]+payloads[j][s])<<((m+1)*(s-a))) for s in rows]
                    assert max(raw_int)<(1<<(pbits-1))
                    out=rnd(Delta*sum(weights[s]*v for s,v in zip(rows,raw_int))/Z,Delta)/Delta
                    assert out.denominator==1 and int(out)%(1<<k)==0
                    packed=int(out)>>k
                    for s in rows:
                        digit=packed&((1<<(m+1))-1);packed>>=m+1
                        recovered[digit//2]=digit%2
                    assert packed==0
                assert all(recovered[axes[j][s]]==payloads[j][s] for s in range(T))


def constants():
    for m in (96,97,98,100,255,256,511,32768):
        n,U,R,lens,B=layout(m);T=1<<m
        assert n%4==0 and 2*n>=m-12 and 2*(n+2)<=m
        assert 4*(n+2)<=2*m and R<=4096
        assert B[0]==U//4 and sum(B)+1<=U
        assert all(L<=2*R*b for L,b in zip(lens,B))
        S=1<<ceil_log(256*m*R)
        assert S<=512*m*R and F(2*m*R,S)<=F(1,128)
        assert 2+10*n<=7*m and 1+9*n<=F(11*m,2)
        assert F(2,T)<F(1,2) and T*T<T**3
        Zmax=T*(1<<(9*n))
        assert F(16*m*Zmax,T**8)+F(2,T)<F(1,2)
        assert F(8*m*Zmax,T**8)+F(Zmax,T**7)<F(1,2)
        assert 8*m+2<10*m+32 and 6*m+1<10*m+32
        assert 2*9*n<100*m*2
    # Mass-density exponent and binomial lower count.
    m=32768;n=layout(m)[0];k=(n-2)//256
    assert k>=63 and 3*k>21
    assert comb(n-2,k)>=1<<(8*k)
    assert 16*2**(4*k)<2**(8*k)
    assert F(3,16)*F(10,9)**5>0
    # Tag selectors: elementary example bounds.
    assert 801<2**10 and 256>6*(10+8)
    assert F(9,10)*8-1>F(16,3)
    # Phase 24/25 direct directory bound, m=2048.
    m=2048;r=ceil_log(m);lamlog=m//8
    assert 294+43*r < 5*m//8
    assert 30+225+9+18+3+8+1==294
    # Pivot basis overhead bounded by lambda for the prescribed widths.
    assert 4+m+3+5*r+10*m+32+3 < (1<<lamlog)
    # ReLU tensor allocation constants, for arbitrary rank suffix probes.
    m=32768;r=ceil_log(m)
    assert 200*9<2**11
    assert 5+25+3+7+5+26+199+6+26+200<=520
    assert 80+5+54+83+720+83<=1030
    assert 524+1030*r<m
    assert 199+720*r+26+83*r+5<m
    # Exact residue-ball bound: (1+1/256)^128 <2.
    assert F(257,256)**128<2
    for m in (256,512,1024,8192):
        k=m-1;r=m//256
        # Compare integers without representing irrational T exponents.
        ball=sum(comb(k,j) for j in range(r))
        assert ball**128 <= 1<<(5*m)
    m=8192;r=ceil_log(m)
    assert 312+50*r < 65*m//128
    assert 30+225+9+12+11+8+17==312
    assert 5+23+11+4+5+24+17+80+6+24+200<=450
    assert 60+12+37+63+14+240+63<=500
    assert 454+500*r < 113*m//128
    # Continuous monotonicity after thresholds, ln2>1/2.
    assert 2*500<F(113,128)*m
    assert 2*50<F(65,128)*m
    assert 2*1030<32768


def main():
    arithmetic_kernel()
    directory_screen()
    relu_certificate()
    hypercube_screens()
    constants()
    print("Phase 27: PASS — common-bank parity routing, finite-word normalization, relative ReLU, hypercube residues, tag and allocation bounds")


if __name__=="__main__":
    main()
