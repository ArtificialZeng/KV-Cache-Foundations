#!/usr/bin/env python3
"""Phase 30: exact mixed-radix service, DAG, transcript, and bounds."""
from fractions import Fraction as F
from itertools import product, permutations, combinations
from collections import Counter, defaultdict
import random


def ceil_log(n):
    return (n-1).bit_length()


def pow2ceil(n):
    return 1<<ceil_log(n)


def layout(m, rb=None):
    rb=m.bit_length()-1 if rb is None else rb
    q=(m-3+rb-1)//rb
    B=[1<<min((l+1)*rb,m-3) for l in range(q)]
    return B


def dependencies(C,J,refs,target):
    # Refs are (raw_or_archive, source); own raw included conservatively.
    sets=[]
    for t in range(C*J):
        g={t} if t//C==target else set()
        for kind,s in refs[t]:
            assert s<=t
            if kind=="r":
                if s//C==target:g.add(s)
            else:
                assert s//C<t//C
                g|=sets[s]
        sets.append(g)
    return sets


def dag_and_freeze():
    # Fan-in 2 inclusive of own raw, but unbounded forward influence.
    C=32;J=2;T=C*J
    refs=[[] if t<C else [("a",0)] for t in range(T)]
    ds=dependencies(C,J,refs,0)
    assert sum(0 in S for S in ds)==C+1>2**J
    assert all(len(S)<=2**(t//C+1) for t,S in enumerate(ds))
    # Exact ancestry growth with a binary tree over committed chunks.
    Fmax=2;J=5;C=32;T=J*C
    # Two predecessor copies plus own conservative reference
    refs=[[] if t<C else [("a", (t//C-1)*C+(2*(t%C))%C),
                           ("a",(t//C-1)*C+(2*(t%C)+1)%C)] for t in range(T)]
    ds=dependencies(C,J,refs,0)
    for j in range(J):
        assert len(ds[j*C])==min(C,Fmax**j)
    for j in range(J):
        assert all(len(ds[t])<=3**(j+1) for t in range(j*C,(j+1)*C))
    # Exact seam reconstruction: known earlier archive + previous raw.
    def run(raw,C):
        out=[]
        for t,x in enumerate(raw):
            c=t//C
            if c==0:y=x
            else:
                s=(c-1)*C+(t%C)
                y=F(raw[s]+out[s],2)  # preceding seam
                if c>=2:y+=out[(c-2)*C]
            out.append((x+y)**2)
        return out
    C=4;J=3
    pref=list(range(2*C))
    variants=[pref+list(z) for z in permutations(range(8,12))]
    a=run(variants[0],C)
    for z in variants[1:]:
        b=run(z,C)
        assert b[:2*C]==a[:2*C]
        assert [F(z[s]+b[s],2) for s in range(C,2*C)]==[
            F(variants[0][s]+a[s],2) for s in range(C,2*C)]
    # Earlier target changes later committed values despite frozen later raw.
    p=list(range(12));q=p[:];q[0],q[1]=q[1],q[0]
    assert p[C:]==q[C:] and run(p,C)[C:]!=run(q,C)[C:]


def hash_certificate():
    # 3-bit labels, 2-bit affine output, exact three-wise law.
    funcs=[]
    for mat in product(range(8),repeat=2):
        for off in range(4):
            funcs.append([off^sum((((v&x).bit_count()&1)<<j) for j,v in enumerate(mat))
                         for x in range(8)])
    for x,y,z in combinations(range(8),3):
        cnt=Counter((f[x],f[y],f[z]) for f in funcs)
        assert len(cnt)==64 and set(cnt.values())=={4}


def tiny_two_chunks():
    # C raw references per second-chunk directory; finite toy escape,
    # not a polylog fixed-head asymptotic at C=T/2.
    rng=random.Random(300)
    for C in (2,4,8):
        T=2*C;M=2
        for _ in range(7):
            ps=[rng.sample(range(T),T) for _ in range(M)]
            ys=[[rng.randrange(2) for _ in range(T)] for _ in range(M)]
            pages=[[(j,ps[j][s],ys[j][s]) for s in range(C) for j in range(M)
                    if ps[j][s]%C==v] for v in range(C)]
            assert max(map(len,pages))<=2*M
            for j in range(M):
                for s in range(C):
                    u=ps[j][s]
                    assert [y for a,b,y in pages[u%C] if (a,b)==(j,u)]==[ys[j][s]]


def directory_screen(T,C,rb,seed,K=3):
    m=T.bit_length()-1;B=layout(m,rb);q=len(B);R=1<<rb
    delays=[2*b+2*(l+1)*C for l,b in enumerate(B)]
    rng=random.Random(seed);M=2
    ps=[rng.sample(range(T),T) for _ in range(M)]
    yp=[rng.randrange(2) for _ in range(T)]
    ys=[yp[:] if seed%2 else [rng.randrange(2) for _ in range(T)] for _ in range(M)]
    mat=[rng.randrange(1<<(m+1)) for _ in range(m)]
    off=rng.randrange(T)
    def hash_(j,u):
        z=j*T+u
        return off^sum((((row&z).bit_count()&1)<<i) for i,row in enumerate(mat))
    raw=[[(j,ps[j][s],ys[j][s]) for j in range(M)] for s in range(T)]
    pages={}
    for t in range(T):
        for l,b in enumerate(B):
            D=delays[l]
            if t<D:continue
            u=((t-D)//b)*b;v=(t-D)%b
            assert u+b<=T
            if l==0:
                assert t-(u+b-1)>2*C
                cand=[rec for s in range(u,u+b) for rec in raw[s]]
            else:
                prev=B[l-1];cand=[]
                for child in range(b//prev):
                    start=u+child*prev;w=v%prev
                    tc=start+delays[l-1]+w
                    assert t-tc>=2*C+1 and tc//C<=t//C-2
                    cand+=pages[(l-1,start,w)]
            out=[e for e in cand if hash_(e[0],e[1])%b==v][:K]
            assert len(out)==len(set(out))
            assert all(e in [rec for s in range(u,u+b) for rec in raw[s]] for e in out)
            pages[l,u,v]=out
    horizon=T-2*q*C
    if horizon<3*B[0]:
        return 0
    P=B[0]*((horizon-2*B[0])//B[0])
    cover=[]
    def visit(l,u):
        b=B[l]
        if u>=P:return
        if u+b<=P and u+3*b<=horizon:
            cover.append((l,u));return
        assert l>0
        for z in range(b//B[l-1]):visit(l-1,u+z*B[l-1])
    for u in range(0,T,B[-1]):visit(q-1,u)
    assert sum(B[l] for l,u in cover)==P
    assert len(cover)<=8+4*R*(q-1)
    inv={s:(l,u) for l,u in cover for s in range(u,u+B[l])}
    assert sorted(inv)==list(range(P))
    targets=0
    for s in range(P):
        l,u=inv[s];b=B[l]
        for e in raw[s]:
            j,label,y=e
            v=hash_(j,label)%b
            available=pages[l,u,v]
            safe=True
            for r in range(l+1):
                z=B[r];start=(s//z)*z;bucket=hash_(j,label)%z
                actual=sum(hash_(a,b0)%z==bucket for t in range(start,start+z)
                           for a,b0,_ in raw[t])
                if actual>K:safe=False
            matches=[yy for jj,uu,yy in available if (jj,uu)==(j,label)]
            assert len(matches)<=1 and (not matches or matches==[y])
            if safe:assert matches==[y]
            targets+=1
    # Entire first-half four roots if delay bound sufficient.
    if J_ok(T,C,q):
        assert P>=T//2 and B[-1]==T//8
        for u in range(0,T//2,B[-1]):
            assert u+delays[-1]+B[-1]<=T
            assert all((q-1,u,v) in pages for v in range(B[-1]))
    return targets


def J_ok(T,C,q):
    return T//C>=16*q


def transcript_rectangles():
    # Two independent five-bit blocks; adaptive exact summary messages.
    # First summary contains first-two-bit sums. Second contribution
    # uses an earlier global sum and a local third bit. Each block
    # sends 2+1 bits; the last two bits are free.
    b=5;U=list(product((0,1),repeat=b))
    def trans(z1,z2,lab=(0,1)):
        a=(z1[0]+z1[1],z2[0]+z2[1])
        S=sum(a)
        v=((z1[2]+S+lab[0])%2,(z2[2]+S+lab[1])%2)
        return a+v
    for labs in ((0,1),(1,1)):
        fibers=defaultdict(list)
        for x,y in product(U,repeat=2):fibers[trans(x,y,labs)].append((x,y))
        total=len(U)**2
        for g in (0,1):
            weighted_product=1
            for tau,inside in fibers.items():
                fs=[sorted({z[i] for z in inside}) for i in (0,1)]
                assert len(inside)==len(fs[0])*len(fs[1])
                assert set(inside)==set(product(*fs))
                # reconstruct own fiber from transcript and own label
                S=sum(tau[:2])
                local=[z for z in U if z[0]+z[1]==tau[g]
                       and (z[2]+S+labs[g])%2==tau[2+g]]
                assert set(local)==set(fs[g])
                weighted_product*=len(fs[g])**len(inside)
                # Involution pairs free bits; every orientation of
                # independently chosen paired endpoints preserves transcript.
                def alt(z):
                    x=list(z)
                    x[3]=1-x[3];x[4]=1-x[4]
                    if x[0]+x[1]==1:x[0],x[1]=1-x[0],1-x[1]
                    return tuple(x)
                for i in (0,1):
                    assert {alt(z) for z in fs[i]}==set(fs[i])
                for x,y in inside:
                    for xx,yy in product((x,alt(x)),(y,alt(y))):
                        assert trans(xx,yy,labs)==tau
            # Exact product-of-cardinalities certificate for expected
            # entropy deficit b-E log2 |fiber| <= own 3-bit length.
            assert (1<<(b*total))<=weighted_product*(1<<(3*total))
    # Raw increments alone cannot reset nonlinear committed archive state.
    # Each pair has fixed sum one; the writer preserves first bit only.
    vals={}
    for a,b in product((0,1),repeat=2):
        assert sum((a,1-a))==sum((b,1-b))==1
        vals[a,b]=(a+b)**2
    assert vals[1,1]-vals[1,0]-vals[0,1]+vals[0,0]==2


def constants():
    for m in (96,97,128,1024,65536):
        T=1<<m;rb=m.bit_length()-1;R=1<<rb
        B=layout(m);q=len(B)
        assert B[0]==R and B[-1]==T//8 and q<=m//2
        assert all(2<=y//x<=R and y%x==0 for x,y in zip(B,B[1:]))
        J=pow2ceil(16*q);C=T//J
        assert 16*q<=J<32*q and J<T and C>=2
        D=[2*b+2*(l+1)*C for l,b in enumerate(B)]
        assert D[0]-B[0]+1>2*C
        assert all(D[l]-B[l]-D[l-1]+1>=2*C+1 for l in range(1,q))
        assert T//2+2*B[-1]+2*q*C<=7*T//8
        assert R*q<=m*m
        C=pow2ceil(m**6)
        assert C<=2*m**6 and C<T
        assert 8+4*R*(q-1)+2*q*C+3*R<8*m**7
        assert 2*q*C+3*R<T//2
        M=m**3
        # ceil sqrt(64 M q) <=8 m^2 because q<=m
        K=M+1+8*m*m
        w=m+ceil_log(M)+2
        assert K+1<=2*m**3 and w<=2*m
        assert M*(m+1)+q*(K+1)*w<=5*m**5
    # Score gap and point-copy arithmetic at the stated threshold.
    m=96;T=1<<m
    assert 2*(47)*F(2*m,16)>11*m
    assert T*F(3,8)**(11*m)<F(1,T**10)
    assert F(1,T**10)+F(T,2*T**8)<F(1,2*T**4)
    # State message bits, b-choice upper bounds.
    m=2048;p=10*m+32
    W=m*m*(5*m**5+2*m)*(2*p+m+4)
    assert W<2**8*m**8
    for E in (0,1,8*m**7):
        b=pow2ceil(2**24*(E+1)*m**8)
        assert b>=2**16*(E+1)*W and b<=2**25*(E+1)*m**8
    # (11) and (13) product constants.
    assert 33+4+5+14+20==76
    assert 76+417+12+9==514
    assert 3+28+15==46
    assert 514+9==523 and 46+21==67
    assert 523+75==598 and 67+27==94
    assert 514+2+18==534 and 46+42==88
    assert 5+23+8+4+8+48+4+80+6==186
    assert 60+5+37+126+240==468
    assert 186+392+4<600
    # Conservative balanced-tail exclusions incl J_v<=m.
    assert 4096//2-1>598+97*12
    assert 32768//2-1>734+536*15
    assert 32768//2-1>598+11904+97*15
    assert 65536//2-1>734+11904+536*16
    # First-half J small, pure and E<=8m^7 hybrid.
    assert F(88,100)*4096>514+76*12
    assert F(88,100)*4096>601+124*12
    assert F(88,100)*16384>600+497*14
    assert F(88,100)*16384>745+572*14
    # derivative monotonicity with ln2>1/2.
    assert 2*572<F(88,100)*16384
    assert 2*97<4096//2


def main():
    dag_and_freeze()
    hash_certificate()
    tiny_two_chunks()
    total=0
    for T,C,rb in ((64,2,2),(256,4,2),(1024,8,3),(1024,16,3),(1024,4,3)):
        for seed in (30,31):
            total+=directory_screen(T,C,rb,seed)
    assert total>0
    transcript_rectangles()
    constants()
    print("Phase 30: PASS — mixed-radix service, tail freeze, DAG incidence, interactive transcript, chunk bounds")


if __name__=="__main__":
    main()
