#!/usr/bin/env python3
"""Exact targeted certificates for the Phase 4 sublog-depth directory.

Small analogues exercise placement, wildcard collection, branch filtering,
packet rounding, and both payload types. Real parameter constraints use
integers/rationals. No simulations are substituted for the proofs.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import isqrt, comb
from random import Random


def ceildiv(a,b):
    return (a+b-1)//b


def digit_partition(m):
    r=m.bit_length()-1
    k=(m//2)//r
    a,extra=divmod(m//2-r,k-1)
    ds=([r]+[a]*(k-1-extra)+[a+1]*extra)*2
    assert sum(ds)==m and sum(ds[:k])==m//2 and min(ds)==r
    assert max(ds)<=2*r
    return r,ds


def parameters(m):
    r,ds=digit_partition(m)
    ns=[2*x for x in ds]
    ns[-1]-=1
    H=len(ds)
    gaps=[191*(n//16+1)//2 for n in ns]
    assert all(G>=10*d for G,d in zip(gaps,ds))
    S=sum((1<<d)*F(10,27)**G for d,G in zip(ds,gaps))
    Fmax=1<<max(ds)
    E=2*Fmax*S+F(10,27)**min(gaps)
    assert S<F(1,2)
    assert 4*Fmax*(1<<(4*r))*E<F(1,4)
    k=max(k for k in range(1,2*m+1) if 4*Fmax*(1<<k)*E<F(1,4))
    b=1<<ds[0]
    M=m*m
    g=ceildiv(M,b)
    K=2*M
    w_page=ceildiv(m+2+(g-1).bit_length(),k)
    w_raw=ceildiv(m+2,k)
    V=K*w_page*sum(1<<d for d in ds[1:])+2*M*b*w_raw
    return ds,ns,gaps,k,V


def budgets():
    assert 2*F(10,27)**10<F(1,1<<13)
    # Hash union bound m*T*(17/28)^(4m) at first even m.
    assert 16*(1<<16)*F(17,28)**64<F(1,10**6)
    assert 2*F(17,28)**4<1
    assert 32*F(10,27)**5<1
    for m in list(range(16,66,2))+[80,96,128,256]:
        ds,ns,gaps,k,V=parameters(m)
        T=1<<m
        C=1<<(m//2)
        H=len(ds)
        r=min(ds)
        b=1<<ds[0]
        M=m*m
        h=4*H
        assert 2*b<=C and C%b==0
        assert 2+2*(H-2)+2*H-1<=h
        assert 1+2*(H-2)<=h//2 and 2*H-1<=h//2
        assert m*T*F(17,28)**(4*m)<F(1,10**6)
        assert 4*(1<<(5*m//2))*F(10,27)**(43*(2*m-1)//32)<F(1,2)
        assert 4*(1<<max(ds))*(1<<k)<T**10
        assert 4*b*T<T**10
        if m>=40:
            assert V<C
        if m>=64:
            assert max(ds)<=r+2
            assert V<=F(8*m**5,r*r)+F(2*m**4,r)
        print(f"m={m}: digits={H}, L={h}, packet_bits={k}, "
              f"value_width={V}, C={C} PASS")
    assert F(8*64**5,36)+F(2*64**4,6)<2**32


def rank(rows):
    basis={}
    for x in rows:
        while x:
            i=x.bit_length()-1
            if i in basis:
                x^=basis[i]
            else:
                basis[i]=x
                break
    return len(basis)


def fixed_code(bits,length,seed):
    rng=Random(seed)
    t=length//16
    for _ in range(100):
        rows=[rng.getrandbits(bits) for __ in range(length)]
        if all(rank(x for i,x in enumerate(rows) if i not in D)==bits
               for D in map(set,combinations(range(length),t))):
            return rows
    raise AssertionError("good public binary code not found")


def encode(a,rows):
    return tuple(1 if (a&r).bit_count()%2==0 else -1 for r in rows)


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def digits(t,ds):
    out=[]
    for d in ds:
        out.append(t&((1<<d)-1))
        t>>=d
    return tuple(out)


def pos(ds,ns,codes,t):
    return tuple(v for a,c in zip(digits(t,ds),codes)
                 for v in encode(a,c))+(0,)


def wildcard_geometry():
    for m in (16,20,24,32):
        ds,ns,gaps,k,V=parameters(m)
        H=len(ds)
        codes=[fixed_code(d,n,441+i+m) for i,(d,n) in enumerate(zip(ds,ns))]
        s=isqrt(48**2*2*m)
        assert s*s>F(191,4)**2*(2*m)
        for i in range(H):
            # exact digit margins, using a certified code matrix, not a
            # random distance assumption.
            for a,b in combinations(range(1<<ds[i]),2):
                deficit=ns[i]-dot(encode(a,codes[i]),encode(b,codes[i]))
                assert deficit>=2*(ns[i]//16+1)
                assert (s*deficit)**2>=(gaps[i]**2)*(2*m)
        # One free digit, all others fixed. Dummy tag zero.
        for free in range(H):
            q=tuple(0 if i==free else s*x
                    for i,c in enumerate(codes) for x in encode(0,c))+(0,)
            shift=sum(ds[:free])
            scores=[dot(q,pos(ds,ns,codes,z<<shift)) for z in range(1<<ds[free])]
            assert len(set(scores))==1
            assert scores[0]**2<(100*m)**2*2*m
            for other in range(H):
                if other==free:
                    continue
                y=1<<sum(ds[:other])
                delta=scores[0]-dot(q,pos(ds,ns,codes,y))
                assert delta>0 and delta*delta>=(gaps[other]**2)*(2*m)
        # Raw previous blend cancellation with a different positional code.
        raw=fixed_code(m,2*m-1,820+m)
        s_raw=isqrt(121*2*m)
        ptag=isqrt((17*m)**2*2*m)
        C,b=8,2  # geometry analogue
        t=3
        old=pos(ds,ns,codes,t)
        c=encode(t//b,raw)
        loc=tuple(2*x-y for x,y in zip(c,old[:-1]))+(2,)
        assert tuple((x+y)//2 for x,y in zip(loc,old))==c+(1,)
        q=tuple(s_raw*x for x in c)+(ptag,)
        assert dot(q,c+(1,))**2<(100*m)**2*2*m
        print(f"m={m}: binary digit code and wildcard score margins PASS")


def page_addr(u,B,group,bucket,b):
    Q=B//b
    return u+2*B+group*Q+bucket


def widths(ds):
    out=[]
    a=1
    for d in ds:
        a*=1<<d
        out.append(a)
    return out


def wildcard_signature(t,ds,i):
    a=digits(t,ds)
    return a[:i]+a[i+1:]


def group_positions(ts,ds,i):
    groups={}
    for t in ts:
        sig=wildcard_signature(t,ds,i)
        groups.setdefault(sig,[]).append(t)
    return groups


def from_signature(sig,ds,i,free):
    ts=list(sig)
    ts.insert(i,free)
    t=0
    for v,d in reversed(list(zip(ts,ds))):
        assert 0<=v<1<<d
        t=(t<<d)+v
    return t


def pack(x,k,w):
    out=[]
    for _ in range(w):
        x,y=divmod(x,1<<k)
        out.append(y)
    assert x==0
    return out


def unpack(xs,k):
    x=0
    for z in reversed(xs):
        x=(x<<k)+z
    return x


def packets(entries,K,k,w):
    assert len(entries)<=K
    return tuple(v for z in entries+[0]*(K-len(entries)) for v in pack(z,k,w))


def unpacket(xs,k,w):
    out=[unpack(xs[i:i+w],k) for i in range(0,len(xs),w)]
    return [x for x in out if x]


def retrieve_group(sig,ds,i,cut,lookup,desired,packet_len,k,w,rounded=True):
    """One wildcard query. Simulate exact uniform contribution on matched
    positions and recover packets despite an adversarial +/-1/4 head error.
    The analytic envelope proves error <1/4 for the real construction;
    no huge dense sparse arrays are materialized by this toy checker."""
    F_i=1<<ds[i]
    actual=[from_signature(sig,ds,i,j) for j in range(F_i)]
    available=[t for t in actual if t<cut]
    P=len(available)
    assert P>=1 and all(t in available for t in desired)
    recovered={}
    for t in desired:
        words=lookup(t)
        x=tuple(v for z in words+[0]*(packet_len-len(words)) for v in pack(z,k,w))
        # One physical position per free digit. In a scatter subfield the
        # only matching contributor is that position.
        result=[]
        for j,v in enumerate(x):
            z=F(4*F_i*v,P)
            e=F(-1 if j%2 else 1,4) if rounded else 0
            read=round(z+e)
            result.append(round(F(P*read,4*F_i)))
        assert tuple(result)==x
        recovered[t]=unpacket(result,k,w)
    return recovered


def remainder(a,b):
    while a.bit_length()>=b.bit_length():
        a ^= b << (a.bit_length()-b.bit_length())
    return a


def toy_polynomial_hashes(T,M,rng):
    # The same public polynomial-hash family as the proof, with a tiny
    # field and independent coefficients for each axis.
    m=T.bit_length()-1
    assert T==1<<m
    for top in range(T+1,2*T,2):
        if all(remainder(top,f) != 0
               for k in range(1,m//2+1)
               for f in range((1<<k)+1,1<<(k+1),2)):
            modulus=top
            break
    else:
        raise AssertionError("irreducible polynomial missing")
    def mul(a,b):
        x=0
        while b:
            if b&1:
                x^=a
            a<<=1
            if a&T:
                a^=modulus
            b>>=1
        return x
    def evaluate(a,coeff):
        v=0
        for c in reversed(coeff):
            v=mul(v,a)^c
        return v
    out=[]
    for j in range(M):
        coeff=[rng.randrange(T) for _ in range(4*m)]
        out.append([evaluate(a,coeff) for a in range(T)])
    return out


def toy(ds,M,axis_specific,seed):
    sizes=widths(ds)
    T=sizes[-1]
    C=sizes[len(ds)//2-1]
    b=sizes[0]
    K=4*M  # small toy axis count, not the growing-M concentration regime
    g=ceildiv(M,b)
    zbits=(T-1).bit_length()+2
    k=4
    w=ceildiv(zbits+(g-1).bit_length(),k)
    wr=ceildiv(zbits,k)
    rng=Random(seed)
    hashes=toy_polynomial_hashes(T,M,rng)
    labels=[list(range(1,T+1)) for _ in range(M)]
    for a in labels:
        rng.shuffle(a)
    shared=[rng.randrange(2) for _ in range(T)]
    ys=[[rng.randrange(2) for _ in range(T)] if axis_specific else shared
        for _ in range(M)]
    raw=[[2*(labels[j][t]-1)+1+ys[j][t] for j in range(M)] for t in range(T)]

    def entry(a,j,t):
        return ((j-a*g)<<zbits)|raw[t][j]

    def decode(a,word):
        j=a*g+(word>>zbits)
        z=word&((1<<zbits)-1)
        assert z>0
        return j,(z-1)//2+1,(z-1)%2

    levels=len(ds)-1
    obligations=[[] for _ in range(T)]
    for level,B in enumerate(sizes[:-1]):
        Q=B//b
        for u in range(0,T,B):
            for a in range(b):
                for v in range(Q):
                    slot=page_addr(u,B,a,v,b)
                    if slot<T:
                        obligations[slot].append((level,u,B,a,v))
    pages={}
    groups_read=0
    wraps=0
    for chunk in range(0,T,C):
        for level in range(levels):
            B=sizes[level]
            Q=B//b
            for t in range(chunk,chunk+C):
                obs=[x for x in obligations[t] if x[0]==level]
                assert len(obs)<=1
                for _,u,B,a,v in obs:
                    axes=range(a*g,min((a+1)*g,M))
                    if level==0:
                        assert u+b<=t and t//C-u//C in (0,1)
                        # Verify target-only block scatter + midpoint.
                        scale=1 if t//C!=u//C else 2
                        vals=[]
                        for j in axes:
                            for offset in range(b):
                                z=sum(2*b*raw[x][j] if x%b==offset else 0
                                      for x in range(u,u+b))
                                if scale==1:
                                    assert z%2==0
                                    z//=2
                                assert z%b==0 and (z//b)%scale==0
                                assert z//b//scale==raw[u+offset][j]
                                vals.append(entry(a,j,u+offset))
                    else:
                        Bc=sizes[level-1]
                        Qc=Bc//b
                        children=[page_addr(u+i*Bc,Bc,a,v%Qc,b)
                                  for i in range(1<<ds[level])]
                        assert all(p<t for p in children)
                        assert all((p,level-1) in pages for p in children)
                        groups=group_positions(children,ds,level)
                        assert 1<=len(groups)<=2
                        groups_read+=len(groups)
                        wraps+=len(groups)==2
                        values=[]
                        for sig,desired in groups.items():
                            found=retrieve_group(sig,ds,level,t+1,
                                lambda p: pages.get((p,level-1),[]),
                                desired,K,k,w)
                            values.extend(z for p in desired for z in found[p])
                        vals=[z for z in values
                              if hashes[decode(a,z)[0]][decode(a,z)[1]-1]%Q==v]
                    assert len(vals)<=K
                    expected=sorted(entry(a,j,s) for s in range(u,u+B) for j in axes
                                    if hashes[j][labels[j][s]-1]%Q==v)
                    assert sorted(vals)==expected
                    pages[t,level]=sorted(vals)
    # Final cover is public and deliberately omits the last two base blocks.
    count=0
    max_reads=0
    for j in range(M):
        a=j//g
        for label in range(1,T+1):
            found=[]
            reads=0
            start=0
            for level in range(levels-1,-1,-1):
                B=sizes[level]
                Q=B//b
                end=T-2*B
                v=hashes[j][label-1]%Q
                ts=[page_addr(u,B,a,v,b) for u in range(start,end,B)]
                assert all(t<T and (t,level) in pages for t in ts)
                groups=group_positions(ts,ds,level+1)
                assert len(groups)<=2
                reads+=len(groups)
                for sig,desired in groups.items():
                    ans=retrieve_group(sig,ds,level+1,T,
                                       lambda t: pages.get((t,level),[]),
                                       desired,K,k,w)
                    for t in desired:
                        found.extend(z[2] for z in map(lambda x:decode(a,x),ans[t])
                                     if z[:2]==(j,label))
                start=end
            assert start==T-2*b
            for u in (T-2*b,T-b):
                ts=list(range(u,u+b))
                groups=group_positions(ts,ds,0)
                assert len(groups)==1
                reads+=1
                for sig,desired in groups.items():
                    ans=retrieve_group(sig,ds,0,T,lambda t:raw[t],
                                       desired,M,k,wr)
                    for t in desired:
                        z=ans[t][j]
                        if (z-1)//2+1==label:
                            found.append((z-1)%2)
            assert found==[ys[j][labels[j].index(label)]]
            assert reads<=2*len(ds)-1
            max_reads=max(max_reads,reads)
            count+=1
    print(f"toy T={T}, C={C}, base={b}, M={M}, axis_specific={axis_specific}: "
          f"{len(pages)} pages, {groups_read} wildcard child reads, "
          f"{wraps} wrap cases, {count} answers, max {max_reads} late reads PASS")


def fixed_axes():
    # Squared exact cap bounds, including the sqrt(n)/2 prefactor.
    for M,base,ms in ((3,32,(16,18,20)),(4,48,(20,))):
        for m in ms:
            n=2*m//M
            assert F((1<<(2*m))*n,4*base**(n-1))<F(46,1000)**2
        # Monotonicity of squared bound over the periodic increments.
        if M==3:
            assert F(1<<12,base**4)*F(14,10)<1
        else:
            assert F(1<<4,base)*F(11,10)<1
    for m in (16,20,24,32,64):
        for M in (3,4):
            n=2*m//M
            assert (1<<m)*(2*n*F(1,1<<(4*m))+F(1,1<<((m-1)*n)))<F(1,10000)
            # Direction error beta=2^(-m/2-10), score error <m/1000.
            beta=F(1,1<<(m//2+10))
            assert 90*(2*beta+beta*beta)+F(1,m*(1<<(m+11)))<F(1,1000)
            assert F(90)*(1+beta)**2+F(1,m*(1<<(m+11)))<100
    assert F(90,96)-F(2,1000)>F(9,10)
    assert (1<<160)*F(10,27)**144<F(1,8)**10
    assert 2**10*F(10,27)**9<1
    # Dense parity read: sum of all bits from one ordinary uniform head.
    for y in product((0,1),repeat=6):
        assert round(F(sum(7*v for v in y),7))%2==sum(y)%2
    print("Fixed-axis cap/quantization and exact dense parity diagnostics PASS")


def main():
    budgets()
    wildcard_geometry()
    for payload in (False,True):
        toy([2,2,2,2],7,payload,23)
        toy([1,2,1,2],9,payload,17)
    fixed_axes()
    print("Phase 4 targeted certificates: ALL PASS")


if __name__=="__main__":
    main()
