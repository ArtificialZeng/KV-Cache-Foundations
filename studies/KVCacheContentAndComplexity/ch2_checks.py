"""Exact finite-arithmetic certificates for Study III Chapter II."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import isqrt
import random


def run():
    checks=0
    def ck(x):
        nonlocal checks
        assert x
        checks+=1

    @lru_cache(None)
    def exp_fixed(k,p):
        Q=1<<p
        if k==0:return Q
        if k>=p:return 0
        term=F(1);lo=term
        for n in range(1,800):
            term*=F(k,n);lo+=term
            if n+2<=k:continue
            hi=lo+term*F(k,n+1)/(1-F(k,n+2))
            a,b=Q/hi,Q/lo
            if a.numerator//a.denominator==b.numerator//b.denominator:
                return a.numerator//a.denominator
        raise AssertionError('rational exponent enclosure undecided')
    def rn(x):
        x=x+F(1,2);return x.numerator//x.denominator
    def bits(a,k):
        assert 0<=a<2**k
        return tuple((a>>i)&1 for i in range(k))
    def unbits(x):return sum(v<<i for i,v in enumerate(x))
    def code(a):return tuple(2*x-1 for x in a)
    def addr_score(a,b,M,root=3):
        a,b=code(a),code(b);q=[M*root*x for x in a]+[-M*root*len(a)]
        k=list(b)+[1];score=F(sum(x*y for x,y in zip(q,k)),root)
        ck(score==-2*M*sum(x!=y for x,y in zip(a,b)))
        return int(-score)
    def attn(records,target,M=4,p=20):
        weights=[exp_fixed(addr_score(a,target,M),p) for a,_ in records]
        den=sum(weights)
        if not den:return (0,)*len(records[0][1])
        return tuple(rn(F(sum(w*record[1][i] for w,record in zip(weights,records)),den)) for i in range(len(records[0][1])))

    # Padded late-query CPW-shaped explicit records. No oracle access in reader:
    # only table-row records enter the committed cache before the query suffix.
    # Pack index and side fields as distinct bits (no integer-address product).
    k=5;wbits=3
    def address(tag,i=0,w=0):return bits(tag,3)+bits(i,k)+bits(w,wbits)
    def pkg(i=0,u=0,v=0):return bits(i,k)+bits(u,wbits)+bits(v,wbits)
    def unpack(s):return unbits(s[:k]),unbits(s[k:k+wbits]),unbits(s[k+wbits:])
    def cpw_case(z1,z2,z3,m,n1,n2,seed,w1,w2):
        N1=m*n1;N2=N1*n2
        records=[]
        for tag,table,base,sides in [(3,z3,N1,n2),(2,z2,m,n1),(1,z1,m,1)]:
            for w in range(sides):
                for i in range(base):records.append((address(tag,i,w),pkg(table[w*base+i])))
        records.append((address(4),pkg(seed)))
        # Query token: layer-one read seed, layer-two identity, layer-three commit.
        s0=attn(records+[(address(5),pkg())],address(4));i,_,_=unpack(s0)
        ck(i==seed)
        s=pkg(i,w1,w2);records.append((address(5),s))
        exp=seed
        for t,table in enumerate((z1,z2,z3),1):
            current=5+t;prev=current-1
            # Current is visible but cannot match the preceding address.
            visible=records+[(address(current),pkg())]
            read=attn(visible,address(prev));i,u,v=unpack(read)
            ck((i,u,v)==(exp,w1,w2))
            w=(0,u,v)[t-1]
            fetched=attn(visible,address(t,i,w));value,_,_=unpack(fetched)
            base=(m,m,N1)[t-1];exp=table[w*base+exp]
            ck(value==exp)
            # This is the value input of layer three, not its output.
            s=pkg(value,u,v);records.append((address(current),s));ck(unpack(s)==(exp,w1,w2))
        logits=[2*a*exp-a*a for a in range(N2)]
        ck(all(logits[exp]-logits[a]==(a-exp)**2 for a in range(N2)))
    # Tag 8 for final step needs four bits, not three.
    def address(tag,i=0,w=0):return bits(tag,4)+bits(i,k)+bits(w,wbits)
    maps=list(product(range(2),repeat=2))
    for z1,z2,z3,seed in product(maps,maps,maps,range(2)):
        cpw_case(z1,z2,z3,2,1,1,seed,0,0)
    rng=random.Random(20261228)
    for m,n1,n2 in [(2,2,2),(3,2,2),(2,3,2),(3,3,2)]:
        for _ in range(20):
            N1=m*n1;N2=N1*n2
            z1=[rng.randrange(m) for _ in range(m)]
            z2=[rng.randrange(N1) for _ in range(N1)]
            z3=[rng.randrange(N2) for _ in range(N2)]
            cpw_case(z1,z2,z3,m,n1,n2,rng.randrange(m),rng.randrange(n1),rng.randrange(n2))

    # Exact full-width partial-sum communication simulation, including arbitrary
    # partitions and a local causal prefix. Scores use an input-independent kernel.
    for n in range(1,18):
        for _ in range(12):
            a=[rng.randrange(16) for _ in range(n)];v=[tuple(rng.randrange(-8,8) for _ in range(4)) for _ in range(n)]
            w=[exp_fixed(k,12) for k in a];whole=(sum(w),tuple(sum(x*y[h] for x,y in zip(w,v)) for h in range(4)))
            cut=sorted({0,n}|{rng.randrange(n+1) for _ in range(5)})
            parts=[]
            for i,j in zip(cut,cut[1:]):parts.append((sum(w[i:j]),tuple(sum(w[t]*v[t][h] for t in range(i,j)) for h in range(4))))
            ck(whole==(sum(t[0] for t in parts),tuple(sum(t[1][h] for t in parts) for h in range(4))))
            g=12+4+(n-1).bit_length()+3
            ck(all(abs(x)<2**(g-1) for x in (whole[0],)+whole[1]))

    # CPW parameter family and conservative padded communication budget.
    H=64
    for C in [2**64,2**80,2**100,2**128]:
        K=(3*C)**8*8**18
        N0,N1,N2=K**74,K**106,K**110
        ck(N1==N0*K**32 and N2==N1*K**4)
        n=N0+N1+N2+5
        ell=(n+1).bit_length()
        b=16*ell+16;h=(isqrt(16*ell-1)+1)**2
        P=2*b+(n-1).bit_length()+8;g=P+b+(n-1).bit_length()+3
        ck(8*H*(h+1)*g<=C)
        ck(h>=16*ell and h==isqrt(h)**2)
        if C==2**80:ck((ell,b,h,P,g,8*H*(h+1)*g)==(77735,1243776,1245456,2565295,3886809,2478516980077056))
        M=P
        ck((M*isqrt(h)*(3*ell+8)).bit_length()<b-1)
        ck((2*N2*N2).bit_length()<b-1)
        # address error using powers of two alone, strict margin for Q symbols
        ck(2*M > (n-1).bit_length()+b+1)
        N=n-2;B0=1;d=H*h;aux=b*d+64
        S=b*(2*h*N+8*h*B0)+aux
        ck(3*h*(b-3)*N>S)

    # Opposite finite task: genuine full-layer values, accumulator selector and
    # threshold logits. Use nontrivial integer symbols, not sign-only payload.
    for N,h,Q in [(2,3,8),(3,4,16),(5,4,32)]:
        for _ in range(24):
            data=[tuple(rng.randrange(Q) for _ in range(3*h)) for _ in range(N)]
            j=rng.randrange(1,N+1);sel=rng.randrange(3*h);tau=rng.randrange(1,Q)
            akey=list(range(1,N+1))+[0,0];qkey=list(range(1,N+1))+[0,j]
            payload=data+[(0,)*(3*h)]*2
            acc=[[] for _ in payload]
            for l in range(3):
                rec=[(bits(a,4),v[l*h:(l+1)*h]) for a,v in zip(akey,payload)]
                for t,q in enumerate(qkey):
                    out=attn(rec[:t+1],bits(q,4),M=5,p=24)
                    target=payload[q-1][l*h:(l+1)*h] if q else (0,)*h
                    ck(out==target);acc[t].extend(out)
            s=tuple(int(i==sel) for i in range(3*h))
            a=sum(max(0,x-Q*(1-z)) for x,z in zip(acc[-1],s))
            ck(a==data[j-1][sel]);logit=2*a-2*tau+1
            ck((logit>0)==(a>=tau) and abs(logit)>=1)
    for Q in range(2,24):
        for a in range(Q):
            for b in range(a+1,Q):ck(2*a-2*b+1<0<2*b-2*b+1)

    # Forward row-enumerating two-layer reader. Layer-one marks mismatch;
    # layer-two commits raw row value under that mark. Older and current tags
    # are nonmatching; no same-layer committed state used.
    for A,D in [(2,3),(3,4),(4,5)]:
        for _ in range(32):
            maps=[tuple(rng.randrange(A) for _ in range(A)) for _ in range(D)]
            state=rng.randrange(A);expected=state
            committed=[(0,0,bits(state,4))]+[(0,1,bits(0,4))]*(A-1)
            for t,f in enumerate(maps,1):
                new=[]
                for a,value in enumerate(f):
                    visible=committed+[(t,0,bits(f[h],4)) for h in range(a+1)]
                    weights=[]
                    for tag,miss,_ in visible:
                        score=addr_score(bits(tag,4),bits(t-1,4),6)+6*miss
                        weights.append(exp_fixed(score,24))
                    den=sum(weights);read=tuple(rn(F(sum(w*v[k] for w,(_,_,v) in zip(weights,visible)),den)) for k in range(4))
                    ck(unbits(read)==expected)
                    miss=sum(abs(x-y) for x,y in zip(bits(a,4),read))
                    ck((miss==0)==(a==expected));new.append((t,miss,bits(value,4)))
                ck(sum(m==0 for _,m,_ in new)==1)
                committed.extend(new);expected=f[expected]
                ck(unbits(next(v for tag,m,v in committed if tag==t and m==0))==expected)
            terminal=committed+[(D+1,0,bits(0,4))]
            W=[exp_fixed(addr_score(bits(tag,4),bits(D,4),6)+6*miss,24) for tag,miss,_ in terminal]
            read=tuple(rn(F(sum(w*v[k] for w,(_,_,v) in zip(W,terminal)),sum(W))) for k in range(4))
            ck(unbits(read)==expected)

    # Reversed table segment doubling (ordinary full KV). Exact causality
    # and map composition without a side query disclosed only at the end.
    for A in [2,3,5]:
        for D in range(2,9):
            for _ in range(16):
                f=[tuple(rng.randrange(A) for _ in range(A)) for _ in range(D)]
                Fnow=f[:];step=1
                while step<D:
                    Fnew=[]
                    for j in range(D):
                        if j+step<D:
                            ck(D-1-(j+step)<D-1-j)
                            Fnew.append(tuple(Fnow[j+step][Fnow[j][a]] for a in range(A)))
                        else:Fnew.append(Fnow[j])
                        for a in range(A):
                            y=a
                            for z in range(j,min(D,j+2*step)):y=f[z][y]
                            ck(Fnew[-1][a]==y)
                    Fnow=Fnew;step*=2
                for a in range(A):
                    y=a
                    for z in f:y=z[y]
                    ck(Fnow[0][a]==y)
    return checks

if __name__=='__main__':print(f'Pillar II: {run():,} exact assertions')
