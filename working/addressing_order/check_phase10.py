#!/usr/bin/env python3
"""Exact targeted certificates for nested-reference and depth laws.

Finite certificates check algebra/couplings/thresholds, not the general
theorems by numerical experiment. Standard library only, no floats.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product, permutations


def dot(a,b):
    return sum((x*y for x,y in zip(a,b)),F(0))


def relu(x):
    return max(0,x)


def sign(x):
    return 1 if x>0 else -1


def tent(x,b=2):
    return (b*relu(x)+sum((2*b*(-1)**j*relu(x-F(j,b))
                           for j in range(1,b)),F(0))+b*relu(x-1))


def sawtooth_and_packed_lookup():
    cases=0
    for m in range(1,9):
        T=2**m
        for s in range(T+1):
            x=F(s,T)
            for _ in range(m):
                x=tent(x)
            assert x==s%2
            # Mixed-radix folds, one 4-fold per two bits.
            x=F(s,T)
            for _ in range(m//2):
                x=tent(x,4)
            if m%2:
                x=tent(x,2)
            assert x==s%2
            cases+=1
    for b,c in [(2,2),(4,2),(2,8),(4,4)]:
        for i in range(2*b*c+1):
            x=F(i,2*b*c)
            assert tent(tent(x,c),b)==tent(x,b*c)
    # m=16 calibration without exponential enumeration.
    for s in (0,1,2,32767,32768,32769,65534,65535,65536):
        x=F(s,65536)
        for _ in range(16):
            x=tent(x)
        assert x==s%2
    packed=0
    for B in range(1,9):
        for bits in product((0,1),repeat=B):
            word=sum((F(y,2**a) for a,y in enumerate(bits,1)),F(0))
            for u,bit in enumerate(bits,1):
                x=word-F(1,2**(u+1))+F(1,2**(B+1))
                for _ in range(u):
                    x=tent(x)
                assert x!=F(1,2) and (x>F(1,2))==bool(bit)
                packed+=1
    # Concrete record-local uniform read, two permutations and two payload banks.
    T=4;B=2;r=2
    for p1,p2 in [(tuple(range(T)),(2,0,3,1)),((3,1,2,0),(1,3,0,2))]:
        for ys1,ys2 in product(product((0,1),repeat=T),repeat=2):
            ret=[]
            for pi,ys in [(p1,ys1),(p2,ys2)]:
                ret.append([sum((F(T*y,2**(a%B+1)) if a//B==g else F(0)
                                 for a,y in zip(pi,ys)),F(0))/T for g in range(r)])
            for j,(pi,ys) in enumerate([(p1,ys1),(p2,ys2)]):
                for label in range(T):
                    u=label%B+1
                    x=ret[j][label//B]-F(1,2**(u+1))+F(1,2**(B+1))
                    for _ in range(u):
                        x=tent(x)
                    assert (x>F(1,2))==bool(ys[pi.index(label)])
    print("tent parity:",cases,"grid cases; packed digit extraction:",packed,"cases")


# A depth-four signed/residual example with unequal widths.
W1=[(F(1),F(2)),(F(-2),F(1))]
th1=(F(1,2),F(-1))
W=[[(F(2),F(-1)),(F(-1),F(3)),(F(1),F(1))],
   [(F(1),F(-2),F(1)),(F(-1),F(1),F(2))]]
R=[[(F(1),F(0)),(F(0),F(-1)),(F(1),F(-1))],
   [(F(1),F(0),F(-1)),(F(0),F(1),F(1))]]
th=[(F(1,3),F(-2),F(1,2)),(F(0),F(2,3))]
outa=(F(1),F(-2));outr=(F(-1,2),F(1));outb=F(1,4)


def propagate(first,scale=F(1),prescribed=None):
    """If prescribed, replace earlier ReLUs by masks; biases scaled."""
    h=tuple(first);hist=[h];masks=[]
    for l in range(3):
        mask=tuple(x>0 for x in h) if prescribed is None else prescribed[l]
        masks.append(mask)
        act=tuple(x*int(b) for x,b in zip(h,mask))
        if l==2:
            return hist,masks,dot(outa,act)+dot(outr,h)-outb*scale
        h=tuple(dot(w,act)+dot(rr,h)-b*scale for w,rr,b in zip(W[l],R[l],th[l]))
        hist.append(h)


def exact_homogeneity_and_multihead():
    T=3;cases=0
    for pi1,pi2 in product(permutations(range(T)),repeat=2):
        for z in product((-1,1),repeat=T):
            vals=[(F(1+pi1[t]-z[t]),F(pi2[t]+2*z[t])) for t in range(T)]
            w=[F(2)**(pi1[t]-pi2[t]+z[t]) for t in range(T)]
            Z=sum(w)
            O=tuple(sum(ww*v[j] for ww,v in zip(w,vals))/Z for j in range(2))
            first=tuple(dot(g,O)-b for g,b in zip(W1,th1))
            N=tuple(sum(ww*(dot(g,v)-b) for ww,v in zip(w,vals)) for g,b in zip(W1,th1))
            hist,mask,score=propagate(first)
            h2,mask2,score2=propagate(N,Z)
            assert mask==mask2 and score2==Z*score
            assert h2==[tuple(Z*x for x in row) for row in hist]
            # For fixed arbitrary masks, same linearized identity holds.
            for fake in [mask,((True,False),(False,True,False),(True,True))]:
                a,_,s1=propagate(first,prescribed=fake)
                b,_,s2=propagate(N,Z,prescribed=fake)
                assert b==[tuple(Z*x for x in row) for row in a] and s2==Z*s1
            cases+=1
    # Parallel heads, label-dependent but sign-independent denominators.
    # Split W1 into blocks, evaluate numerator array and fixed denominator map.
    cases2=0;seenZ=set()
    for pi1,pi2 in product(permutations(range(T)),repeat=2):
        w1=[F(2)**(pi1[t]+t) for t in range(T)]
        w2=[F(2)**(pi2[t]-t) for t in range(T)]
        Z1,Z2=sum(w1),sum(w2);seenZ.add((Z1,Z2))
        for z in product((-1,1),repeat=T):
            vals=[(F(pi1[t]+z[t]),F(pi2[t]-z[t])) for t in range(T)]
            O1=tuple(sum(w*v[j] for w,v in zip(w1,vals))/Z1 for j in range(2))
            O2=tuple(sum(w*v[j] for w,v in zip(w2,vals))/Z2 for j in range(2))
            G2=[(F(-1),F(1)),(F(2),F(3))]
            f=tuple(dot(g1,O1)+dot(g2,O2)-b for g1,g2,b in zip(W1,G2,th1))
            nums1=[sum(w*dot(g,v) for w,v in zip(w1,vals)) for g in W1]
            nums2=[sum(w*dot(g,v) for w,v in zip(w2,vals)) for g in G2]
            f2=tuple(n1/Z1+n2/Z2-b for n1,n2,b in zip(nums1,nums2,th1))
            assert f==f2 and propagate(f)==propagate(f2)
            cases2+=1
    assert len(seenZ)>1
    print("deep homogeneous residual:",cases,"inputs; mixed heads:",cases2,
          "inputs;",len(seenZ),"denominator pairs")


def nested_reference_independence():
    # 3 nuisance signs, 3 nested stages. For each nested-set history
    # enumerate actual and fresh reference signs. Inspect conditioning
    # fibers at each stage, not only the final pattern identity.
    rows=[(F(1),F(2)),(F(3),F(-2)),(F(-4),F(1)),(F(2),F(3))]
    bias=(F(1,2),F(-1,2))
    n=3
    def first(z):
        return tuple(bias[j]+sum(s*v[j] for s,v in zip(z,rows)) for j in range(2))
    def preact(z,earlier):
        h=first(z)
        for l,mask in enumerate(earlier):
            act=tuple(x*int(b) for x,b in zip(h,mask))
            h=tuple(dot(w,act)+dot(rr,h)-b for w,rr,b in zip(W[l],R[l],th[l]))
        return h
    def mask_at(z,earlier):
        return tuple(x>0 for x in preact(z,earlier))
    def make_ref(z,S,u):
        # z is nuisance tuple indexed 0..n-1
        copied=list(z)
        for t,x in zip(S,u):
            copied[t]=x
        return (1,)+tuple(copied)
    cases=0;fibers=0;matching=0
    # A row's survival count is 0,1,2,3.
    for survival in product(range(4),repeat=n):
        sets=[tuple(t for t,x in enumerate(survival) if x>=l) for l in (1,2,3)]
        counters=[defaultdict(Counter) for _ in range(3)]
        refs=[list(product((-1,1),repeat=len(S))) for S in sets]
        for z in product((-1,1),repeat=n):
            for us in product(*refs):
                masks=[]
                for l,S in enumerate(sets):
                    ref=make_ref(z,S,us[l])
                    masks.append(mask_at(ref,masks))
                    # Conditions have all reference samples up to stage,
                    # all earlier patterns and original signs outside S.
                    key=(tuple(z[t] for t in range(n) if t not in S),us[:l+1],
                         tuple(masks))
                    act=tuple(z[t] for t in S)
                    counters[l][key][act]+=1
                plus=(1,)+z;minus=(-1,)+z
                same=all(mask_at(plus,masks[:l])==masks[l] and
                         mask_at(minus,masks[:l])==masks[l] for l in range(3))
                if same:
                    p=propagate(first(plus));q=propagate(first(minus))
                    p2=propagate(first(plus),prescribed=masks)
                    q2=propagate(first(minus),prescribed=masks)
                    assert p[1]==masks and q[1]==masks
                    assert p[2]==p2[2] and q[2]==q2[2]
                    matching+=1
                cases+=1
        for l,S in enumerate(sets):
            for count in counters[l].values():
                assert len(count)==2**len(S)
                assert len(set(count.values()))==1
                fibers+=1
    assert matching>0
    print("nested reference:",cases,"assignments;",fibers,
          "exact independence fibers;",matching,"matching masks")


def multiplicative_flag_and_forcing():
    # Two independent fair bin levels produce independent 1/4 flags.
    n=3
    flags=Counter(tuple(a&b for a,b in zip(x,y))
                  for x,y in product(product((0,1),repeat=n),repeat=2))
    assert sum(flags.values())==4**n
    for bits,count in flags.items():
        assert count==3**(n-sum(bits))
    # Exact size-biased law with those nonuniform flag probabilities.
    P=list(permutations(range(n)))
    states=list(product(P,P,flags))
    def mass(st):
        return F(flags[st[2]],4**n*len(P)**2)
    def row(st,t):
        return (st[0][t],st[1][t],st[2][t])
    def ft(t,a):
        x,y,b=a
        return F(b*((x+2*y+t)%4),3)
    def X(st):
        return sum((ft(t,row(st,t)) for t in range(n)),F(0))
    def force(st,t,a):
        p=[]
        for j in (0,1):
            q=list(st[j]);s=q.index(a[j]);q[t],q[s]=q[s],q[t];p.append(tuple(q))
        f=list(st[2]);f[t]=a[2]
        return tuple(p)+(tuple(f),)
    mu=sum((mass(st)*X(st) for st in states),F(0))
    direct=defaultdict(F);biased=defaultdict(F)
    for st in states:
        direct[X(st)]+=mass(st)*X(st)/mu
    for t in range(n):
        for a in product(range(n),range(n),(0,1)):
            fiber=sum((mass(st) for st in states if row(st,t)==a),F(0))
            forced=defaultdict(F)
            for st in states:
                out=force(st,t,a)
                assert X(out)<=X(st)+3
                forced[out]+=mass(st)
            for out,v in forced.items():
                assert row(out,t)==a and v==mass(out)/fiber
                biased[X(out)]+=fiber*ft(t,a)/mu*v
    assert {x:v for x,v in biased.items() if v}=={x:v for x,v in direct.items() if v}
    print("deepest-bin flags and exact permutation size-biased law: PASS")


def thresholds():
    for m in (16,96,1024,4096,131072):
        for M in (1,46,64,m*m,m**3):
            H=m*m;ks=[4*m**4]*3;L=len(ks)
            h=H*ks[0]+1;K=sum(ks);P=1
            for k in ks:
                P*=(100*L*k)**2
            L0=(100*(K+1))**2
            Ds=8*(M+1)*(h*(M+5)*m+64)
            U=P*(Ds+2*L0+2);Q=h**3*U+h
            assert h<=5*m**6 and P<=2**63*m**24
            assert Ds<=176*m**13 and 2*L0+2<=4*m**13
            assert U<2**71*m**37 and Q<2**79*m**55
            assert 384*Q<2**88*m**55
        if m>=96:
            assert 3*(20*m*m+64*m)<=62*m*m
    assert 12801**4<2**55
    assert F(29,32)-F(165,4*46)==F(7,736)
    assert F(29,32)-F(165,4*64)==F(67,256)>F(1,4)
    m=1024
    assert 2**(m-150)>m**55*(m**4+1)
    m=131072
    assert 2**((7*m)//736)>2**88*m**55*(m**4+1)
    m=4096
    assert 2**(m//4)>2**88*m**55*(m**4+1)
    assert F(1,2)>F(59,1024) and F(7,1472)>F(59,131072) and F(1,8)>F(59,4096)
    for ks in [(1,),(2,3),(4,7,9),(100,200,300,400)]:
        L=len(ks);K=sum(ks)
        assert sum((F(k,100*L*k) for k in ks),F(0))+F(4*(K+1),100*(K+1))==F(1,20)
    print("depth, ambient dimension and finite threshold constants: PASS")


if __name__=="__main__":
    sawtooth_and_packed_lookup()
    exact_homogeneity_and_multihead()
    nested_reference_independence()
    multiplicative_flag_and_forcing()
    thresholds()
    print("Phase 10 targeted exact checks: PASS")
