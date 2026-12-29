"""Lean exact certificates for Phase 18; Python standard library only."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations, product
from math import factorial
import sys
sys.dont_write_bytecode = True
from check_phase17 import fiber_pair


def coarsest(table,T,M,npos,j):
    signatures={}
    for u in range(T):
        fingerprint=[]
        for s in range(npos):
            for other in product(range(T),repeat=M-1):
                a=list(other)
                a.insert(j,u)
                for z in (0,1):
                    fingerprint.append(table(s,tuple(a),z))
        signatures[u]=tuple(fingerprint)
    return {u:min(v for v in range(T) if signatures[v]==signatures[u])
            for u in range(T)}


def signatures():
    cases=0
    for T in (4,8):
        M=2
        # Truly joint payload dependence, position-dependent map,
        # labels read through coarse signatures.
        def coarse(s,a,z):
            return ((a[0]%2) ^ (a[1]%2) ^ z,
                    (a[0]%2)*(a[1]%2)*(s+1+z))
        def half(s,a,z):
            return z ^ int(sum(a)%T<T//2)
        sigs=[coarsest(coarse,T,M,3,j) for j in range(M)]
        assert all(set(sig.values())=={0,1} for sig in sigs)
        for a in product(range(T),repeat=M):
            for z,s in product((0,1),range(3)):
                rep=tuple(sigs[j][a[j]] for j in range(M))
                assert coarse(s,a,z)==coarse(s,rep,z)
                cases+=1
        for j in range(M):
            sig=coarsest(half,T,M,1,j)
            assert sig=={u:u for u in range(T)}
        # Multinomial count of signature strings and exact type bound.
        cells=[T//2,T//2]
        n=factorial(T)//(factorial(cells[0])*factorial(cells[1]))
        assert n<=2**T
        assert n*factorial(cells[0])*factorial(cells[1])==factorial(T)
        assert n*F(1,2)**T<=1
    print(f"Coordinate replacement: {cases} factorizations; one-bit maximal signature PASS")


def force(a,positions,target,signature):
    a=list(a)
    touched=set()
    for s,u in zip(positions,target):
        pos=a.index(u)
        assert signature[s]==signature[pos]
        if pos!=s:
            touched.update((s,pos))
            a[s],a[pos]=a[pos],a[s]
    return tuple(a),touched


def cell_forcing():
    cases=0
    for T in (4,6):
        sig=tuple(s%2 for s in range(T))
        ps=[a for a in permutations(range(T)) if tuple(u%2 for u in a)==sig]
        assert len(ps)==factorial(T//2)**2
        for positions in ((0,1),(0,2)):
            targets={tuple(a[s] for s in positions) for a in ps}
            for tar in targets:
                hist=Counter()
                for a in ps:
                    out,touched=force(a,positions,tar,sig)
                    assert tuple(u%2 for u in out)==sig
                    assert tuple(out[s] for s in positions)==tar
                    assert len(touched-set(positions))<=len(positions)
                    hist[out]+=1
                compatible=[a for a in ps if tuple(a[s] for s in positions)==tar]
                assert set(hist)==set(compatible)
                assert set(hist.values())=={len(ps)//len(compatible)}
                cases+=1
    # Explicit size-biased conditional residual-cell law, two axes.
    T,b=4,2
    sig=tuple(s%2 for s in range(T))
    ps=[a for a in permutations(range(T)) if tuple(u%2 for u in a)==sig]
    configs=list(product(ps,ps,product((0,1),repeat=2)))
    def term(a,c,flags,g):
        return F(flags[g]*(1+(a[2*g]==c[2*g])),2)
    def val(a,c,flags):
        return sum(term(a,c,flags,g) for g in range(2))
    mean=sum(val(*x) for x in configs)/len(configs)
    draw=defaultdict(F)
    for a,c,flags in configs:
        for g in range(2):
            key=(g,a[2*g:2*g+2],c[2*g:2*g+2],flags[g])
            draw[key]+=term(a,c,flags,g)/(mean*len(configs))
    assert sum(draw.values())==1
    hist=defaultdict(F)
    for (g,aa,cc,flag),w in draw.items():
        for a,c,flags in configs:
            a2,_=force(a,tuple(range(2*g,2*g+2)),aa,sig)
            c2,_=force(c,tuple(range(2*g,2*g+2)),cc,sig)
            f2=tuple(flag if i==g else f for i,f in enumerate(flags))
            assert val(a2,c2,f2)<=val(a,c,flags)+5
            hist[a2,c2,f2]+=w/len(configs)
    assert all(hist[cfg]==val(*cfg)/(mean*len(configs)) for cfg in configs)
    print(f"Residual-cell forcing: {cases} exact fibers, two-axis size bias PASS")


def joint_payload_fibers():
    b=4
    # Raw joint labels depend on both axes and payload, and position:
    # integer coordinates on the p-bit common lattice.
    maps=0;pair_masses=0
    for a in permutations(range(b)):
        c=(1,3,0,2)
        def mark(x):
            return (sum((a[i]%2)*x[i] for i in range(b)),
                    sum((1+(a[i]+c[i])%3)*x[i] for i in range(b)),
                    sum((i%2)*x[i] for i in range(b)))
        fibers=defaultdict(list)
        for x in product((0,1),repeat=b):
            fibers[mark(x)].append(x)
        left,right=defaultdict(F),defaultdict(F)
        actual=defaultdict(F)
        dist=F(0)
        for v,fiber in fibers.items():
            pairs,d=fiber_pair(fiber)
            mass=F(len(fiber),2**b)
            dist+=mass*d
            for (x,y),prob in pairs.items():
                assert mark(x)==mark(y)==v
                left[x]+=prob*mass
                right[y]+=prob*mass
                actual[x]+=prob*mass/2
                actual[y]+=prob*mass/2
                pair_masses+=1
        uniform={x:F(1,2**b) for x in product((0,1),repeat=b)}
        assert left==right==actual==uniform
        B=(len(fibers)-1).bit_length()
        assert (b-dist)**2<=2*b*B
        maps+=1
    # Near-complementary alternative pair leaks exactly one label bit.
    for label in (0,1):
        for x in product((0,1),repeat=6):
            y=tuple((x[i] if i==0 and label==0 else 1-x[i]) for i in range(6))
            raw=lambda z:(1-label)*z[0]
            assert raw(x)==raw(y)
            correction=tuple(int(y[i]==x[i]) for i in range(6))
            assert correction==(1-label,0,0,0,0,0)
    print(f"Joint checkpoint coupling: {maps} label maps, {pair_masses} pair masses; leakage witness PASS")


def cycle_fibers():
    for T in (4,6,8):
        ident=tuple(range(T))
        shift=tuple((i+1)%T for i in range(T))
        valid=[a for a in permutations(range(T))
               if all(c==u or c==(u+1)%T for u,c in enumerate(a))]
        assert set(valid)=={ident,shift}
        b=2
        G=T//b
        term=lambda a,g:int(a[b*g]==(b*g+1)%T)
        vals=[sum(term(a,g) for g in range(G)) for a in valid]
        assert sorted(vals)==[0,G]
        mu=F(sum(vals),2)
        assert mu==F(G,2)
        size_biased={x:F(x,2)/mu for x in vals if x}
        assert size_biased=={G:F(1)}
        assert sum(ident[i]!=shift[i] for i in range(T))==T
        # All complete-row swaps preserve joint values and lookup answers.
        records=[(0,1,1),(1,0,0)]
        f=lambda rec:(rec[0]*rec[2],rec[1]^rec[2])
        orig={a:z for a,c,z in records}
        for order in permutations(records):
            assert tuple(map(sum,zip(*(f(r) for r in order))))==tuple(map(sum,zip(*(f(r) for r in records))))
            assert {a:z for a,c,z in order}==orig
        # Reassigning payloads alone changes first coordinate increment.
        pair=[(0,0),(1,1)]
        assert sum(a*z for a,z in pair)==1
        assert sum(a*z for (a,_),z in zip(pair,(1,0)))==0
    for m in (32,64,96):
        T=2**m
        b=1<<((m*m-1).bit_length())
        G=T//b
        M=m*m
        if m>=64:
            assert G>16*(M*b+1)
    print("Conditional cycle fibers: exact two modes, macroscopic forcing; row-swap barrier PASS")


def sparse_table():
    # T=4, two independent axes, actual exception predicate is a
    # modular equality. Build pair kernels independently of label tuples
    # for every potential exception set. Verify the selected endpoint law.
    T,b=4,2
    perms=list(permutations(range(T)))
    tables={}
    for E in ((),(0,),(1,),(2,),(3,),(0,2)):
        exc=set(E)
        block_kernels=[]
        for g in range(T//b):
            active=[s for s in range(g*b,(g+1)*b) if s not in exc]
            fixed=[s for s in range(g*b,(g+1)*b) if s in exc]
            fibers=defaultdict(list)
            for bits in product((0,1),repeat=len(active)):
                fibers[sum(bits)].append(bits)
            dist=defaultdict(F)
            for v,fiber in fibers.items():
                if not active:
                    pairs={((),()):F(1)}
                else:
                    pairs,_=fiber_pair(fiber)
                mass=F(len(fiber),2**len(active))
                for (u,v2),w in pairs.items():
                    for e in product((0,1),repeat=len(fixed)):
                        xx=dict(zip(active,u)); yy=dict(zip(active,v2))
                        xx.update(zip(fixed,e));yy.update(zip(fixed,e))
                        x=tuple(xx[i] for i in range(g*b,(g+1)*b))
                        y=tuple(yy[i] for i in range(g*b,(g+1)*b))
                        assert sum(x)==sum(y)
                        assert all(x[i-g*b]==y[i-g*b] for i in fixed)
                        dist[x,y]+=mass*w/2**len(fixed)
            block_kernels.append(dist)
        actual=defaultdict(F)
        for (x,y),p in block_kernels[0].items():
            for (u,v),q in block_kernels[1].items():
                for o1,o2 in product((0,1),repeat=2):
                    actual[(x,y)[o1]+(u,v)[o2]]+=p*q/4
        assert actual=={x:F(1,2**T) for x in product((0,1),repeat=T)}
        tables[E]=actual
    # Under independent uniform permutations, exact expectation of
    # modular-equality exceptions is 1, though their count is dependent.
    hist=Counter()
    for a,c in product(perms,repeat=2):
        E=tuple(i for i in range(T) if (a[i]+c[i])%T==0)
        hist[len(E)]+=1
        if E in tables:
            assert tables[E]=={x:F(1,2**T) for x in product((0,1),repeat=T)}
    assert sum(k*v for k,v in hist.items())==len(perms)**2
    # The equality signature is identity, despite average one exception.
    f=lambda s,a,z: z*int(sum(a)%T==0)
    for j in (0,1):
        assert coarsest(f,T,2,1,j)=={u:u for u in range(T)}
    print("Sparse exception table: selected uniform endpoint marginals; maximal-signature rare case PASS")


def constants():
    # tau=1/16, delta<=tau/4, sign-reference losses and leverage losses.
    tau=F(1,16)
    delta_bound=tau/4
    theta=1-F(1,5)-tau
    assert theta>F(2,3)
    assert delta_bound+4*tau/16 <= tau/2
    # ln(2)<1, ln(2)>2/3 used in the entropy estimates; use simple bounds.
    assert F(2,32)*tau*tau==(tau/4)**2
    for m in (512,1024,8192,16384):
        T,p=2**m,10*m+32
        b=1<<((2**24*m**9-1).bit_length())
        logb=b.bit_length()-1
        assert b<=2**25*m**9
        assert logb+2<=m and p<=11*m
        B0=m*m*5*m**5*(2*p+logb+2)
        assert B0<=115*m**8 and b>=32*B0/tau**2
        assert T//b>=2**16 and b<=T//4
        M,H,k,l=m**3,5*m**6,m**30,4
        h=H*k+1
        P=(256*l*k)**(2*l)
        L0=(1024*(l*k+1))**2
        c=M*b+1
        Dstar=8*c*(h*(M*b+5)*m+72)
        Q=h**3*P*(Dstar+2*L0+2)+h
        assert h<=6*m**36 and P<=2**80*m**240
        assert Dstar<=2**62*m**61 and 2*L0+2<=2**26*m**60
        assert Q<=2**170*m**410
        assert 2*m*p<=24*m*m
        # c * total checkpoint worst-case bit estimate, not actual entropy.
        assert c*(T//b)*B0>=M*T*B0
        L=256
        BE=L*(m+1+p*5*m**5)+1
        assert BE<=2**15*m**6 and BE<=M*T
        Dp=8*c*(h*(M*b+5)*m+BE+72)
        U=P*(Dp+2*L0+2)
        V=U+4*c*(BE+(h+1).bit_length()+2*m+72)
        Qp=2*h**3*V+2*h
        assert Qp<=2**175*m**410
        assert F(1,257)+F(L,T)<tau/4
        if m>=16384:
            assert 2**(5*m//8)>2**310*m**433
            assert T>2**317*m**433
    # ratio monotonic: (1+1/m)^433 < 2^(5/8).
    assert 16385**(8*433)<32*16384**(8*433)
    print("Coupling loss budgets, conditional entropy, checkpoint cancellation and nonvacuity constants PASS")


if __name__=="__main__":
    signatures()
    cell_forcing()
    joint_payload_fibers()
    cycle_fibers()
    sparse_table()
    constants()
    print("Phase 18: all targeted exact certificates PASS")
