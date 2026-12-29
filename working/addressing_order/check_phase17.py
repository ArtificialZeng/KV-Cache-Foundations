"""Lean exact certificates for Phase 17; Python standard library only."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations, product
from math import comb, prod


def cube(n):
    return list(product((0, 1), repeat=n))


def complement(x):
    return tuple(1-a for a in x)


def dist(x, y):
    return sum(a != b for a,b in zip(x,y))


def rounded(x, step):
    q = x / step
    n = q.numerator // q.denominator
    return (n + int(q-n >= F(1,2))) * step


def fiber_pair(fiber):
    """Sequential maximal coupling with uniform Y; antithetic conditioning."""
    n = len(fiber[0])
    paths = {((),()): F(1)}
    for i in range(n):
        nxt = defaultdict(F)
        for (x,y),mass in paths.items():
            matches = [v for v in fiber if v[:i] == x]
            p = F(sum(v[i] for v in matches),len(matches))
            # coupling table: X and Y each has desired Bernoulli marginal
            table = {(1,1): min(p,F(1,2)), (0,0): min(1-p,F(1,2)),
                     (1,0): max(F(0),p-F(1,2)), (0,1): max(F(0),F(1,2)-p)}
            assert sum(table.values()) == 1
            for (a,b),w in table.items():
                if w:
                    nxt[x+(a,),y+(b,)] += mass*w
        paths = nxt
    mx,my = defaultdict(F),defaultdict(F)
    for (x,y),p in paths.items():
        mx[x]+=p
        my[y]+=p
    assert mx == {x:F(1,len(fiber)) for x in fiber}
    assert my == {y:F(1,2**n) for y in cube(n)}
    cost = sum(p*dist(x,y) for (x,y),p in paths.items())
    # ceil(log2(2^n/|F|)) and ln(2)<1 give a rational weaker bound.
    deficit_upper = n-(len(fiber).bit_length()-1)
    assert 2*cost*cost <= n*deficit_upper
    cond = defaultdict(dict)
    for (x,y),p in paths.items():
        cond[y][x]=p*2**n
    pairs=defaultdict(F)
    for y in cube(n):
        for x,p in cond[y].items():
            for z,q in cond[complement(y)].items():
                pairs[x,z] += p*q/2**n
    left,right=defaultdict(F),defaultdict(F)
    for (x,z),p in pairs.items():
        left[x]+=p;right[z]+=p
    assert left==right==mx
    mismatch=sum(p*dist(x,z) for (x,z),p in pairs.items())
    assert mismatch >= n-2*cost
    return pairs, mismatch


def couplings():
    fibers_checked=0
    pairs_checked=0
    for n in (3,4,5):
        strings=cube(n)
        maps=[lambda x:sum(x),
              lambda x:sum(x)%2,
              lambda x:(sum(x),sum((i%2)*s for i,s in enumerate(x))),
              lambda x:sum((i+1)*s for i,s in enumerate(x))%4]
        for f in maps:
            fibers=defaultdict(list)
            for x in strings:
                fibers[f(x)].append(x)
            actual=defaultdict(F)
            mean_distance=F(0)
            for mark, fiber in fibers.items():
                pairs,d=fiber_pair(fiber)
                mass=F(len(fiber), 2**n)
                mean_distance += mass*d
                for (x,z),prob in pairs.items():
                    assert f(x)==f(z)==mark
                    actual[x]+=mass*prob/2
                    actual[z]+=mass*prob/2
                    pairs_checked+=1
                fibers_checked+=1
            assert actual=={x:F(1,2**n) for x in strings}
            B=(len(fibers)-1).bit_length()
            assert (n-mean_distance)**2 <= 2*n*B
    # A one-bit mark: all marginals fair, no within-fiber single flips.
    for n in (4,6):
        parity=[x for x in cube(n) if sum(x)%2 == 0]
        assert all(sum(x[i] for x in parity)*2 == len(parity) for i in range(n))
        assert all(dist(x,y)%2 == 0 for x in parity for y in parity)
        pairs,d=fiber_pair(parity)
        assert d == n
    print(f"Complementary coupling: {fibers_checked} fibers, {pairs_checked} pair masses; parity barrier PASS")


def state_resets():
    # Two raw coordinates, integer rank-two coefficients.
    # The two alternatives have identical exact block increments but
    # genuinely different internal prefixes. Each block's observed
    # trajectory is independent of earlier orientation choices.
    b,G=4,3
    pairs=[((0,0,1,1),(1,1,0,0))]*G
    for a,c in pairs:
        inc=lambda x:tuple(sum((1 if j==0 else (i%2)) * bit
                               for i,bit in enumerate(x)) for j in (0,1))
        assert inc(a)==inc(c)
    observed={}
    for orient in cube(G):
        signs=[]
        for g,bit in enumerate(orient):
            signs.extend(pairs[g][bit])
        state=[0,0]
        Delta=F(1,256)
        for g in range(G):
            obs=[]
            for t in range(g*b,(g+1)*b):
                state[0]+=signs[t]
                state[1]+=(t%2)*signs[t]
                # Two legal causal attention heads: uniform and weights
                # proportional to 1 + position parity.
                norm1=t+1
                norm2=sum(1+i%2 for i in range(t+1))
                obs.append((rounded(F(state[0],norm1),Delta),
                            rounded(F(sum(state),norm2),Delta)))
            key=(g,orient[g])
            assert key not in observed or observed[key]==tuple(obs)
            observed[key]=tuple(obs)
    assert all(observed[g,0]!=observed[g,1] for g in range(G))
    print("Uniform / rank-two semiseparable state-reset orientation certificates PASS")


def force(permutation, positions, target):
    a=list(permutation)
    swaps=0
    for k,v in zip(positions,target):
        i=a.index(v)
        if i!=k:
            a[i],a[k]=a[k],a[i]
            swaps+=1
    return tuple(a),swaps


def permutation_fibers():
    count=0
    for T,b in ((4,2),(5,2),(5,3)):
        pos=tuple(range(b))
        allp=list(permutations(range(T)))
        for target in permutations(range(T),b):
            hist=Counter()
            for a in allp:
                p,s=force(a,pos,target)
                assert p[:b]==target
                assert s<=b
                assert sum(a[i]!=p[i] for i in range(b,T))<=b
                hist[p]+=1
            assert set(hist.values())=={prod(range(T-b+1,T+1))}
            assert len(hist)==len(allp)//prod(range(T-b+1,T+1))
            count+=1
    # Exact size-biased joint distribution with independent flags:
    # forcing the drawn local tuple leaves the complementary permutation
    # uniform, and setting its flag leaves the other flag untouched.
    T,b=4,2
    ps=list(permutations(range(T)))
    configs=list(product(ps,cube(2)))
    def term(a,flags,g):
        return F(flags[g])*F(1+(a[2*g]<a[2*g+1]),2)
    def value(a,flags):
        return sum(term(a,flags,g) for g in range(2))
    mu=sum(value(*c) for c in configs)/len(configs)
    drawn=defaultdict(F)
    for a,flags in configs:
        for g in range(2):
            drawn[g,a[2*g:2*g+2],flags[g]]+=term(a,flags,g)/(mu*len(configs))
    assert sum(drawn.values())==1
    forced_hist=defaultdict(F)
    for (g,target,flag),w in drawn.items():
        for a,flags in configs:
            out,_=force(a,tuple(range(2*g,2*g+2)),target)
            f=tuple(flag if i==g else x for i,x in enumerate(flags))
            assert value(out,f)<=value(a,flags)+3
            forced_hist[out,f]+=w/len(configs)
    for cfg in configs:
        assert forced_hist[cfg]==value(*cfg)/(mu*len(configs))
    # Exact without-replacement entropy correction <=1 bit per label
    # for b<=T/4: (T^b/(T)_b) <= 2^b.
    for T in (16,32,64,128):
        for b in (1,T//8,T//4):
            assert T**b <= 2**b*prod(range(T-b+1,T+1))
    print(f"Block forcing: {count} exact permutation fibers; size bias and entropy correction PASS")


def rank_and_path():
    T=8
    step=F(1,T**4)
    keys=cube(3)
    W=[]
    for k in keys:
        vals=[F(1,2**(32*dist(k,u))) for u in keys]
        W.append([a/sum(vals) for a in vals])
    assert all(W[i][i]>F(1,2) for i in range(T))
    patterns=set()
    cases=0
    for x in cube(T):
        S=0;obs=[]
        for t,v in enumerate(x,1):
            S+=v
            obs.append(rounded(F(S,t),step))
        patterns.add(tuple(obs))
        received=[sum(w*v for w,v in zip(row,obs)) for row in W]
        rec_round=[rounded(o,step) for o in received]
        assert rec_round==obs
        for o in (obs,received,rec_round):
            for t in range(1,T+1):
                diff=t*o[t-1]-(t-1)*(o[t-2] if t>1 else 0)
                assert int(diff>F(1,2))==x[t-1]
                cases+=1
    assert len(patterns)==2**T
    balanced={tuple(rounded(F(sum(x[:t]),t),step) for t in range(1,T+1))
              for x in cube(T) if sum(x)==T//2}
    assert len(balanced)==comb(T,T//2) and len(balanced)*(T+1)>=2**T
    print(f"Full-rank positional decode: {cases} exact/rounded adjacent-bit hits; injective balanced path PASS")


def analog_states():
    for n in (4,6,8,10):
        b=F(2*n+1,2*n)
        vals=[b**i for i in range(n)]
        codes={sum(v*x for v,x in zip(vals,z)) for z in cube(n)}
        assert len(codes)==2**n
        assert max(vals)<3
    print("Rank-one exact rational latent singleton fibers PASS")


def constants():
    # ln(2)<1, sqrt(2/2^16)<0.01; all exact integer comparisons
    assert 2*100**2 < 2**16
    # Upper tail e<11/4, e>8/3, from finite series with geometric remainder.
    e0=sum(F(1,prod(range(1,j+1))) for j in range(6))
    assert F(8,3)<e0<e0+F(1,720)*F(7,6)<F(11,4)
    assert F(99,100)-F(1,5)-F(1,40)-F(1,64)-F(1,32)>F(2,3)
    for m in (512,1024,8192,16384):
        T,p=2**m,10*m+32
        b=1 << ((2**24*m**9-1).bit_length())
        logb=b.bit_length()-1
        assert logb+2<=m and b<=2**25*m**9 and p<=11*m
        B0=m*m*5*m**5*(2*p+logb+2)
        assert B0<=115*m**8 and b>=2**16*B0
        assert T//b>=2**16 and b<=T//4
        M,H,k1,l=m**3,5*m**6,m**30,4
        h=H*k1+1
        P=(200*l*k1)**(2*l)
        L0=(200*(l*k1+1))**2
        Dstar=8*(M*b+1)*(h*(M*b+5)*m+64)
        Q=h**3*P*(Dstar+2*L0+2)+h
        assert h<=6*m**36 and P<=2**80*m**240
        assert Dstar<=2**62*m**61 and 2*L0+2<=2**22*m**60
        assert Q<=2**170*m**410
        B=2**(m//2)
        c=M+1
        D2=8*c*(h*(M+5)*m+B+64)
        U=P*(D2+2*L0+2)
        V=U+4*c*(B+(h+1).bit_length()+2*m+64)
        Q2=2*h**3*V+2*h
        assert Q2<=2**170*m**410*(B+1)
        assert 2*m*p<=24*m*m
        if m>=8192:
            assert T>2**306*m**433
        if m>=16384:
            assert 2**(m//2)>2**264*m**415
    assert 8193**433<2*8192**433
    assert 16385**830<2*16384**830
    print("Fiber-distance, probability, lattice, entropy and explicit width constants PASS")


if __name__ == "__main__":
    couplings()
    state_resets()
    permutation_fibers()
    rank_and_path()
    analog_states()
    constants()
    print("Phase 17: all targeted exact certificates PASS")
