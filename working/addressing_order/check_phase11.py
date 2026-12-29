#!/usr/bin/env python3
"""Targeted exact certificates for the Phase 11 restricted two-read law.

No floating-point evaluation. Scores of exponential test cases are logs of
positive rationals, and analytic constants are checked by integer bounds.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product, permutations


def dot(a,b):
    return sum((x*y for x,y in zip(a,b)),F(0))


def relu(x):
    return max(0,x)


def feedback_witnesses():
    cases=0
    for T in (3,4,16,65536):
        N=T-2
        equal=(F(4)+F(1,4))/(N+F(4)+F(1,4))
        opposite=F(2,N+2)
        assert equal>opposite
        threshold=(equal+opposite)/2
        for z1,z2 in product((-1,1),repeat=2):
            first=F(z1+z2,T)
            second_score_index=T*first
            assert second_score_index.denominator==1
            s=int(second_score_index)
            w1,w2=F(2)**s,F(2)**(-s)
            marker=(w1+w2)/(N+w1+w2)
            assert (marker>threshold)==(z1==z2)
            cases+=1
    # Label-only distinguished-target positive example, all permutations
    # and all payloads; first projection ignores payload channel.
    T=4;codes=[(-1,-1),(-1,1),(1,-1),(1,1)]
    label_only=0
    for pi in permutations(range(T)):
        first=tuple(sum((T*(a==0)*c[d] for a,c in zip(pi,codes)),F(0))/T
                    for d in range(2))
        assert first==codes[pi.index(0)]
        weights=[F(2)**int(4*dot(first,c)) for c in codes]
        i=pi.index(0)
        assert weights[i]*2>sum(weights)
        for z in product((-1,1),repeat=T):
            first_payload=F(sum(z),T) # not label-only as a whole
            assert -1<=first_payload<=1
            assert (sum(w*y for w,y in zip(weights,z))>0)==(z[i]>0)
            label_only+=1
    # Tight affine-denoising gap and antipodal stall.
    A,g,delta=F(8),F(16),F(1,8)
    qmix=(1-delta)*A-delta*A
    assert 2*qmix==(1-delta)*g-2*A*delta
    assert F(-1)+1==0
    # Absent-key scores can be enormous, though actual scores all vanish.
    for pi in permutations(range(3)):
        present=pi[0]==0
        K=(1 if present else 0,0,0)
        first=F(int(not present),3)
        q2=3*10**6*first
        assert all(q2*k==0 for k in K)
        if not present:
            assert q2>1000 # hypothetical e1 absent from actual bank
    # Arbitrarily small nonzero true contrast, erased by rounding score.
    for n in (16,100,10000):
        b=1+F(1,n)
        positive=(b-F(1))/(b+1)
        negative=(1/b-1)/(1/b+1)
        assert positive>0>negative
    print("payload feedback exact XNOR:",cases,"cases; label-only routing:",label_only,"queries")


def score_bin(s,A):
    if s<-A:
        return ("lo",)
    if s>A:
        return ("hi",)
    return (s//1,)


def score_tables():
    # A two-dimensional common sketch, query-dependent R-lin and R-ReLU,
    # including boundaries and absent keys with overflow scores.
    keys=[(1,0),(0,1),(1,1),(-1,1)]
    A=2
    def queries(x,deep):
        a,b=x
        f=(2*a-b,a+3*b)
        g=(a-b,3*a+b)
        if deep:
            g=(relu(g[0])-2*relu(g[1]-1),relu(g[1])+g[0])
        return (f,g)
    count=0;tab_counts=[]
    for deep in (False,True):
        tables=set()
        for x in product((F(i,3) for i in range(-9,10)),repeat=2):
            Q=queries(x,deep)
            table=tuple(score_bin(dot(q,K),A) for q in Q for K in keys)
            tables.add(table)
            # If no overflow, a unit grid changes actual score by <1.
            for q in Q:
                for K in keys:
                    s=dot(q,K);b=score_bin(s,A)[0]
                    if isinstance(b,int):
                        assert -A<=s<=A and 0<=s-b<1
                    else:
                        assert (s<-A if b=="lo" else s>A)
            count+=1
        H=2*len(keys)*(2*A+1)
        bound=(1+2*H)**2
        if deep:
            bound*= (1+2*2*2)**2
        assert len(tables)<=bound
        tab_counts.append(len(tables))
    # Relative contrast check in a base-two exact rational test (analogue
    # of the natural-exponential unit bins); sign/zero are preserved after
    # a single common positive factor. Mixed terms do not have this property.
    for w in (F(1,8),F(1,3),F(1),F(5,2),F(16)):
        representative=w*F(3,2)
        for d in (F(-4),F(-1,100),F(0),F(1,3),F(5)):
            assert abs(w*d)<=abs(representative*d)<=2*abs(w*d)
            assert (w*d>0)==(representative*d>0)
    assert F(1000001,1000000)-1>0 and F(1)-1==0
    print("score table arrangement:",count,"sketch points; table counts",tab_counts)


def entropy_ratio(vals):
    # N H(Y) = log_2(ratio), exactly encoded in an integer rational.
    vals=list(vals);N=len(vals)
    counts=Counter(vals)
    denominator=1
    for c in counts.values():
        denominator*=c**c
    return F(N**N,denominator)


def global_entropy_charge():
    T=3;M=2
    profiles=list(product(permutations(range(T)),repeat=M))
    # A highly correlated global mark; it consciously destroys row
    # independence and each row's two coordinates may be correlated.
    tables=[((A[0][0]+A[1][1])%3,A[0][2]==A[1][2]) for A in profiles]
    full=entropy_ratio(profiles)
    HL=entropy_ratio(tables)
    sum_rows=F(1);sum_info=F(1);sum_all=F(1);sum_keys_given=F(1)
    for t in range(T):
        a=[(A[0][t],A[1][t]) for A in profiles]
        key=[(x+2*y)%3 for x,y in a]
        Ha=entropy_ratio(a);HaL=entropy_ratio(zip(a,tables))
        Hmark=entropy_ratio(zip(tables,key));HaMark=entropy_ratio(zip(a,tables,key))
        row_info=Ha*HL/HaL
        row_all=Ha*Hmark/HaMark
        # I(A_t^j; L,K) sum <= I(A_t;L,K), due unconditional independent axes.
        scalar_product=F(1)
        for j in range(M):
            scalar=[x[j] for x in a]
            scalar_product*=entropy_ratio(scalar)*Hmark/entropy_ratio(zip(scalar,tables,key))
        assert scalar_product<=row_all
        assert row_all<=row_info*(Hmark/HL)
        sum_rows*=Ha;sum_info*=row_info;sum_all*=row_all;sum_keys_given*=Hmark/HL
    # Exponentiated version of sum_t I(A_t;L) <= H(L)+sum_t H(A_t)-H(A_all).
    assert sum_info<=HL*sum_rows/full
    assert sum_all<=HL*sum_rows/full*sum_keys_given
    # A concrete dependency induced by the observed global mark.
    chosen=tables[0]
    cond=[A for A,L in zip(profiles,tables) if L==chosen]
    a=Counter(A[0][0] for A in cond);b=Counter(A[0][1] for A in cond)
    joint=Counter((A[0][0],A[0][1]) for A in cond)
    assert any(joint[x,y]*len(cond)!=a[x]*b[y] for x in a for y in b)
    print("global table entropy charge:",len(profiles),"permutation profiles; conditional dependence verified")


def two_sided_forcing():
    T=3;M=2
    Ps=list(permutations(range(T)))
    states=list(product(Ps,Ps,product((0,1),repeat=T)))
    # independent rare bin flags, each has probability 1/4
    def mass(st):
        return F(3**(T-sum(st[2])),4**T*len(Ps)**2)
    def row(st,t):
        return (st[0][t],st[1][t],st[2][t])
    def f(t,a):
        return F(a[2]*((a[0]+2*a[1]+t)%4),3)
    def X(st):
        return sum((f(t,row(st,t)) for t in range(T)),F(0))
    def force(st,t,a):
        p=[]
        for j in range(M):
            q=list(st[j]);s=q.index(a[j]);q[t],q[s]=q[s],q[t];p.append(tuple(q))
        fl=list(st[2]);fl[t]=a[2]
        return tuple(p)+(tuple(fl),)
    mu=sum((mass(st)*X(st) for st in states),F(0))
    direct=defaultdict(F);biased=defaultdict(F)
    for st in states:
        direct[X(st)]+=mass(st)*X(st)/mu
    for t in range(T):
        for a in product(range(T),range(T),(0,1)):
            fiber=sum((mass(st) for st in states if row(st,t)==a),F(0))
            forced=defaultdict(F)
            for st in states:
                out=force(st,t,a)
                assert abs(X(out)-X(st))<=M+1
                forced[out]+=mass(st)
            for out,v in forced.items():
                assert v==mass(out)/fiber
                biased[X(out)]+=fiber*f(t,a)/mu*v
    assert {x:v for x,v in direct.items() if v}=={x:v for x,v in biased.items() if v}
    # e < 11/4 and > 8/3 from exact series upper/lower bounds.
    low=1+1+F(1,2)+F(1,6)+F(1,24)
    assert low>F(8,3) and low+F(1,120)/(1-F(1,6))<F(11,4)
    print("two-sided forcing: exact size-biased law on",len(states),"states")


def conditional_cover():
    # Table selected from some query vector, with some key words overflowing.
    qs=[(F(3,2),F(-2,3)),(F(3,2)+F(1,16),F(-2,3)-F(1,16))]
    keys=[(F(1),F(0)),(F(0),F(1)),(F(1),F(1)),(F(100),F(0))]
    A=2
    table=tuple(score_bin(dot(qs[0],k),A) for k in keys)
    assert table==tuple(score_bin(dot(qs[1],k),A) for k in keys)
    eligible=[k for k,s in zip(keys,table) if isinstance(s[0],int)]
    assert len(eligible)==3 and table[-1]==("hi",)
    # A representative query selected for this table has norm bound on
    # eligible keys even though the same query is huge on an overflow word.
    rep=qs[1]
    assert all(abs(dot(rep,k))<=A for k in eligible)
    assert abs(dot(rep,keys[-1]))>A
    # Toy one-key radius cover by deterministic representatives.
    delta=F(1)
    marks=[]
    for k in eligible:
        if not any(abs(dot(rep,k)-dot(rep,c))<=delta for c in marks):
            marks.append(k)
    for k in eligible:
        mark=next(c for c in marks if abs(dot(rep,k)-dot(rep,c))<=delta)
        s=score_bin(dot(qs[0],k),A)[0]
        assert abs(F(s)-dot(rep,mark))<=delta+1
    print("conditional eligible-key cover and overflow handling: PASS")


def thresholds():
    for m in (16,128,1024,4096,131072):
        T=2**m;A=100*m;dk=2*m;p=10*m+32
        R0=m*m;dv=m**4
        for M in (1,46,64,m*m,m**3):
            Nq=M*T;k=4*m**4
            def ceil_log2(n): return (n-1).bit_length()
            hidden=ceil_log2(1+2*Nq*k)
            grid=dk*p+(2*Nq*(2*A+1)).bit_length() # exact, without materializing key universe
            B=R0*dv*(2*hidden+grid)
            assert hidden<=5*m and grid<=26*m*m and B<=32*m**8
            h=k+1;K=2*k;P=(100*2*k)**4;L0=(100*(K+1))**2
            D=8*(M+1)*(B+ceil_log2(Nq)+h*(M+5)*m+64)
            U=P*(D+162*L0+2)
            Up=max(h*h*U,4*(M+1)*(B+ceil_log2(Nq*h)+64))
            Q=h*(2*Up+1)
            assert D<=688*m**11 and D+162*L0+2<2**17*m**11
            assert U<2**57*m**27 and Up<2**63*m**35 and Q<2**67*m**39
            if m>=128:
                assert B<M*T
                if M in (m*m,m**3):
                    assert 3*dk*p<=72*M
    assert 1152*81==93312
    assert 12801**4<2**55 and F(29,32)-F(165,4*46)==F(7,736)
    assert F(29,32)-F(165,4*64)>F(1,4)
    assert 2**(1024-116)>1024**43
    assert 2**((7*131072)//736)>2**86*131072**43
    assert 2**(4096//4)>2**86*4096**43
    assert F(1,2)>F(43,1024) and F(7,1472)>F(43,131072) and F(1,8)>F(43,4096)
    assert F(3,4)-2*F(1,64)-F(1,32)==F(11,16)>F(2,3)
    print("all explicit route-entropy and threshold constants: PASS")


if __name__=="__main__":
    feedback_witnesses()
    score_tables()
    global_entropy_charge()
    two_sided_forcing()
    conditional_cover()
    thresholds()
    print("Phase 11 targeted exact checks: PASS")
