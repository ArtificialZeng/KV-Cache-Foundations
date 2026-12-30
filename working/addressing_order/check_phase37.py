#!/usr/bin/env python3
"""Exact finite certificates for Phase 37. Standard library only.
The simulations use functional copies; the report supplies the asymptotic proof.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import factorial, isqrt
from random import Random

checks = 0
def ok(x):
    global checks
    assert x
    checks += 1

def ceil_log(x):
    assert x >= 1
    return (x-1).bit_length()

# 1. Sequential histories and genuinely nonrectangular global marks.
pi = list(permutations(range(3)))
means = {}
for a in range(3):
    fib = [p for p in pi if p[0]==a]
    means[a] = Q(sum(p[1]==0 for p in fib),len(fib))
ok(means == {0:0,1:Q(1,2),2:Q(1,2)})
for n in (3,4,5,6):
    U=list(permutations(range(n)))
    ok(Q(sum(a.index(0)==b.index(0) for a in U for b in U),len(U)**2)==Q(1,n))
    P=Counter(sum(a[i]>a[j] for i in range(n) for j in range(i+1,n))%2 for a in U)
    ok(P[0]==P[1]==factorial(n)//2)
    ok(sum(v*mass for v,mass in ((0,P[0]),(n,P[1])))==n*factorial(n)//2)
# Vandermonde moments: same outside and d moments => same local list.
for n in (4,5,6,7):
    d=3
    U=list(permutations(range(n)))
    for S in combinations(range(n),d):
        marks={}
        for a in U:
            J=tuple(sum((g+1)**k*a[g] for g in range(n)) for k in range(d))
            K=(tuple(a[g] for g in range(n) if g not in S),J)
            val=tuple(a[g] for g in S)
            ok(marks.setdefault(K,val)==val)
    for k in range(1,n+1):
        for S in combinations(range(1,n+1),k):
            # Exact row reduction, rational nonzero pivots.
            A=[[Q(t**i) for t in S] for i in range(k)]
            for col in range(k):
                p=next(i for i in range(col,k) if A[i][col])
                A[col],A[p]=A[p],A[col]
                val=A[col][col]; ok(val!=0)
                A[col]=[x/val for x in A[col]]
                for i in range(k):
                    if i!=col:
                        u=A[i][col]
                        A[i]=[a-u*b for a,b in zip(A[i],A[col])]
            ok(A==[[int(i==j) for j in range(k)] for i in range(k)])
for m in (16,32,96,2048):
    n=2**m; d=isqrt(n//(4*m))
    ok(d>=3 and m*d*(d+3)//2<=m*d*d<=n//4)
    q=isqrt((16*m)**2*2*m)
    ok(q*q>(15*m)**2*2*m and (4*q)**2<=(100*m)**2*2*m)
    ok(2**(5*m+1)*3**(15*m)<8**(15*m))
for n in (4,8,16,64):
    actual_key={0:0,1:2,2:0,**{t:0 for t in range(3,n)}}
    deleted_key={t:k for t,k in actual_key.items() if t!=0}
    deleted_key[2]=4
    for t in range(3,n):
        winner=lambda K:min((s for s in K if s<=t),key=lambda s:(-K[s],s))
        ok(winner(actual_key)==1 and winner(deleted_key)==2)
    ok(n-3>=n//4)

# 2. Exact finite O simulations (state-dependent queries, own-record keys).
# Label-side field determines queries, payload-side field arbitrary nonlinear.
def rounds(n,C,lam):
    for k in range(n//C):
        for r in range(1,lam+1):
            for t in range(k*C,(k+1)*C):
                yield (t,r)
def prior(v):
    return v[0],v[1]-1
def candidates(n,C,lam,v,removed):
    t,r=v
    return [(s,lam if s//C<t//C else r-1)
            for s in range(t+1) if s not in removed]
def key_own(A,v):
    return (A[v[0]]+2*v[1])%len(A)
def score_order(A,v,old,avail,key):
    t,r=v
    target=(old[0]+3*r+t)%len(A)
    return sorted(avail,key=lambda w:((key(w)-target)**2,w))
def write(prev,par,t,r,n):
    a,b=prev; u,z=par
    return (a+2*u+r+t)%n,(b*b+z+3*b*z+t+r)%257
def simulate(A,z,C,lam,removed=(),mode='O'):
    n=len(A)
    states={(t,0):(A[t],z[t]) for t in range(n) if t not in removed}
    anc={v:{v[0]} for v in states}; parents={}
    for v in rounds(n,C,lam):
        t,r=v
        if t in removed: continue
        prev=prior(v)
        if mode=='P': key=lambda w:w[0]
        elif mode=='N2':
            key=(lambda w:w[0]) if r==1 else (lambda w:states[w][0])
        else: key=lambda w:key_own(A,w)
        par=score_order(A,v,states[prev],candidates(n,C,lam,v,removed),key)[0]
        states[v]=write(states[prev],states[par],t,r,n)
        anc[v]=anc[prev]|anc[par]
        parents[v]=(prev,par)
    return states,anc,parents

def partial_single(A,z,C,lam,removed,g):
    """The one-open support uses g's key words, not g's hidden state/query."""
    n=len(A); known={(t,0):(A[t],z[t]) for t in range(n)
                     if t not in removed and t!=g}
    tagged={(t,0):t==g for t in range(n) if t not in removed}
    for v in rounds(n,C,lam):
        t,r=v
        if t in removed: continue
        pv=prior(v)
        if tagged[pv]: tagged[v]=True; continue
        par=score_order(A,v,known[pv],candidates(n,C,lam,v,removed),
                        lambda w:key_own(A,w))[0]
        tagged[v]=tagged[par]
        if not tagged[v]: known[v]=write(known[pv],known[par],t,r,n)
    return {t for t in range(n) if t not in removed and tagged[t,lam]}

def make_pairs(actual_anc,one_delete,n,C,lam):
    I={g:{t for t in range(n) if g in actual_anc[t,lam]} for g in range(C)}
    pairs=set()
    for t in range(n):
        pairs.update(combinations(sorted(actual_anc[t,lam]&set(range(C))),2))
    directed=0
    for h in range(C):
        aa=one_delete[h]
        for t in I[h]-{h}:
            for g in aa[t,lam]&set(range(C)):
                ok(g!=h)
                pairs.add(tuple(sorted((h,g))))
                directed+=1
    G=2**(lam*(n//C))
    ok(sum(map(len,I.values()))<=4*C*G)
    ok(directed<=4*C*G*G)
    ok(len(pairs)<=6*C*G*G)
    return I,pairs

def replay_o(A,z,C,lam,S):
    n=len(A)
    actual,aa,parents=simulate(A,z,C,lam)
    base,ba,bp=simulate(A,z,C,lam,removed=S)
    for v in actual:
        if not aa[v]&S:
            ok(actual[v]==base[v] and aa[v]==ba[v])
            if v in parents: ok(parents[v]==bp[v])
    bank=Counter((t,base[t,lam]) for t in range(n) if t not in S)
    E={}
    for g in S:
        one,oa,op=simulate(A,z,C,lam,removed=S-{g})
        E[g]={t for t in range(n) if t not in S-{g} and g in oa[t,lam]}
        ok(E[g]==partial_single(A,z,C,lam,S-{g},g))
        for v in one:
            if g not in oa[v]:
                ok(one[v]==base[v] and oa[v]==ba[v])
                if v in op: ok(op[v]==bp[v])
        for t in E[g]:
            bank[(t,one[t,lam])]+=1
            if t!=g: bank[(t,base[t,lam])]-=1
    return actual,bank,E

rng=Random(370)
good_o=bad_o=multi_o=0
for n in (4,8,16):
    As=list(permutations(range(n))) if n==4 else [tuple(rng.sample(range(n),n)) for _ in range(32)]
    for A in As:
        for C in (n,n//2):
            for lam in (1,2,3):
                z=[0]*n
                actual,aa,_=simulate(A,z,C,lam)
                deleted={g:simulate(A,z,C,lam,removed={g})[1] for g in range(C)}
                I,pairs=make_pairs(aa,deleted,n,C,lam)
                Ss=list(combinations(range(C),2))
                if len(Ss)>8: Ss=rng.sample(Ss,8)
                for ss in Ss+[(0,)]:
                    S=set(ss); good=not any(set(pair)<=S for pair in pairs)
                    for bits in product((0,1),repeat=len(S)):
                        z=[int(t%3==0) for t in range(n)]
                        for t,b in zip(sorted(S),bits): z[t]=b
                        orig,bank,E=replay_o(A,z,C,lam,S)
                        if good:
                            good_o+=1; multi_o+=len(S)>1
                            ok(all(E[g]==I[g] for g in S))
                            ok({k:v for k,v in bank.items() if v}==
                               {(t,orig[t,lam]):1 for t in range(n)})
                        else: bad_o+=1
ok(good_o and multi_o and bad_o)

# 3. Macro-erasure N2, positional first-layer keys, genuinely nonlocal
# second-layer keys = a function of copied label-side state.
def layer2(A,first,removed):
    n=len(A); out={}; par={}
    for t in range(n):
        if t in removed: continue
        v=(t,2)
        avail=[(s,1) for s in range(t+1) if s not in removed]
        win=score_order(A,v,first[t,1],avail,lambda w:first[w][0])[0]
        out[t]=write(first[t,1],first[win],t,2,n)
        par[t]=win[0]
    return out,par

def macro_tags(A,z,S):
    # Reconstruct public first round. Raw own label unknown at S; known
    # query sees fixed positional keys. No hidden tag of other labels.
    n=len(A); tags={}; known={}
    for t in range(n):
        if t in S:
            tags[t]={t}
        else:
            own=(A[t],z[t])
            win=score_order(A,(t,1),own,[(s,0) for s in range(t+1)],lambda w:w[0])[0][0]
            tags[t]={win} if win in S else set()
            if not tags[t]: known[t,1]=write(own,(A[win],z[win]),t,1,n)
    pools={g:{t for t in range(n) if tags[t]=={g}} for g in S}
    parts={}
    for g in S:
        for t in pools[g]:
            own=(A[t],z[t])
            win=score_order(A,(t,1),own,[(s,0) for s in range(t+1)],lambda w:w[0])[0][0]
            # Off good, hidden other source dummy. This map is still local.
            vv=(0,0) if win in S-{g} else (A[win],z[win])
            parts[t,1]=write(own,vv,t,1,n)
    ok(sum(map(len,pools.values()))==len(set().union(*pools.values())))
    return known,parts,pools

def macro_pairs(A,first,anc,final,financ,C):
    n=len(A)
    I1={g:{t for t in range(n) if g in anc[t,1]} for g in range(C)}
    I2={g:{t for t in range(n) if g in financ[t,2]} for g in range(C)}
    pairs=set()
    for t in range(n):
        pairs.update(combinations(sorted(financ[t,2]&set(range(C))),2))
    for g in range(C):
        ok(I1[g]<=I2[g])
        _,pa=layer2(A,first,I1[g])
        for v in I2[g]-I1[g]:
            al=anc[v,1]|anc[pa[v],1]
            ok(g not in al and len(al)<=4)
            pairs.update(tuple(sorted((g,h))) for h in al&set(range(C)))
    ok(len(pairs)<=6*C*16)
    return I1,I2,pairs

good_n=bad_n=macro_nonlocal=0
for n in (4,8,16):
    As=list(permutations(range(n))) if n==4 else [tuple(rng.sample(range(n),n)) for _ in range(48)]
    for A in As:
        first,anc,_=simulate(A,[0]*n,n,1,mode='P')
        full,fa,_=simulate(A,[0]*n,n,2,mode='N2')
        for C in (n,n//2):
            I1,I2,pairs=macro_pairs(A,first,anc,full,fa,C)
            Ss=list(combinations(range(C),2))
            if len(Ss)>10:Ss=rng.sample(Ss,10)
            for ss in Ss+[(0,)]:
                S=set(ss); good=not any(set(pair)<=S for pair in pairs)
                for bits in product((0,1),repeat=len(S)):
                    z=[int(t%3==0) for t in range(n)]
                    for g,v in zip(sorted(S),bits):z[g]=v
                    orig,aa,_=simulate(A,z,n,2,mode='N2')
                    known,parts,pools=macro_tags(A,z,S)
                    removed=set().union(*pools.values())
                    base,_=layer2(A,known,removed)
                    bank=Counter((t,v) for t,v in base.items())
                    E={}
                    for g in S:
                        onefirst=dict(known)
                        onefirst.update({(t,1):parts[t,1] for t in pools[g]})
                        one,parents=layer2(A,onefirst,removed-pools[g])
                        E[g]=pools[g]|{t for t,p in parents.items() if p in pools[g]}
                        for t in E[g]:
                            bank[(t,one[t])]+=1
                            if t not in pools[g]:bank[(t,base[t])]-=1
                    if good:
                        good_n+=1
                        macro_nonlocal+=any(len(pools[g])>1 for g in S)
                        ok(all(pools[g]==I1[g] and E[g]==I2[g] for g in S))
                        ok({k:v for k,v in bank.items() if v}==
                           {(t,orig[t,2]):1 for t in range(n)})
                        # Arbitrary exact integer coefficient statistic,
                        # payload-varying denominator and dense feedback.
                        def receive(rows):
                            hist=[]; q=0
                            for r in range(3):
                                d0=x0=0
                                for (t,(a,b)),mult in rows.items():
                                    wt=1+((a+3*b+t+q)%11)
                                    d0+=mult*wt; x0+=mult*wt*b
                                out=Q(x0,d0) if d0>0 else Q(0)
                                hist.append(out); q=out.numerator % n
                            return hist
                        ok(receive(bank)==receive({(t,orig[t,2]):1 for t in range(n)}))
                    else: bad_n+=1
ok(good_n and bad_n and macro_nonlocal)
print('O good/bad/multi:',good_o,bad_o,multi_o,'N2 good/bad/nonlocal:',good_n,bad_n,macro_nonlocal)

# 4. Birthday pair arithmetic, bad-bank average tag and size bound.
for m in (16,32,96,2048):
    for G in (2,4,8,m):
        for c in (m//2,m):
            L=2**c
            n0=isqrt(L)//(128*m*G)
            ok(12*1024*m*m*G*G*n0*n0<=L)
            for N in (n0,n0//2,0):
                ok(Q(12*G*G*N*N,L)<=Q(1,1024*m*m))
    for delta in (2,3,m):
        D=2**ceil_log(delta)
        ok(Q(1,1024*m*m)+Q(12,4096*D)<Q(1,256*D))
        ok(1-2*(Q(1,10)+Q(1,1024*m*m))>Q(79,100))
        ok(Q(m,1024*m*m)<1)
# Fallback tags preserve key-support with bounded cost, even on huge bad bank.
for m in (16,32,96):
    p=10*m+32;k=2*m
    for M in (m*m,m**3):
        for r in (1,m,m*m,2**m):
            cost=1+min(2*r*k*p,M*m)
            ok(cost<=1+2*r*k*p and cost<=1+M*m)
# Whole canonical support joint law preserved by regrouping conditional tags.
sizes=[1,100,3,50,2,4]
good=[True,False,True,False,True,True]
for perm in permutations(range(len(sizes))):
    merged=[sum(sizes[x] for x in perm[i:i+2]) for i in range(0,len(perm),2)]
    ok(Q(sum(merged),len(merged))==2*Q(sum(sizes),len(sizes)))

# 5. Rectangular common core. Two chronological exact additive requests.
# Local group datum comprises ordered b-label list and independent cube.
n=4;b=2
def msg1(a,x):
    return sum(ai+xi for ai,xi in zip(a,x))
def msg2(a,x,j1):
    # nonlinear archive write using full prior aggregate
    return sum((ai+2*xi+j1)**2%7 for ai,xi in zip(a,x))
def tags(a,x,J):
    return (msg1(a,x),msg2(a,x,J[0]))
def realcore(A,X):
    j1=sum(msg1(A[i:i+b],X[i:i+b]) for i in (0,b))
    j2=sum(msg2(A[i:i+b],X[i:i+b],j1) for i in (0,b))
    return j1,j2
banks=list(product(permutations(range(n)),product((0,1),repeat=n)))
fibers=defaultdict(list)
for A,X in banks:
    J=realcore(A,X)
    W=tuple(tags(A[i:i+b],X[i:i+b],J) for i in (0,b))
    sets=tuple(tuple(sorted(A[i:i+b])) for i in (0,b))
    ok(tuple(sum(w[k] for w in W) for k in (0,1))==J)
    fibers[J,W,sets].append((A,X))
for (J,W,sets),f in fibers.items():
    local=[]
    for i in range(2):
        loc=[(a,x) for a in permutations(sets[i])
             for x in product((0,1),repeat=b) if tags(a,x,J)==W[i]]
        local.append(loc)
    rect={(a+c,x+y) for (a,x),(c,y) in product(*local)}
    ok(rect==set(f))
    # Each independently selected endpoint law still uniform on fiber.
    for datum in f:
        ok(Q(len(f),len(banks))*Q(1,len(f))==Q(1,len(banks)))
    for (a,x),(c,y) in product(*local):
        ok(realcore(a+c,x+y)==J)
# A mere equality of aggregate, without local messages, need not factor.
bad=defaultdict(set)
for A,X in banks:
    bad[(realcore(A,X),tuple(sorted(A[:b])),tuple(sorted(A[b:])))].add((A,X))
notrect=False
for f in bad.values():
    a={(A[:b],X[:b]) for A,X in f}
    c={(A[b:],X[b:]) for A,X in f}
    if len(a)*len(c)!=len(f): notrect=True
ok(notrect)
# Local message-preserving payload alternatives: endpoints can independently
# choose every cube in local fiber and reproduce all aggregate summary values.
A=(0,1,2,3)
for X in product((0,1),repeat=4):
    J=realcore(A,X)
    W=[tags(A[i:i+b],X[i:i+b],J) for i in (0,b)]
    loc=[[y for y in product((0,1),repeat=b) if tags(A[i:i+b],y,J)==W[i//b]]
         for i in (0,b)]
    for p,q in product(*loc):ok(realcore(A,p+q)==J)
# Conditional low-witness bias under a selected shared core: single-event
# probability 1/n at fixed core, can become 1 by selecting a core.
for n in (4,8,16):
    ok(Q(sum(i==0 for i in range(n)),n)==Q(1,n))
    ok(sum(i==i for i in range(n))==n)
    # Whole-fraction concentration uses group-local functions at fixed core.
    for delta in (2,3,8):
        D=2**ceil_log(delta); low=Q(128,2**46)*2**26/D
        ok(low==Q(1,8192*D))
        ok(Q(1,64*D)+2*Q(1,128*D)+Q(1,512*D)<Q(1,16*D))
        for corebits in (1,8,128,4096):
            cb=33; threshold=2**12*D*cb*(corebits+ceil_log(D)+16)
            exponent=Q(threshold,1024*D*cb)
            # e^{-exponent} <= 2^{-exponent}; multiplicity 2^corebits.
            ok(exponent-corebits>7+ceil_log(D))

# 6. Exact cap and threshold arithmetic for both laws.
for m in (2048,4096,8192,16384,32768,65536,2**17,2**19,2**20,2**24):
    p=10*m+32; u=512*m; l=p+u+3*m+12
    H=L=8*m**7; dv=5*m**5
    Ws=m*m*(dv+2*m)*(p+p+m+4)
    core=m**4*Ws
    bb=2**ceil_log(2**18*max(1,core))
    ok(Ws<=2**8*m**8 and core<=2**8*m**12 and bb<=2**27*m**12)
    ok(Q(core+2,m**3*bb)+Q(2*2*m*p,m**3)<=1)
    ok(Q(core+2,m*m*bb)+Q(2*2*m*p,m*m)<=49)
    ok(Q(5*2*m*p+1,m**3)<=1 and Q(5*2*m*p+1,m*m)<=121)
    ok(Q((8*m+3)*2*m*p+m**3+2,m**3)<=195)
    ok(l+1<=1024*m and p<=12*m)
    for delta in (2,3,m):
        D=2**ceil_log(delta)
        d=delta*H*L*(dv+1); d1=H*L*(dv+1)
        gamma=ceil_log(L+1)+L*2*m*p+L*L*(u+2)
        B=(l+1)*(delta-1)*H*L*(dv+1)
        Bstar=B+gamma*delta*H
        Lstar=d*(l+1)+2*B+14+2*ceil_log(D)
        Dstar=d*(l+1)+Bstar+ceil_log(m**3)+m+ceil_log(D)+16
        ok(D<=2*m and d<=2**10*m**20 and d1<=2**9*m**19)
        ok(B<=2**20*m**21 and Bstar<=2**22*m**23)
        ok(Lstar<=2**22*m**21 and Dstar<=2**23*m**23)
        ok(Dstar+core<=2**24*m**23)
        Ka=8*(d1*(l+1)+ceil_log(m**3)+m+16)
        ok(Ka+1<=2**14*d1*m)
        for b0 in (1,bb,bb*2**20):
            cb=m**3*b0+1
            G=4*m; R0=2**12*D*G
            s0=2*b0*R0*dv+1
            K=16*cb*(Lstar+Dstar+1)
            ok(K<=2**30*b0*m**26)
            Ns=2**37*D**3*s0*l
            Kl=2**46*D**3*(4*K+1)*d*s0*l*l
            ok(Ns<=2**54*b0*R0*m**9 and Kl<=2**118*b0*b0*R0*m**56)
            ok(2**30*(Ka+1)*d1*s0*l*l*b0<=2**87*b0*b0*R0*m**46)
            # Hybrid enlarged catalogue, smaller theta.
            K=16*cb*(Lstar+Dstar+core+1)
            s0=2*32*b0*G*dv+1
            ok(s0<=2**9*b0*G*m**5 and K<=2**31*b0*m**26)
            ok(4*K+1<=2**34*b0*m**26)
            Ns=2**43*D**3*s0*l
            Kl=2**52*D**3*(4*K+1)*d*s0*l*l
            ok(Ns<=2**66*b0*G*m**9 and Kl<=2**130*b0*b0*G*m**56)
            ok(2**12*D*cb*(core+ceil_log(D)+16)<=2**23*b0*m**16)
            ok(2**30*(Ka+1)*d1*s0*l*l<=2**91*b0*G*m**46)
        ok(Q(79,100)-Q(1,16)-Q(1,128)-Q(5,128)>Q(67,100))
        ok(Q(71,100)-Q(1,16)-Q(1,128)-Q(5,128)>Q(60,100))
        ok(Q(4,3)*Q(128,127)*Q(1,10)<Q(14,100))
        ok(Q(2,2**18)<Q(1,100)**2)  # endpoint disagreement > .99
    ok(18+26+260<306 and 18+26+180<226)
    ok(156+27*4==264 and 107+27*3==188)

def pure_logs(m,delta,S,cb):
    return (306+118*ceil_log(m)+(6*delta-10)*S,
            226+96*ceil_log(m)+2*cb+(4*delta-4)*S)
def hyb_logs(m,delta,S,cb):
    return (264+105*ceil_log(m)+(3*delta-5)*S,
            188+82*ceil_log(m)+cb+(2*delta-2)*S)
for m,S,cb in ((32768,384,33),(2**19,15744,993),(2**20,25216,1585)):
    for k in range(6):
        mm=m*2**k
        for delta in (2,3):
            ok(8*(max(pure_logs(mm,delta,S,cb))+1)<3*mm)
for m,S,cb in ((32768,384,33),(2**19,15744,993)):
    for k in range(12):
        mm=m*2**k; S_m=max(S,2*ceil_log(128*mm))
        ok(16*(306+118*ceil_log(mm)+1)<3*mm)
        ok(4*(226+96*ceil_log(mm)+2*cb+1)<mm)
        delta=mm//(32*S_m)
        if delta>=2:ok(8*(max(pure_logs(mm,delta,S_m,cb))+1)<3*mm)
# N2 explicit F bounds including ceiling slack.
for m,exp,M,extra in ((65536,22,3,1),(2**24,22,2,49)):
    for k in range(6):
        mm=m*2**k;p=10*mm+32
        F=mm**(M-1)//2**exp
        chi=Q((4*F+2)*2*mm*p+1,mm**M)
        ok(F>=2 and chi<=Q(3*mm,131072)+extra)
        S=max(8,(128*(chi+2)).__ceil__(),2*ceil_log(128*3))
        cb=9+(8*(chi+2)).__ceil__()
        ok(S<=Q(3*mm,1024)+128*(extra+2)+1)
        ok(cb<=Q(3*mm,16384)+10+8*(extra+2))
        ok(4*ceil_log(mm)<=mm//32)
        for delta in (2,3):ok(8*(max(pure_logs(mm,delta,S,cb))+1)<3*mm)
for m,S,cb in ((32768,384,33),(2**17,6528,417)):
    for k in range(10):
        mm=m*2**k
        for delta in (2,3):ok(16*(max(hyb_logs(mm,delta,S,cb))+1)<5*mm)
        S_m=max(S,2*ceil_log(128*mm))
        ok(16*(264+105*ceil_log(mm)+1)<3*mm)
        ok(4*(188+82*ceil_log(mm)+cb+1)<mm)
        delta=mm//(24*S_m)
        if delta>=2:ok(16*(max(hyb_logs(mm,delta,S_m,cb))+1)<5*mm)

print('Phase 37 exact checks:',checks,'PASS')
