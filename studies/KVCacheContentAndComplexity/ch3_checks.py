"""Exact finite algebra supporting Study III output-space results."""
from fractions import Fraction as F
from itertools import product, combinations, combinations_with_replacement


def solve(A,b):
    n=len(A)
    a=[list(map(F,r))+[F(x)] for r,x in zip(A,b)]
    for j in range(n):
        h=next(i for i in range(j,n) if a[i][j])
        a[j],a[h]=a[h],a[j]
        d=a[j][j]; a[j]=[x/d for x in a[j]]
        for i in range(n):
            if i==j: continue
            d=a[i][j]
            if d: a[i]=[x-d*y for x,y in zip(a[i],a[j])]
    return [r[-1] for r in a]


def rank(rows):
    a=[list(map(F,r)) for r in rows]; m=len(a)
    if not m:return 0
    n=len(a[0]); h=0
    for j in range(n):
        p=next((i for i in range(h,m) if a[i][j]),None)
        if p is None:continue
        a[h],a[p]=a[p],a[h];d=a[h][j]
        a[h]=[x/d for x in a[h]]
        for i in range(h+1,m):
            d=a[i][j]
            if d:a[i]=[x-d*y for x,y in zip(a[i],a[h])]
        h+=1
        if h==m:break
    return h


def dot(x,y):return sum(a*b for a,b in zip(x,y))


def run():
    count=0
    def check(v):
        nonlocal count
        assert v
        count+=1
    # Strict enclosing simplex and exact barycentric reconstruction.
    for r in range(1,5):
        b=3*r+1
        vertices=[[-b]*r]+[[(-b+b*(r+1)) if i==j else -b for j in range(r)] for i in range(r)]
        for x in product(range(-2,3),repeat=r):
            a=[F(y+b,b*(r+1)) for y in x]
            p=[1-sum(a)]+a
            check(min(p)>0 and sum(p)==1)
            check([dot(p,[v[j] for v in vertices]) for j in range(r)]==list(x))
            check(all(p[j]/p[0]>0 for j in range(1,r+1)))
    # Shared-vs-separate dimension; exact two-atom probabilities (1/3,2/3).
    for L in range(1,25):
        e=[[int(i==j) for j in range(L)] for i in range(L)]
        check(rank(e)==L)
        for v in e:
            neg=[-x for x in v]; pos=[2*x for x in v]
            check([F(2,3)*a+F(1,3)*b for a,b in zip(neg,pos)]==[0]*L)
            check([F(1,3)*a+F(2,3)*b for a,b in zip(neg,pos)]==v)
    # Exact sign-transition lower bound for all binary sequences through length 13.
    for M in range(2,14):
        alt=tuple((-1)**i for i in range(M))
        for s in product((-1,1),repeat=M):
            runs=1+sum(a!=b for a,b in zip(s,s[1:]))
            err=sum(a!=b for a,b in zip(s,alt))
            check(2*err>=M-runs)
    # Vandermonde interpolation at q_i=log z_i, exact rational scores.
    for M in range(2,13):
        zs=list(range(2,M+2)); A=[[z**j for j in range(M)] for z in zs]
        for y in ( [(-1)**i for i in range(M)], [i*i-3*i for i in range(M)] ):
            rhs=[t*sum(row) for t,row in zip(y,A)]
            v=solve(A,rhs)
            for t,row in zip(y,A):check(dot(row,v)==t*sum(row))
    # 3-PARTITION reduction: all bounded six-item sorted instances, exact group test.
    yes=no=0
    for B in range(9,25):
        vals=range(B//4+1,(B+1)//2)
        for aa in combinations_with_replacement(vals,6):
            if sum(aa)!=2*B:continue
            triple=any(sum(aa[i] for i in G)==B for G in combinations(range(6),3))
            # Any exact two groups must have both capacity B.
            pool=False
            for mask in range(1,1<<6):
                b1=sum(x for i,x in enumerate(aa) if mask>>i&1)
                if b1<=B and 2*B-b1<=B:pool=True
            check(triple==pool)
            yes+=triple;no+=not triple
    check(yes>0 and no>0)
    # NMF strict-positive closure: I2 approached by positive row mixers.
    for k in range(2,101):
        eps=F(1,k);p=[[1-eps/2,eps/2],[eps/2,1-eps/2]]
        check(all(sum(r)==1 and min(r)>0 for r in p))
        check(sum((p[i][j]-int(i==j))**2 for i in range(2) for j in range(2))==eps**2)
    # Exact likelihood-ratio TV bound, squaring the equivalent radical inequality.
    ps=[tuple(F(x,8) for x in (a,b,8-a-b)) for a in range(1,7) for b in range(1,8-a)]
    for p,q in product(ps,repeat=2):
        tt=[b/a for a,b in zip(p,q)]; a=min(tt);b=max(tt)
        tv=sum(abs(x-y) for x,y in zip(p,q))/2
        check(a<=1<=b and tv<1)
        if a<b:
            check(tv<=(1-a)*(b-1)/(b-a))
        check(b/a>=((1+tv)/(1-tv))**2)
    # Two-point exact bounded-domain equality for e^(2RK)=z.
    for z in range(2,101):
        pH=F(z,z+1);pL=1-pH
        tanh=F(z-1,z+1)
        check(pH-pL==tanh)
        check(1-tanh==F(2,z+1))
    # Width-one softmax probabilities along rational z=e^t (unit masses).
    for keys in combinations(range(-3,4),4):
        zs=[F(1,8),F(1,4),F(1,2),F(1),F(2),F(4),F(8)]
        rows=[]
        for z in zs:
            weights=[z**a for a in keys];p=[w/sum(weights) for w in weights];rows.append(p)
        for j in range(4):
            diff=[rows[i+1][j]-rows[i][j] for i in range(len(rows)-1)]
            signs=[1 if d>0 else -1 for d in diff if d]
            check(all(not (a==-1 and b==1) for a,b in zip(signs,signs[1:])))
            check(sum(abs(d) for d in diff)<=2)
    # Bias-based approximate identity matrix exactly rational with masses implied
    # by A=log z and integer t_j=j, then exact inverse and value slack.
    for M in range(2,9):
        z=F(100)
        P=[]
        for i in range(M):
            w=[z**(-(i-j)**2) for j in range(M)]
            P.append([x/sum(w) for x in w])
        y=[F((-1)**i,2) for i in range(M)]
        v=solve(P,y)
        check(max(abs(x) for x in v)<1)
        for r,t in zip(P,y):check(dot(r,v)==t)
    # Latent projection singular-value inequality for rational stochastic
    # symmetric matrix with singular values 1 and |2a-1|.
    for a in (F(i,11) for i in range(1,11)):
        for x,y in product(range(-4,5),repeat=2):
            v=(x,y);Pv=(a*x+(1-a)*y,(1-a)*x+a*y)
            check((2*a-1)**2*dot(v,v)<=dot(Pv,Pv)<=dot(v,v))
    p=(F(1,2),F(1,2));x=(1,1);z=(2,0)
    check(dot(p,x)==dot(p,z)==1 and rank([x,z])==2)
    return count

if __name__=='__main__':print(run())
