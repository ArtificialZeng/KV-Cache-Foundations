from fractions import Fraction as Q
from itertools import product, combinations
from math import comb

def run():
    checks=0
    def ck(x):
        nonlocal checks
        assert x
        checks+=1

    def energy(p):
        n=len(p)
        return sum(t*t for t in p)-Q(1,n)

    def endpoint(n,k,kappa):
        return (kappa-1)**2*k*(n-k)/(n*(n+k*(kappa-1))**2)

    def rows(n,k,kappa):
        den=n+k*(kappa-1)
        for S in combinations(range(n),k):
            yield tuple((kappa if t in S else Q(1))/den for t in range(n))

    for n in range(2,10):
        for kappa in map(Q,(1,2,3,4,7)):
            target=Q(n)/(kappa+1)
            ks={target.numerator//target.denominator,
                -((-target.numerator)//target.denominator)}
            B=max(endpoint(n,k,kappa) for k in ks)
            ck(B==max(endpoint(n,k,kappa) for k in range(n+1)))
            ck(B<=(kappa-1)**2/(4*kappa*n))
            for k in range(n+1):
                for p in rows(n,k,kappa):
                    ck(sum(p)==1)
                    ck(max(p)<=kappa*min(p))
                    ck(energy(p)==endpoint(n,k,kappa)<=B)
            if kappa==1:continue
            k=max(ks,key=lambda k:endpoint(n,k,kappa))
            W=list(rows(n,k,kappa));m=comb(n,k)
            for a,b in product(range(n),repeat=2):
                gram=sum((p[a]-Q(1,n))*(p[b]-Q(1,n)) for p in W)
                ck(gram==m*B*Q(int(a==b)*n-1,n)/(n-1))

    # Arbitrary nonendpoint rows, exact rational grid.
    for n in range(2,6):
        for kap in (Q(3,2),Q(2),Q(5,2),Q(4)):
            B=max(endpoint(n,k,kap) for k in range(n+1))
            grid=[1+(kap-1)*Q(i,3) for i in range(4)]
            for z in product(grid,repeat=n):
                p=tuple(t/sum(z) for t in z)
                ck(energy(p)<=B)

    # Sylvester construction.
    H=[[1]]
    for j in range(1,8):
        H=[r+r for r in H]+[r+[-x for x in r] for r in H]
        n=len(H)
        for i,r in enumerate(H):
            ck(sum(r)==(n if i==0 else 0))
            for s in H:
                ck(sum(a*b for a,b in zip(r,s))==(n if r==s else 0))
        for kap in map(Q,(2,3,5)):
            alpha=(kap-1)/(kap+1)
            for r in H[1:]:
                p=tuple((1+alpha*x)/n for x in r)
                ck(sum(p)==1 and max(p)/min(p)==kap)
                ck(energy(p)==alpha**2/n)

    # Exact sparse arithmetic-progression spacing, binary rows and
    # adaptive halving at identical read/noise budgets.
    for j in range(1,8):
        n=2**j
        for kap in map(Q,(2,3,5)):
            alpha=(kap-1)/(kap+1)
            delta=2*alpha/(n*(n-1))
            p=[delta*(Q(n-1)/(kap-1)+i) for i in range(n)]
            ck(sum(p)==1 and p[-1]/p[0]==kap)
            ck(min(b-a for a,b in zip(p,p[1:]))==delta)
            for target in range(n):
                # Any noise of magnitude < alpha/n does not change bit.
                for bit in range(j):
                    out=(alpha/n if (target>>bit)&1 else -alpha/n)
                    for noise in (-alpha/(2*n),Q(0),alpha/(2*n)):
                        ck(int(out+noise>0)==((target>>bit)&1))
                S=list(range(n))
                for bit in range(j):
                    high=S[len(S)//2:]
                    den=n+(kap-1)*len(high)
                    lo=Q(1,den)-Q(1,n)
                    hi=kap/den-Q(1,n)
                    ck(hi-lo>=2*alpha/n)
                    mid=(lo+hi)/2
                    out=hi if target in high else lo
                    for noise in (-alpha/(2*n),alpha/(2*n)):
                        ck((out+noise>mid)==(target in high))
                    S=high if out>mid else S[:len(S)//2]
                ck(S==[target])

    # Joint noise cap algebra in the one-dimensional minimum
    # singular direction, and constant-archive derivative cancellation.
    for s,K,eta in product(map(Q,(1,2,3)),map(Q,(0,1,2)),map(Q,(0,1,2,4))):
        e=1-min(1,K*s)*max(0,1-eta/s)
        low=max(min(1,eta/s),1-K*max(0,s-eta))
        ck(e==low)
    for c,t in product(map(Q,(-3,0,2)),map(Q,(0,1,2,3))):
        u=(Q(1),Q(-2),Q(1))
        p0=(Q(1,2),Q(1,3),Q(1,6))
        b=(Q(1,30),Q(-1,30),Q(0))
        p=tuple(a+t*d for a,d in zip(p0,b))
        ck(sum(p)==1 and min(p)>0)
        y=sum(a*(c+t*x) for a,x in zip(p,u))
        ck(y==c+t*sum(a*x for a,x in zip(p0,u))
           +t*t*sum(d*x for d,x in zip(b,u)))

    # Softmax Jacobian algebra at rational p: quadratic form
    # positive and dominated by p_max times ||centered direction||².
    for n in range(2,6):
        for kap in (Q(2),Q(3)):
            for p in rows(n,n//2,kap):
                for v in product(range(-1,2),repeat=n):
                    mean=Q(sum(v),n);w=[x-mean for x in v]
                    var=sum(t*x*x for t,x in zip(p,w))-sum(t*x for t,x in zip(p,w))**2
                    ck(0<=var<=max(p)*sum(x*x for x in w))
                    ck(max(p)<=kap/(kap+n-1))

    # A feedback controller's noise-cancelled zero transcript,
    # even though its nonzero branches select different rows.
    for n in range(3,9):
        for m in range(1,n):
            v=[Q(1),Q(-1)]+[Q(0)]*(n-2)
            A0=[tuple(Q(1,n) for _ in range(n)) for _ in range(m)]
            for sign in (-1,1):
                x=[sign*t for t in v]
                y=[]
                for i in range(m):
                    row=A0[i] if not any(y) else tuple(
                        Q(2,n+1) if j==i%n else Q(1,n+1)
                        for j in range(n))
                    e=-sum(a*t for a,t in zip(A0[i],x))
                    y.append(sum(a*t for a,t in zip(row,x))+e)
                ck(y==[0]*m)

    return checks

if __name__=='__main__':
    print(run())
