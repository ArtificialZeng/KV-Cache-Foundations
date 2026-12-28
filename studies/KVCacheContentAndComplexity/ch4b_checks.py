"""Exact supporting certificates for depth variation and buffer bounds.

Discrete spectral identities and finite examples use integers/Fraction.
Logarithmic tests use rigorous rational Taylor enclosures, not floating point.
"""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
from math import comb

def run():
    count=0
    def ck(v):
        nonlocal count
        assert v
        count+=1
    def add(p,q):
        z=[0]*max(len(p),len(q))
        for i,x in enumerate(p):z[i]+=x
        for i,x in enumerate(q):z[i]+=x
        while len(z)>1 and not z[-1]:z.pop()
        return z
    def neg(p):return [-x for x in p]
    def mul(p,q):
        z=[0]*(len(p)+len(q)-1)
        for i,x in enumerate(p):
            for j,y in enumerate(q):z[i+j]+=x*y
        while len(z)>1 and not z[-1]:z.pop()
        return z
    # Characteristic polynomials in x=2-lambda: U recurrence.
    U=[[1],[0,1]]
    for j in range(2,81):U.append(add(mul([0,1],U[-1]),neg(U[-2])))
    d0,d1=[1],[-1,1]
    for m in range(1,81):
        if m==1:d=d1
        else:d=add(mul([0,1],d1),neg(d0));d0,d1=d1,d
        ck(d==add(U[m],neg(U[m-1])))
        # Free path of size m+1; final diagonal x-1.
        prev=U[m-1] if m==1 else add(U[m-1],neg(U[m-2]))
        free=add(mul([-1,1],d),neg(prev))
        ck(free==mul([-2,1],U[m]))
    # Exact total variation path bounds, pairwise variance and sharp jumps.
    for s in range(2,7):
        for x in product(range(-2,3),repeat=s):
            mean=F(sum(x),s);G=sum(abs(b-a)for a,b in zip(x,x[1:]));cen=sum((a-mean)**2 for a in x)
            ck(cen==F(sum((x[i]-x[j])**2 for i in range(s)for j in range(i)),s))
            ck(cen<=F((s*s)//4,s)*G*G)
            for r in range(s):
                ck(sum((a-x[r])**2 for a in x)<=max(r,s-1-r)*G*G)
        x=[0]*(s//2)+[1]*(s-s//2);mean=F(sum(x),s)
        ck(sum((a-mean)**2 for a in x)==F((s*s)//4,s))
        for r in range(s):
            x=[0]*s
            if r>=s-1-r:
                for i in range(r):x[i]=1
            else:
                for i in range(r+1,s):x[i]=1
            ck(sum((a-x[r])**2 for a in x)==max(r,s-1-r))
    # Greedy grouping by accumulated movement.
    for n in range(2,8):
        for edges in product(range(3),repeat=n-1):
            G=sum(edges)
            for k in range(1,n+1):
                budget=F(G,k);groups=[0]
                for e in edges:
                    if groups[-1]+e>budget:groups.append(0)
                    else:groups[-1]+=e
                ck(len(groups)<=k);ck(max(groups)<=budget)
    # Balanced integer compositions minimize both exact arithmetic progression losses.
    for L in range(2,33):
        for k in range(1,L+1):
            q,r=divmod(L,k)
            sizes=[q+1]*r+[q]*(k-r)
            for f in (lambda s:F(s*(s*s-1),12),lambda s:F(s*(s-1)*(2*s-1),6)):
                @lru_cache(None)
                def opt(n,j):
                    if j==1:return f(n)
                    return min(f(s)+opt(n-s,j-1)for s in range(1,n-j+2))
                ck(opt(L,k)==sum(f(s)for s in sizes))
    # Rational likelihood tilts and sharp squared TV envelope.
    def norm(xs):
        S=sum(xs);return [F(x,S) for x in xs]
    def tv(p,q):return sum(abs(x-y)for x,y in zip(p,q))/2
    # Rigorous log enclosure via atanh series, valid at every positive rational.
    @lru_cache(None)
    def logi(x):
        x=F(x);z=(x-1)/(x+1);z2=z*z;term=z;v=F(0);N=72
        for j in range(N):v+=2*term/(2*j+1);term*=z2
        rem=2*abs(term)/((2*N+1)*(1-z2))
        return v-rem,v+rem
    def jsint(p,q):
        lo=hi=F(0)
        for x,y in zip(p,q):
            for w in (x,y):
                if w:
                    a,b=logi(2*w/(x+y));lo+=w*a/2;hi+=w*b/2
        return lo,hi
    for weights in product(range(1,5),repeat=3):
        p=norm(list(weights))
        for rs in product((F(1,4),F(1),F(4)),repeat=3):
            q=norm([x*y for x,y in zip(p,rs)]);v=tv(p,q)
            a,b=min(rs),max(rs)
            ck(((1+v)/(1-v))**2<=b/a)
            if a==b:ck(v==0);continue
            lo,hi=jsint(p,q);dl,dh=logi(b/a)
            ck(hi<=dl*dl/32)
            s=F(2) if b/a==4 else F(4)
            p0=[s/(1+s),1/(1+s)];q0=p0[::-1]
            j0,j1=jsint(p0,q0)
            # Equality exactly occurs for endpoint tilts and swapped masses.
            pb=sum(x for x,r in zip(p,rs)if r==b)
            qb=sum(x for x,r in zip(q,rs)if r==b)
            if all(r in (a,b)for r in rs)and pb+qb==1:
                ck(pb==1/(1+s)and qb==s/(1+s))
            else:ck(hi<=j0)
    # Old mass refinement: exact secant TV bound for nonendpoint tilts.
    for weights in product(range(1,6),repeat=3):
        p=norm(list(weights));m=p[1]+p[2];a,b=F(1,2),F(2)
        Za=1-m+m*a;Zb=1-m+m*b
        for r1,r2 in product((a,F(3,4),F(1),F(3,2),b),repeat=2):
            Z=p[0]+p[1]*r1+p[2]*r2;q=[p[0]/Z,p[1]*r1/Z,p[2]*r2/Z]
            R=(p[1]*r1+p[2]*r2)/m;lam=(R-a)/(b-a)
            qmass=sum(q[1:]);ck(qmass==m*R/Z);ck(qmass<=m*b/Zb)
            v=tv(p,q)
            bound=(Z-Za)*(b-Z)/((b-a)*Z)if Z>=1 else (Zb-Z)*(Z-a)/((b-a)*Z)
            ck(v<=bound)
            if r1 in (a,b)and r2 in (a,b):ck(v==bound)
            if r1==r2==1:ck(v==0)
    # Exact affine error propagation and storage counts.
    for L in range(1,8):
        for ls in product((F(1,2),F(1),F(2)),repeat=L):
            e=F(1,3);eta=[F(i+1,7)for i in range(L)]
            for a,b in zip(ls,eta):e=a*e+b
            P=F(1);rhs=F(0)
            for a,b in zip(reversed(ls),reversed(eta)):rhs+=b*P;P*=a
            ck(e==P/3+rhs)
    for L,T,B,C,k in product(range(1,8),range(1,12),range(1,5),range(1,5),range(1,8)):
        if k>L:continue
        R=min(T,B*C)
        ck(F(k*(T-R)+L*R,L*T)==F(k,L)+(1-F(k,L))*F(R,T))
    return count

if __name__=="__main__":
    print(run())
