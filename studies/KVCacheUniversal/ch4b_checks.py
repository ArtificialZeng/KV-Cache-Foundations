from fractions import Fraction as F
from itertools import product
from functools import lru_cache

def rank(rows):
    a=[list(map(F,r)) for r in rows]; m=len(a)
    if not m:return 0
    n=len(a[0]);h=0
    for j in range(n):
        p=next((i for i in range(h,m) if a[i][j]),None)
        if p is None:continue
        a[h],a[p]=a[p],a[h];d=a[h][j];a[h]=[x/d for x in a[h]]
        for i in range(h+1,m):
            d=a[i][j]
            if d:a[i]=[x-d*y for x,y in zip(a[i],a[h])]
        h+=1
        if h==m:break
    return h
def parts(n):
    if n==0:
        yield [];return
    for P in parts(n-1):
        yield P+[[n-1]]
        for i in range(len(P)):yield [G+[n-1] if j==i else G[:] for j,G in enumerate(P)]
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def gram(A):return [[sum(r[i]*r[j] for r in A) for j in range(len(A[0]))] for i in range(len(A[0]))]
@lru_cache(None)
def logiv(x):
    u=(x-1)/(x+1);N=24
    v=2*sum(u**(2*j+1)/F(2*j+1) for j in range(N))
    e=2*abs(u)**(2*N+1)/(F(2*N+1)*(1-u*u))
    return v-e,v+e
def sqiv(lo,hi):
    return (0 if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
def run():
    count=0
    def check(x):
        nonlocal count
        assert x
        count+=1
    A=[(1,0),(1,0),(0,1),(0,1)]
    B=[(F(1),F(0)),(F(0),F(1)),(F(3,5),F(4,5)),(F(-4,5),F(3,5))]
    check(gram(A)==gram(B)==[[2,0],[0,2]])
    pp=list(parts(4));check(len(pp)==15)
    check(min(len(P) for P in pp if max(rank([A[i] for i in G]) for G in P)<=1)==2)
    check(min(len(P) for P in pp if max(rank([B[i] for i in G]) for G in P)<=1)==4)
    def cost(G):
        if len(G)==1:return 0
        if len(G)==2:return 1-abs(dot(B[G[0]],B[G[1]]))
        return len(G)-2
    check(min(sum(cost(G) for G in P) for P in pp if len(P)<=2)==F(2,5))
    for v in B:check(dot(v,v)==1)
    for M in range(2,101):
        a=F(M)
        for j in (1,2):
            w=a+a**(-j);p=(a/(1+w),a**(-j)/(1+w),1/(1+w))
            q=((w-1)/(1+w),1/(1+w),1/(1+w))
            check(sum(p)==sum(q)==1 and min(q)>0)
            check(p[2]==q[2])
            check(sum(abs(x-y) for x,y in zip(p,q))/2<1/a)
    for a,b,c,d in product(range(1,9),repeat=4):
        w=F(a+b,c+d)
        check(w*c+w*d==a+b)
        check(w*c/(w*c+w*d)==F(c,c+d))
    for entries in product(range(-1,2),repeat=6):
        X=[entries[:3],entries[3:]]
        Y=[[F(x)-F(sum(r),3) for x in r] for r in X]
        check(rank(Y)<=rank(X)<=rank(Y)+1)
    R=(F(2,5),F(1,5));V=(0,1);feat=(1,0);W=R[1]/R[0]
    check(rank([feat,V])==2)
    check(dot(R,V)==dot(R,feat)*W)
    probs=[(F(a,7),F(b,7),F(7-a-b,7)) for a in range(1,6) for b in range(1,7-a)]
    for p,q in product(probs,repeat=2):
        if p==q:continue
        mid=[(x+y)/2 for x,y in zip(p,q)]
        lo=hi=F(0)
        for dist in (p,q):
            for x,z in zip(dist,mid):
                l,h=logiv(x/z);lo+=x*l/2;hi+=x*h/2
        mu=min(p);ds=sum((x-y)**2 for x,y in zip(p,q))
        check(lo>=ds/8)
        sl=sh=F(0)
        for j in (0,1):
            l,h=logiv((p[j]*q[2])/(q[j]*p[2]));a,b=sqiv(l,h);sl+=a;sh+=b
        check(hi<=sl/8)
        if min(q)>=mu/2:check(lo>=mu*mu*sh/(32*3))
        else:check(lo>=mu*mu/32)
    return count
if __name__=='__main__':print(run())
