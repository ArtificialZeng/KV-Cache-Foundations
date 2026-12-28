"""Chapter IV exact rational certificates (stdlib only).

The analytic statements for genuine softmax and RMSNorm are proved in ch4.tex;
these checks verify identities and selected lower-bound instances with certified
rational logarithm enclosures rather than floating-point tolerances.
"""
from fractions import Fraction as F
from itertools import product, combinations


def run():
    count = 0

    def ck(condition):
        nonlocal count
        assert condition
        count += 1

    def add(a, b):
        return tuple(x+y for x, y in zip(a, b))

    def sub(a, b):
        return tuple(x-y for x, y in zip(a, b))

    def mul(a, c):
        return tuple(c*x for x in a)

    def dot(a, b):
        return sum((x*y for x, y in zip(a,b)), F(0))

    def norm2(a,w=(1,1)):
        return sum((z*x*x for z,x in zip(w,a)), F(0))

    # Joint weighted endpoint seam, general number of increments, and radius.
    vectors = list(product(range(-2,3), repeat=2))
    for x,y in product(vectors,repeat=2):
        dx = sub(y,x)
        for a in [F(i,6) for i in range(7)]:
            m = add(x,mul(dx,a))
            for w in [(1,1),(0,3),(2,5)]:
                E = norm2(sub(m,x),w)+norm2(sub(y,m),w)
                ck(E == (a*a+(1-a)**2)*norm2(dx,w))
                ck(E >= norm2(dx,w)/2)
                ck((1-a)*norm2(x,w)+a*norm2(y,w)-norm2(m,w)==a*(1-a)*norm2(dx,w))
        A,B = norm2(dx,(1,2)), norm2(dx,(3,1))
        if A+B:
            a = B/(A+B)
            ck(A*a*a+B*(1-a)**2 == A*B/(A+B))
            for q in [F(i,5) for i in range(6)]:
                ck(A*q*q+B*(1-q)**2-A*B/(A+B)==(A+B)*(q-a)**2)
    for D in product(vectors[:9],repeat=3):
        total=add(add(D[0],D[1]),D[2])
        ck(sum(norm2(d) for d in D)-norm2(total)/3 == sum(norm2(sub(a,b)) for a,b in combinations(D,2))/3)

    # Exact rational logarithm intervals. log u = 2 atanh((u-1)/(u+1)).
    def log_interval(u, terms=18):
        u=F(u);r=(u-1)/(u+1)
        v=2*sum((r**(2*j+1)/F(2*j+1) for j in range(terms)),F(0))
        tail=2*abs(r)**(2*terms+1)/(F(2*terms+1)*(1-r*r))
        return v-tail,v+tail

    probs=[(F(i,8),F(j,8),F(8-i-j,8)) for i in range(1,7) for j in range(1,8-i)]
    for p,q in product(probs,repeat=2):
        eta=min(p+q);lower=F(0);di=[]
        for u,v in zip(p,q):
            m=(u+v)/2
            lu,_=log_interval(u/m);lv,_=log_interval(v/m)
            lower+=(u*lu+v*lv)/2
            di.append(log_interval(u/v))
        # Verify lower bound by an upper enclosure even without centering.
        upper=sum(max(abs(a),abs(b))**2 for a,b in di)
        ck(lower>=eta*upper/8)
        if p!=q:ck(lower>0)

    # Rotation/diagonal commutator and relative-shift score algebra.
    def mv(A,v):return tuple(dot(row,v) for row in A)
    def mt(A):return tuple(zip(*A))
    def mm(A,B):return tuple(tuple(dot(a,b) for b in mt(B)) for a in A)
    def md(A,B):return tuple(sub(a,b) for a,b in zip(A,B))
    for n in range(-5,6):
        t=F(n,3);c=(1-t*t)/(1+t*t);s=2*t/(1+t*t)
        R=((c,-s),(s,c))
        ck(mm(mt(R),R)==((1,0),(0,1)))
        for g1,g2 in product(range(-2,4),repeat=2):
            G=((g1,0),(0,g2));C=md(mm(G,R),mm(R,G))
            ck(C==((0,(g2-g1)*s),((g2-g1)*s,0)))
            ck(mm(mt(C),C)==(((g2-g1)**2*s*s,0),(0,(g2-g1)**2*s*s)))
            if s:ck((mm(mm(mt(R),G),R)==G)==(g1==g2))
            # score preservation under common position shift when product gains match
            h=F(3);W=((h,0),(0,h))
            ck(mm(mm(mt(R),W),R)==W)

    # RMSNorm exact rational radii: choose epsilon to make denominator rational.
    u=(F(3,5),F(4,5));v=(F(-4,5),F(3,5));ck(dot(u,v)==0)
    # d=2, epsilon chosen so s(r)=r*(1+t²)/(2 sqrt(2)t) is rational via
    # choosing epsilon=1/2 and Pythagorean rational r, s=chain; instead use d=4
    # and epsilon=1, r=2*(a²-1)/(2a), s=(a²+1)/(2a).
    directions=[(F(1),F(0),F(0),F(0)),(F(0),F(1),F(0),F(0)),(F(-1),F(0),F(0),F(0)),(F(3,5),F(4,5),F(0),F(0))]
    pairs=[]
    for a in range(2,9):
        r=F(a*a-1,a);s=F(a*a+1,2*a)
        ck(s*s==r*r/4+1)
        for u in directions:
            x=mul(u,r);fx=mul(x,1/s)
            ck(dot(fx,fx)==4-4/(s*s))
            J=tuple(tuple((F(i==j)/s)-x[i]*x[j]/(4*s**3) for j in range(4)) for i in range(4))
            ck(mv(J,u)==mul(u,1/s**3))
            for v in directions:
                if dot(u,v)==0:ck(mv(J,v)==mul(v,1/s))
            pairs.append((r,s,u,fx))
    for (r,s,u,x),(R,S,v,y) in product(pairs,repeat=2):
        f,g=r/s,R/S;dx=sub(x,y)
        ck(dot(dx,dx)==(f-g)**2+f*g*dot(sub(u,v),sub(u,v)))
        for a in [F(0),F(1,4),F(1,2),F(3,4),F(1)]:
            m=add(mul(x,1-a),mul(y,a))
            ck(4-dot(m,m)==4*((1-a)/s**2+a/S**2)+a*(1-a)*dot(dx,dx))
    return count


if __name__ == '__main__':
    print(f'chapter IV: {run():,} exact assertions')
