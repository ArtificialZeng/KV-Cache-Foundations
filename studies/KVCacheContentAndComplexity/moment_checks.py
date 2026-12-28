from fractions import Fraction as F
from math import comb

def poly_mul(a,b):
    c=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b): c[i+j]+=x*y
    return c
def poly_eval(p,x):
    a=F(0)
    for q in reversed(p): a=a*x+q
    return a
def newton(p):
    # monic ascending, sums p_k, p0=n
    n=len(p)-1
    a=list(reversed(p))
    s=[F(n)]
    for k in range(1,n+1):
        s.append(-sum(a[j]*s[k-j] for j in range(1,k))-k*a[k])
    return s
def run():
    checks=0
    for n in range(2,33):
        p=[F(1)]
        for j in range(1,n+1):p=poly_mul(p,[-j,1])
        endpoints=[(F(j)-F(1,4),F(j)+F(1,4)) for j in range(1,n+1)]
        margin=min(abs(poly_eval(p,x)) for pair in endpoints for x in pair)
        for den in range(2,10):
            q=p[:];q[0]+=margin/den
            for a,b in endpoints:
                assert poly_eval(p,a)*poly_eval(p,b)<0;checks+=1
                assert poly_eval(q,a)*poly_eval(q,b)<0;checks+=1
            s=newton(p);t=newton(q)
            assert s==[sum(F(j)**k for j in range(1,n+1)) for k in range(n+1)];checks+=1
            assert s[:n]==t[:n];checks+=1
            assert s[n]-t[n]==n*margin/den;checks+=1
            for scale in (F(1,2),F(1,10),F(1,100)):
                pp=[p[i]*scale**(n-i) for i in range(n+1)]
                qq=[q[i]*scale**(n-i) for i in range(n+1)]
                x,y=newton(pp),newton(qq)
                assert x==[a*scale**k for k,a in enumerate(s)];checks+=1
                assert y==[a*scale**k for k,a in enumerate(t)];checks+=1
                assert x[n]-y[n]==n*margin/den*scale**n;checks+=1
        # formal m'=a*m recursion, reconstruct derivatives exactly.
        m=[sum(F(j)**k for j in range(1,n+1))/n for k in range(n+1)]
        a=[]
        for k in range(n):
            a.append(m[k+1]-sum(F(comb(k,i))*a[i]*m[k-i] for i in range(k)))
            assert m[k+1]==sum(F(comb(k,i))*a[i]*m[k-i] for i in range(k+1));checks+=1
    return checks
if __name__=='__main__':print(run())
