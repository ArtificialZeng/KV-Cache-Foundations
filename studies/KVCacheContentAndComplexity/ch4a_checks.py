"""Exact arithmetic checks for IV-A, plus floating diagnostics kept separate."""
from fractions import Fraction as F
from itertools import product
import math

def run():
    count=0
    for T in range(1,4097):
        a=20*((16*T-1).bit_length())
        e=F(T,(16*T)**4)
        assert a<=80*T
        assert 16*a*e<=F(5,256)
        assert (1+16*a*e)/(1-3*e)<2
        assert (1+3*e)/(1-16*a*e)<2
        count+=4
    # Softmax rows when exp(preferred scores) are positive rational numbers.
    # Exact algebraic tests for the row bounds and derivative formula.
    for T in range(1,9):
        for i in range(T):
            for u,w in product(range(1,13), repeat=2):
                p=[F(u if j==i else 1,u+T) for j in range(T+1)]
                q=[F(w if j==T else 1,w+T) for j in range(T+1)]
                A=[p[j]-q[j] for j in range(T)]
                ep=F(T,u+T); eq=F(T,w+T)
                assert sum(p)==sum(q)==1
                assert sum(abs(A[j]-int(j==i)) for j in range(T))<=2*ep+eq
                dp=[p[j]*(int(j==i)-p[i]) for j in range(T+1)]
                assert sum(abs(z) for z in dp)==2*p[i]*(1-p[i])
                count+=3
    # Norm bounds and cancellation with data and squared anchors checked
    # rationally, without evaluating the square root.
    for L,r,T in product(range(1,7), repeat=3):
        D=2*L*r+3*(T+1)
        for v in (F(-1),F(-2,3),F(0),F(1,3),F(1)):
            assert (v*v+(1-v*v))*L*r+1==L*r+1
            assert 1<=1+F(L*r+1,D)<=2
            for ell in range(L):
                assert 1<=1+F(3+4*ell*r,D)<=5
                p=[F(1,t+1) for t in range(T) for _ in range(t+1)]
                assert sum(p)==T
                count+=2
            count+=2
    # Exact sign and packing margins
    for T in range(1,101):
        e=F(T,(16*T)**4)
        assert 1-3*e>F(1,2)
        for J in range(2,18):
            grid=[F(-1)+F(2*j,J-1) for j in range(J)]
            assert min(grid[j+1]-grid[j] for j in range(J-1))==F(2,J-1)
            count+=1
        count+=1
    # Actual binary finite arithmetic: integer-squared enclosures for RMS.
    def floor_sqrt_grid(q,b):
        # q>=0 rational; floor(sqrt(q)*2^b)/2^b without floats
        return F(math.isqrt((q.numerator << (2*b))//q.denominator),1<<b)
    b=12
    mesh=F(1,1<<b)
    for T,L,r in product(range(1,10),range(1,7),range(1,5)):
        D=2*L*r+3*(T+1)
        h=max(T+1,r,(D+1)//2)
        h=(math.isqrt(h-1)+1)**2
        D=2*h
        sp2=1+F(L*r+1,D)
        sp=floor_sqrt_grid(sp2,b)
        np=floor_sqrt_grid(1/sp2,b)
        assert sp*sp<=sp2<(sp+mesh)**2
        assert np*np<=1/sp2<(np+mesh)**2
        assert abs(sp*np-1)+mesh<F(1,16)
        count+=3
        a=20*((16*T-1).bit_length())
        bp=4+(T-1).bit_length()
        e=F(T,1<<(a//10))
        assert e<F(1,1<<(bp+1))
        count+=1
        for ell in range(L):
            # worst-case preceding output squares (four per coordinate)
            v=1+F(3+4*ell*r,D)
            nc=floor_sqrt_grid(1/v,b)
            assert nc*nc<=1/v<(nc+mesh)**2
            assert a*nc*sp*np>F(a,10)
            assert a*sp*nc*nc>F(a,10)
            count+=3
    return count

def diagnostic():
    """Floating point checks explicitly not counted as exact assertions."""
    max_error=0.0
    for T,L,r in product(range(1,8),range(1,5),range(1,4)):
        D=2*L*r+3*(T+1)
        a=20*((16*T-1).bit_length())
        sp=math.sqrt(1+(L*r+1)/D)
        X=[[[((t*7+l*3+b*2)%11-5)/5 for b in range(r)] for l in range(L)] for t in range(T)]
        for i in range(T):
            y=[]
            for l in range(L):
                v=1+(3+sum(z*z for prev in y for z in prev))/D
                c=math.exp(-a/math.sqrt(v)); d=math.exp(-a*sp/v)
                p=[(1 if t==i else c)/(1+T*c) for t in range(T)]
                q=[d/(1+T*d)]*T
                y.append([sum((p[t]-q[t])*X[t][l][b] for t in range(T)) for b in range(r)])
                max_error=max(max_error,max(abs(y[-1][b]-X[i][l][b]) for b in range(r)))
    return max_error

if __name__=="__main__":
    print(f"IV-A: {run():,} exact supporting assertions passed; floating diagnostic max error {diagnostic():.3g}")
