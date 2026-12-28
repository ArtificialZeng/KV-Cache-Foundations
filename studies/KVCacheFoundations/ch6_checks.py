from fractions import Fraction as F
from itertools import product, combinations

def run():
    count=0
    def ck(test):
        nonlocal count
        assert test
        count+=1
    # Every rational grid row satisfies the exact ratio-based variance envelope.
    for n in range(2,7):
        for k in range(2,6):
            for zs in product(range(1,k+1),repeat=n):
                u=F(sum(zs),n)
                p=[F(z,sum(zs)) for z in zs]
                ss=sum((z-F(1,n))**2 for z in p)
                ck(ss<=F((k-1)**2,4*k*n))
                ck(F(n)*sum(z*z for z in p)<=F(k+1,u)-F(k,u*u))
                ck(F(k+1,u)-F(k,u*u)<=F((k+1)**2,4*k))
    # Exact spectral budget attainment when number of high entries integral.
    for k in range(2,13):
        n=k+1
        z=[k]+[1]*k
        p=[F(t,sum(z)) for t in z]
        ck(sum((t-F(1,n))**2 for t in p)==F((k-1)**2,4*k*n))
    # Hadamard row Gram and reconstruction on mean-zero basis.
    H=[[1]]
    for j in range(1,6):
        H=[row+row for row in H]+[row+[-t for t in row] for row in H]
        n=len(H); rows=H[1:]
        for k in (2,3,5):
            a=F(k-1,k+1)
            A=[[F(1,n)+a*F(t,n) for t in h] for h in rows]
            for p,h in zip(A,rows):
                ck(sum(p)==1)
                ck(max(p)/min(p)==k)
            for i,h in enumerate(rows):
                for j,g in enumerate(rows):
                    ck(sum(x*y for x,y in zip(h,g))==n*(i==j))
            for j in range(n-1):
                v=[int(t==j)-int(t==n-1) for t in range(n)]
                y=[sum(p*t for p,t in zip(row,v)) for row in A]
                xhat=[sum(a*F(h[t],n)*z for h,z in zip(rows,y))*n/(a*a) for t in range(n)]
                ck(xhat==v)
    # Exact discrete row maximum and all-subsets centered Gram.
    for n in range(2,10):
        for kappa in range(2,9):
            def B(j):
                return F(j*(n-j)*(kappa-1)**2,n*(n+j*(kappa-1))**2)
            lo=n//(kappa+1)
            hi=(n+kappa)//(kappa+1)
            b=max(B(lo),B(hi))
            ck(b==max(B(j) for j in range(n+1)))
            k=next(j for j in range(1,n) if B(j)==b)
            subsets=list(combinations(range(n),k))
            rows=[]
            for I in subsets:
                p=[F(kappa if j in I else 1,n+k*(kappa-1)) for j in range(n)]
                h=[x-F(1,n) for x in p]
                ck(sum(h)==0 and sum(x*x for x in h)==b)
                rows.append(h)
            E=F(len(rows),n-1)*b
            for i in range(n):
                for j in range(n):
                    ck(sum(row[i]*row[j] for row in rows)==E*(int(i==j)-F(1,n)))
    return count
if __name__=='__main__':
    print(run(),'exact supporting checks')
