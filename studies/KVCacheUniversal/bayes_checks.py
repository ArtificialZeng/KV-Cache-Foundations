"""Rational posterior precision and full simplex row tight-frame checks."""
from fractions import Fraction as F
from itertools import combinations, product
def transpose(A):return [list(x) for x in zip(*A)]
def mul(A,B):return [[sum(a*b for a,b in zip(row,col)) for col in transpose(B)] for row in A]
def outer(v):return [[a*b for b in v] for a in v]
def identity(n):return [[F(int(i==j)) for j in range(n)] for i in range(n)]
def inv(A):
    n=len(A);M=[list(map(F,r))+identity(n)[j] for j,r in enumerate(A)]
    for i in range(n):
        j=next(j for j in range(i,n) if M[j][i])
        M[i],M[j]=M[j],M[i];q=M[i][i];M[i]=[a/q for a in M[i]]
        for j in range(n):
            if j!=i:
                q=M[j][i];M[j]=[a-q*b for a,b in zip(M[j],M[i])]
    return [r[n:] for r in M]
def run():
    count=0
    def ck(t):
        nonlocal count
        assert t;count+=1
    # posterior precision additive even if path-selected rows depend on previous data
    for n in range(2,9):
        for kappa in range(2,7):
            def b(k):return F(k*(n-k)*(kappa-1)**2,n*(n+k*(kappa-1))**2)
            k=max(range(n+1),key=b);B=b(k)
            rows=[]
            for S in combinations(range(n),k):
                row=[F(kappa if i in S else 1,n+k*(kappa-1))-F(1,n) for i in range(n)]
                ck(sum(row)==0);ck(sum(t*t for t in row)==B)
                rows.append(row)
            M=len(rows);d=n-1
            G=mul(transpose(rows),rows)
            for i,j in product(range(n),repeat=2):
                ck(G[i][j]==F(M,d)*B*(int(i==j)-F(1,n)))
            # Embed V with independent complement; full posterior has one unused constant direction
            for s2,sig2 in product((F(1,2),F(1),F(3)),repeat=2):
                precision=[[F(int(i==j),s2)+G[i][j]/sig2 for j in range(n)] for i in range(n)]
                C=inv(precision)
                ck(sum(C[i][i] for i in range(n))-s2==F(d)*s2/(1+s2*M*B/(d*sig2)))
                ck(all(sum(C[i])==s2 for i in range(n)))
    # Scalar eigenvalue trace / determinant inequalities, exact rational
    for d in range(1,6):
        for lam in product(range(4),repeat=d):
            S=sum(lam)
            for s2,sig2 in ((F(1),F(1)),(F(2),F(3)),(F(1,2),F(4))):
                factors=[1+s2*F(l)/sig2 for l in lam]
                ck(sum(s2/f for f in factors)>=d*s2/(1+s2*F(S,d)/sig2))
                det=F(1)
                for f in factors:det*=f
                ck(det<=(1+s2*F(S,d)/sig2)**d)
    return count
if __name__=='__main__': print(run())
