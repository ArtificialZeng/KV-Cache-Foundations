from fractions import Fraction as F
from itertools import product

def run():
    c=0
    for ap,aq,ep,eq in product(range(1,10), repeat=4):
        A=F(ap,aq); eta=F(ep,eq)
        r=A/eta
        K=-(-r.numerator//r.denominator)
        assert (K-1)*eta<A<=K*eta; c+=1
        edges=[-A+2*A*j/K for j in range(K+1)]
        mids=[(a+b)/2 for a,b in zip(edges,edges[1:])]
        assert len(mids)==K and all((b-a)/2<=eta for a,b in zip(edges,edges[1:])); c+=1
        for x in [-A,A,F(0)]+mids:
            assert any(abs(x-y)<=eta for y in mids); c+=1
        if K>1:
            code=[-A+2*A*j/(K-1) for j in range(K)]
            assert all(b-a>2*eta for a,b in zip(code,code[1:])); c+=1
        for M in range(1,7):
            # Integer ceiling with sqrt avoided: minimal integer j with j^2 eta^2 >= M A^2
            upper=K
            while upper**2*eta**2<M*A**2:
                upper+=1
            assert upper>=K and upper**2*eta**2>=M*A**2 and (upper-1)**2*eta**2<M*A**2;c+=1
            if eta**2>=A**2*M:
                assert upper==K==1;c+=1
            for s in range(8):
                target=min(2**s,K**M)
                assert target<=2**s and target<=K**M;c+=1
    for k in range(1,5):
        for m in range(1,6):
            words=set(product(range(k),repeat=m))
            assert len(words)==k**m;c+=1
    return c
if __name__=='__main__':
    print(run())
