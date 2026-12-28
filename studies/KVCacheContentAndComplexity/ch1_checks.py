from fractions import Fraction as F
from itertools import product

def run():
    count=0
    for n in range(2,9):
        m=n//2
        xs=[x for x in product((-1,0,1),repeat=n) if sum(x)==0]
        for kap in (F(1),F(3,2),F(2),F(5)):
            A=(kap-1)*m/(n+(kap-1)*m)
            best=F(0)
            for k in range(n+1):
                for x in xs:
                    a=(kap-1)*sum(sorted(x,reverse=True)[:k])/(n+(kap-1)*k)
                    assert a<=A
                    best=max(best,a)
                    count+=1
            assert best==A
            count+=1
            if kap>1:
                for t in (F(1,2),F(2,3),F(9,10)):
                    for j in range(-10,11):
                        u=t*A*j/10
                        s=1+n*abs(u)/(m*(t-abs(u)))
                        assert 1<=s<=kap
                        out=t*m*(s-1)/(n+m*(s-1))
                        assert out==abs(u)
                        count+=2
    for n in range(2,7):
        for h in range(-2*n,2*n+1):
            mu=F(h,2*n)
            xs=[]
            for tail in product((-1,1), repeat=n-1):
                x=n*mu-sum(tail)
                if -1<=x<=1:
                    xs.append((*tail,x))
            for kap in (F(2),F(7,2)):
                for k in range(n+1):
                    M=min(k*(1-mu),(n-k)*(1+mu))
                    best=max(sum(sorted(x,reverse=True)[:k])-k*mu for x in xs)
                    assert best==M
                    count+=1
    for n in (2,4,6,8):
        signs=[x for x in product((-1,1),repeat=n) if sum(x)==0]
        for j in range(1,n):
            assert F(sum(x[0]*x[j] for x in signs),len(signs)) == -F(1,n-1)
            count+=1
        for kap in (F(2),F(5)):
            alpha=(kap-1)/(kap+1)
            for x in signs:
                weights=[kap if v>0 else 1 for v in x]
                assert sum(a*b for a,b in zip(weights,x))/sum(weights)==alpha
                for j in range(n):
                    weights=[kap if i==j else 1 for i in range(n)]
                    assert sum(a*b for a,b in zip(weights,x))/sum(weights)==(kap-1)*x[j]/(n+kap-1)
                    count+=1
                count+=1
    for r in range(2,20):
        p=(F(r,r+1),F(1,r+1))
        q=p[::-1]
        TV=sum(abs(a-b) for a,b in zip(p,q))/2
        assert TV==F(r-1,r+1)
        count+=1
    return count

if __name__=='__main__':
    print('Pillar I exact checks:',run())

