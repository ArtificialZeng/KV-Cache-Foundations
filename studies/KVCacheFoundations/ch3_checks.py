from itertools import product
from fractions import Fraction
from collections import defaultdict
def run():
    checks=0
    def check(x):
        nonlocal checks
        assert x
        checks += 1
    for m in range(1,5):
        minerr=Fraction(1)
        opts=[]
        for enc in product(range(m), repeat=4):
            cells=defaultdict(list)
            for k,(x,b) in enumerate(product(range(2),repeat=2)):
                cells[enc[k]].append((x,b))
            err=sum(Fraction(sum(x for x,b in vals)*sum(1-x for x,b in vals),len(vals)*4) for vals in cells.values())
            archive=sum(max(sum(b==v for x,b in vals) for v in range(2)) for vals in cells.values())
            check(2<=archive<=4)
            if err<minerr: minerr=err; opts=[archive]
            elif err==minerr: opts.append(archive)
        if m==1: check(minerr==Fraction(1,4) and set(opts)=={2})
        elif m==2: check(minerr==0 and set(opts)=={2})
        elif m==3: check(minerr==0 and set(opts)=={2,3})
        else: check(minerr==0 and set(opts)=={2,3,4})
    for a,b,s in product(range(1,7),range(1,7),range(1,14)):
        if s<a: continue
        r=min(b,s-a); states=2**(a+r)
        check(states<=2**s)
        check(b-r==max(0,b-s+a))
        check(Fraction(2**r,2**b)==Fraction(1,2**(b-r)))
    for p,b,k,s in product(range(1,9),range(0,9),range(0,9),range(0,9)):
        if s>b or (2*s)%p: continue
        r=p*k+s
        baseline=Fraction(p,2**(2*k + 2*s//p))
        archive=Fraction(p,2**(2*k))
        check(archive/baseline==2**(2*s//p))
        check(r-s==p*k)
    for vals in product((1,2,4,8,16),repeat=4):
        for theta in (1,2,4,8,16):
            ds=tuple(min(x,theta) for x in vals)
            rate=sum(Fraction((v//d).bit_length()-1,2) for v,d in zip(vals,ds))
            check(all(d<=v for d,v in zip(ds,vals)))
            check(all(d==theta or d==v for d,v in zip(ds,vals)))
            check(Fraction(sum(ds))<=sum(vals) and rate>=0)
            for i in range(4):
                for j in range(4):
                    if i==j or ds[i]<2 or ds[j]==vals[j]: continue
                    if ds[i]%2 or 2*ds[j]>vals[j]: continue
                    for t in range(1,min(ds[i],vals[j]-ds[j]+1)):
                        check((ds[i]-t)*(ds[j]+t)<=ds[i]*ds[j])
    for a,b in product(range(1,21),repeat=2):
        c=Fraction(a*a-b*b,a*a+b*b); s=Fraction(2*a*b,a*a+b*b)
        P=((c*c,c*s),(c*s,s*s))
        DU=1-P[0][0]; DV=1-P[1][1]
        check(DU+DV==1 and 0<=DU<=1 and 0<=DV<=1)
        for i,j in product(range(2),repeat=2):
            check(sum(P[i][k]*P[k][j] for k in range(2))==P[i][j])
    return checks
if __name__=='__main__': print(run())
