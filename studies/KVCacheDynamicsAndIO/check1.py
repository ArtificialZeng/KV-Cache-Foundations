# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
from fractions import Fraction as F
from itertools import product
import math

def run():
    nchecks=0
    def ck(condition):
        nonlocal nchecks
        assert condition
        nchecks += 1
    # Exact scalar equality: arbitrary time-varying constants, horizon 4.
    for aa,bb,ll,ee,xx in product(range(3), repeat=5):
        As=[F((aa+i)%3,2) for i in range(4)]
        Bs=[F((bb+i)%3,2) for i in range(4)]
        Ls=[F((ll+i)%3,2) for i in range(4)]
        eps=[F((ee+i)%3,10) for i in range(4)]
        xis=[F((xx+i)%3,10) for i in range(4)]
        G=[a+b*l for a,b,l in zip(As,Bs,Ls)]
        b=[a*x+y for a,x,y in zip(Bs,eps,xis)]
        e0=F(1,7); e=e0
        p=e0
        for t in range(4):
            e=As[t]*e+Bs[t]*(Ls[t]*e+eps[t])+xis[t]
            formula=e0*math.prod(G[:t+1])+sum(b[j]*math.prod(G[j+1:t+1]) for j in range(t+1))
            ck(e==formula)
        # frozen plan with actual initial state and per-position action
        start=F(2,7); e=start
        for t in range(4):
            e=As[t]*e+Bs[t]*(Ls[t]*start+eps[t])+xis[t]
        rhs=start*math.prod(As)+sum(math.prod(As[j+1:])*(Bs[j]*(Ls[j]*start+eps[j])+xis[j]) for j in range(4))
        ck(e==rhs)
        for J,z in product((F(0),F(1,2),F(2)), (F(0),F(1,5))):
            ck(J*e+z==J*rhs+z)
    # All binary conditional kernels with denominator 2, horizon 3.
    def law(k):
        def visit(h, mass):
            if len(h)==3:
                return {h:mass}
            i=2**len(h)-1+int(h or '0',2)
            p=F(k[i],2)
            return visit(h+'0',mass*(1-p)) | visit(h+'1',mass*p)
        return visit('', F(1))
    ks=list(product(range(3),repeat=7))
    # deterministic sample of all transition combinations against 4 reference trees
    for a in ([0]*7,[1]*7,[2]*7,[0,1,2,0,1,2,1]):
        P=law(a)
        for k in ks:
            Q=law(k)
            tv=sum(abs(P[h]-Q[h]) for h in P)/2
            ds=[]; expected=F(0)
            for t in range(3):
                vals=[]
                for i in range(2**t):
                    prefix=format(i,f'0{t}b') if t else ''
                    mass=sum(p for h,p in P.items() if h.startswith(prefix))
                    d=F(abs(a[2**t-1+i]-k[2**t-1+i]),2)
                    if mass:
                        vals.append(d)
                    expected+=mass*d
                ds.append(max(vals))
            ck(tv<=1-math.prod(1-d for d in ds))
            ck(tv<=expected)
    # Sharp likelihood ratio with c=(n/m)^2 gives rational exact optimum.
    for n in range(2,31):
        for m in range(1,n):
            p=F(m,m+n); q=F(n,m+n); c=F(n*n,m*m)
            R0=q/p; R1=(1-q)/(1-p)
            ck(R0/R1==c)
            ck(q-p==F(n-m,n+m))
            a,b=R1,R0
            ck(q-p==(1-a)*(b-1)/(b-a))
    # Sharp reset recurrence and repeated-copy mismatch.
    for r,g,b in product((F(0),F(1,2),F(1)), (F(0),F(1),F(2),F(3)), (F(0),F(1,3))):
        e=F(0)
        for t in range(1,9):
            e=r*(g*e+b)
            ck(e==r*b*sum((r*g)**j for j in range(t)))
    for T in range(1,65):
        ck(sum(a!=b for a,b in zip('0'*T,'1'*T))==T)
    return nchecks

if __name__=="__main__": print(run())
