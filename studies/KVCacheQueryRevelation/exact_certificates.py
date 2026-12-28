# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
"""Integer/rational checks for the stated finite interfaces; not a formal proof."""
from fractions import Fraction as F
from math import comb, factorial
from itertools import product, permutations
from functools import lru_cache

class Checks:
    def __init__(self): self.n = 0
    def check(self, predicate):
        if not predicate:
            raise AssertionError(f"failed assertion {self.n+1}")
        self.n += 1

def bits(x): return x.bit_count()
def char(u,x): return 1-2*(bits(u & x)%2)
def out(n,x,u): return F(3*bits(x & u),4*n+bits(u))
def rank2(vec):
    piv={}
    for v in vec:
        while v:
            h=v.bit_length()-1
            if h in piv: v ^= piv[h]
            else: piv[h]=v; break
    return len(piv)

def dimension(r,s,b,t):
    return (1<<r)*sum(comb(s,j)*((1<<b)-1)**j for j in range(min(s,t)+1))

def check_carrier(c):
    for n in range(1,8):
        for x in range(1<<n):
            for u in range(1<<n):
                w=[(F(2),F(1,2)) if (u>>i)&1 else (F(1),F(1)) for i in range(n)]
                num=sum((a-b)*((x>>i)&1) for i,(a,b) in enumerate(w))
                den=sum(a+b for a,b in w)
                y=num/den
                c.check(y==out(n,x,u))
                c.check(F(3,5*n)<=F(3,4*n+bits(u)))
                for sign in (-1,1):
                    approx=y+sign*F(29,100*n)
                    c.check(round(approx*(4*n+bits(u))/3)==bits(x&u))
    # endpoint: adjacent exact outputs at full mask are indistinguishable at half gap
    for n in range(1,101):
        c.check(out(n,0,(1<<n)-1)+F(3,10*n)==out(n,1,(1<<n)-1)-F(3,10*n))

def check_fusion(c):
    # Every nonlinear bijection of a 3-bit archive. Each one-cell alternative
    # must stay a valid archive, and annihilator count is exact.
    for enc in permutations(range(8)):
        for z in range(8):
            x=enc[z]
            for j in range(3):
                y=enc[z^(1<<j)]
                diff=x^y
                a=bits(y&~x); h=bits(diff)
                ok=sum(bits(x&u)==bits(y&u) for u in range(8))
                c.check(sum(char(u,x)==char(u,y) for u in range(8))==4)
                c.check(ok*2**h==8*comb(h,a))
                c.check((ok==4)==(h==1 or (h==2 and a==1)))
    # Exact multi-bit fiber on arbitrary fixed transforms of the cube.
    for n in range(2,7):
        N=1<<n
        for b in range(1,n+1):
            for mult in (1,3,5,7):
                for offset in range(0,N,max(1,N//8)):
                    enc=tuple((mult*z+offset)%N for z in range(N))
                    for z in range(N):
                        fiber=[enc[(z>>b<<b)|a]^enc[z] for a in range(1<<b)]
                        r=rank2(fiber)
                        c.check(r>=b)
                        c.check(sum(all(char(u,d)==1 for d in fiber) for u in range(N))==1<<(n-r))
    # Exhaustive mask packs on small blocks
    for b in (1,2,3):
        for p in (1,2,3):
            counts=sum(any(q) for q in product(range(1<<b),repeat=p))
            c.check(F(counts,1<<(b*p))==1-F(1,1<<(b*p)))
    for b in range(1,9):
        for p in range(1,12):
            a=F(1,1<<b)
            c.check((1-a**p)==(1-a)*sum(a**j for j in range(p)))
            c.check(1 <= p*(1-a)/(1-a**p) <= p)
    # D(z)=(z1,z1 xor z2), z=(0,0): one edge has two positive flips.
    c.check(F(2)-F(1,4)-F(1,2)==F(5,4))

@lru_cache(None)
def subtree_total(outputs, n, mask=0, prefix=0):
    """Minimum total probes over uniform compatible bit strings, one bit/cell."""
    valid=[i for i in range(1<<n) if i&mask==prefix]
    if len({outputs[i] for i in valid})==1: return 0
    return len(valid)+min(subtree_total(outputs,n,mask|(1<<j),prefix)
                          +subtree_total(outputs,n,mask|(1<<j),prefix|(1<<j))
                          for j in range(n) if not (mask>>j)&1)

def check_trees(c):
    # Exact dynamic programming over all possible decision trees, many
    # nonlinear encodings. Also find a real strict gap, not just a failed schedule.
    best=9999
    worst=0
    for i,enc in enumerate(permutations(range(8))):
        if i%17: continue
        v=sum(subtree_total(tuple(bits(x&u) for x in enc),3) for u in range(8))
        c.check(v>=96)  # 8 archives * 8 queries * 1.5 reads
        best=min(best,v); worst=max(worst,v)
    c.check(best==96)
    c.check(worst>96)

def check_dim(c):
    for n in range(1,8):
        N=1<<n
        for u in range(N):
            for v in range(N):
                c.check(sum(char(u,x)*char(v,x) for x in range(N))==N*(u==v))
    for r in range(5):
        for s in range(1,20):
            for b in range(1,9):
                c.check(dimension(r,s,b,s)==1<<(r+b*s))
                c.check(dimension(r,s,b,s-1)==(1<<r)*((1<<(b*s))-((1<<b)-1)**s))
                for t in range(s):
                    c.check(dimension(r,s,b,t)<dimension(r,s,b,t+1))
    # A finite Plancherel audit, including arbitrary encoded coordinate features.
    for permutation in permutations(range(8)):
        if permutation[0]!=0 or permutation[1]!=1: continue
        for t in range(4):
            basis=[v for v in range(8) if bits(v)<=t]
            # characters of bijectively encoded strings are also orthonormal
            p=[]
            for u in range(8):
                mass=sum(sum(char(v,z)*char(u,permutation[z]) for z in range(8))**2 for v in basis)
                p.append(F(mass,64))
                c.check(0<=p[-1]<=1)
            c.check(sum(p)==len(basis))
    # Exact rational generating bound using e<3, log2 e<3/2 is certified by e^2<8.
    # e <= sum_0^7 1/j! + (1/8!)/(1-1/9) < sqrt(8)
    ehi=sum(F(1,factorial(j)) for j in range(8))+F(9,8*factorial(8))
    c.check(ehi**2<8)
    for g in range(6,13):
        for m in range(1,17):
            for b in range((g).bit_length(),g+1):
                s=m*((1<<g)-1)
                t=m//4
                D=dimension(0,s,b,t)
                c.check(D**4<=1<<(3*m*g))
    for g in range(1,8):
        for p in range(1,10):
            # exact occupancy expectation = sum of indicators; compare binomial expansion
            a=F(1,1<<g)
            c.check(1-(1-a)**p==sum((-1)**(j+1)*comb(p,j)*a**j for j in range(1,p+1)))

def check_precision(c):
    for n in range(2,10):
        for w in range(n+1):
            x=(1<<w)-1
            for m in range(n+1):
                vals=[bits(x&u) for u in range(1<<n) if bits(u)==m]
                E=F(sum(vals),len(vals))
                var=sum((z-E)**2 for z in vals)/len(vals)
                c.check(E==F(m*w,n))
                c.check(var==F(m*w*(n-w)*(n-m),n*n*(n-1)))
                c.check(var*F(3,4*n+m)**2<=F(9,256*(n-1)))
    for n in range(1,8):
        for x in range(1<<n):
            for y in range(1<<n):
                h=bits(x^y)
                u=(x&~y) if bits(x&~y)>=bits(y&~x) else (y&~x)
                c.check(abs(out(n,x,u)-out(n,y,u))>=F(3*h,10*n))
    for n in range(1,8):
        for d in range(1,n+1):
            remain=set(range(1<<n)); codes=[]
            while remain:
                x=min(remain); codes.append(x)
                remain={y for y in remain if bits(x^y)>=d}
            c.check(len(codes)*sum(comb(n,j) for j in range(d))>=1<<n)
            c.check(all(bits(x^y)>=d for i,x in enumerate(codes) for y in codes[i+1:]))
    # Moment identities for discrete rational multivariate keys and signed values.
    for d in (1,2,3):
        for p in range(5):
            alphas=[a for a in product(range(p+1),repeat=d) if sum(a)<=p]
            c.check(len(alphas)==comb(d+p,p))
            for q in product((F(-1,2),F(0),F(1,2)),repeat=d):
                for k in product((F(-1,3),F(0),F(2,3)),repeat=d):
                    z=sum(a*b for a,b in zip(q,k))
                    v=sum(z**j/factorial(j) for j in range(p+1))
                    u=F(0)
                    for alpha in alphas:
                        term=F(1)
                        for qi,ki,ai in zip(q,k,alpha):
                            term*= (qi*ki)**ai/factorial(ai)
                        u+=term
                    c.check(u==v)
    # Exact signed integer count & normalization estimates using rational mock
    # numerators/denominators under the analytic remainder hypothesis.
    for B in (F(1,3),F(1),F(7,3)):
        for V in (F(1),F(2)):
            for e in (F(1,100),F(1,10)):
                for C0 in range(-10,11):
                    C=V*B*C0/10
                    for dB in (-e,F(0),e):
                        for dC in (-V*e,F(0),V*e):
                            c.check(abs((C+dC)/(B+dB)-C/B)<=2*V*e/(B-e))
