from fractions import Fraction as F
from itertools import product,permutations,combinations
from math import comb,gcd

def run():
 count=0
 def ck(v):
  nonlocal count
  assert v;count+=1
 for n in range(1,10):
  for signs in product((-1,1),repeat=n+1):
   roots=[F(2*j+1,2)for j in range(n)if signs[j]!=signs[j+1]]
   def p(w):
    y=signs[0]*(-1)**len(roots)
    for z in roots:y*=w-z
    return y
   for w in range(n+1):ck(signs[w]*p(w)>0)
 for n in range(1,41):
  for k in range(1,n+1):
   r0=F(2*k-1,2);best=F(1,2)/max(r0,n-r0)
   for j in range(1,20):
    r=F(k-1)+F(j,20)
    ck(min(r-k+1,k-r)/max(r,n-r)<=best)
   ck(min(r0-k+1,k-r0)/max(r0,n-r0)==best)
 for n in range(2,6):
  U=n;C=comb(n,2);maxmargin=F(1,2*C-1)
  for x in product(range(U),repeat=n):
   c=sum(x[i]==x[j]for i,j in combinations(range(n),2));p=F(2*c-1,2*C-1)
   ck((c>0)==(len(set(x))<n));ck(abs(p)<=1);ck(abs(p)>=maxmargin)
 for n in range(1,7):
  for U in range(2,4):
   hist={tuple(x.count(a)for a in range(U))for x in product(range(U),repeat=n)}
   ck(len(hist)==comb(n+U-1,U-1))
   for c in hist:
    x=tuple(a for a in range(U)for _ in range(c[a]))
    for s in range(1,min(n,3)+1):
     pats={}
     for I in permutations(range(n),s):
      y=tuple(x[i]for i in I);pats[y]=pats.get(y,0)+1
     for y in product(range(U),repeat=s):
      z=1
      for a in range(U):
       for j in range(y.count(a)):z*=c[a]-j
      ck(pats.get(y,0)==z)
 for n in range(1,9):
  for U in (2,3):
   orbits={min(x[j:]+x[:j]for j in range(n))for x in product(range(U),repeat=n)}
   ck(len(orbits)*n==sum(U**gcd(n,j)for j in range(n)))
 A={0,1,4,6};B={0,1,3,7};n=12
 for d in range(n):
  ck(sum((x+d)%n in A for x in A)==sum((x+d)%n in B for x in B))
  ck({(x+d)%n for x in A}!=B);ck({(-x+d)%n for x in A}!=B)
 for n in range(1,8):
  for p in permutations(range(n)):ck(0<=p[0]<n)
  counts=[sum(p[0]==i for p in permutations(range(n)))for i in range(n)]
  ck(all(x==counts[0]for x in counts));ck(F(counts[0],sum(counts))==F(1,n))
 for c,z in product((-1,1),repeat=2):ck((-c)*(-z)==c*z);ck((-c)*z!=c*z)
 def dist(N,edges,s,t):
  adj=[[]for _ in range(N)]
  for a,b in edges:adj[a].append(b);adj[b].append(a)
  D={s:0};Q=[s]
  for a in Q:
   for b in adj[a]:
    if b not in D:D[b]=D[a]+1;Q.append(b)
  return D.get(t,N+1)
 def switches(bits,cycle=False):
  k=len(bits);N=2*(k if cycle else k+1);E=[]
  for i,b in enumerate(bits):
   j=(i+1)%k if cycle else i+1
   for h in (0,1):E.append((2*i+h,2*j+(h^b)))
  return N,E
 for k in range(1,11):
  for bits in product((0,1),repeat=k):
   N,E=switches(bits);ck((dist(N,E,0,2*k)<=k)==(sum(bits)%2==0))
   if k>=3:
    N,E=switches(bits,True);ck(all(dist(N,E,0,t)<N for t in range(N))==(sum(bits)%2==1))
 def parts(n):
  if n==0:return [()]
  out=[]
  for p in parts(n-1):
   for c in range(max(p,default=-1)+2):out.append(p+(c,))
  return out
 def forest(p):
  return [(p.index(c),i)for i,c in enumerate(p)if p.index(c)!=i]
 for n in range(2,7):
  ps=parts(n)
  for P,Q in combinations(ps,2):
   w=next(((i,j)for i,j in combinations(range(n),2)if P[i]==P[j]and Q[i]!=Q[j]),None)
   if w is None:P,Q=Q,P;w=next((i,j)for i,j in combinations(range(n),2)if P[i]==P[j]and Q[i]!=Q[j])
   i,j=w;S={v for v in range(n)if Q[v]==Q[i]};ck(i in S and j not in S)
   T=set(range(n))-S
   E=[(min(S),v)for v in S if v!=min(S)]+[(min(T),v)for v in T if v!=min(T)]
   ck(all(dist(n,forest(P)+E,0,v)<n for v in range(n)))
   ck(dist(n,forest(Q)+E,i,j)>n)
 for n in range(1,51):
  for k in range(1,n+1):
   W=min(k,n-k+1)+1
   widths=[]
   for t in range(n+1):widths.append(len({min(n-t+1,max(0,k-a))for a in range(t+1)}))
   ck(max(widths)==W);ck(widths[k]==W)
   a0=max(0,k-(n-k)-1)
   for b in range(a0+1,a0+W):ck(0<=k-b<=n-k)
 for U in range(2,8):
  for n in range(2,U+1):
   for t in range(1,n):
    for S,T in combinations(list(combinations(range(U),t)),2):
     a=next(iter(set(S)-set(T)));fill=[x for x in range(U)if x not in T and x!=a][:n-t-1]
     suffix=(a,*fill);ck(len(suffix)==n-t);ck(len(set(S+suffix))<n);ck(len(set(T+suffix))==n)
 for k in range(3,8):
  for p,q in [(1,3),(2,2),(2,3),(3,3)]:
   N=p+q+k-1;s=p+q;t=s+1;inner=list(range(t+1,N));assert len(inner)==k-3
   for bits in product((0,1),repeat=p*q):
    E=[(i,p+j)for i in range(p)for j in range(q)if bits[i*q+j]]
    for i in range(p):
     for j in range(q):
      path=[s,*inner,i];suffix=list(zip(path,path[1:]))+[(p+j,t)]
      ck((dist(N,E+suffix,s,t)<=k)==bool(bits[i*q+j]))
 for k in range(1,6):
  p=q=3;N=k*p+q;tails=[];T=[]
  for i in range(p):
   path=[i]+list(range(p+q+i*(k-1),p+q+(i+1)*(k-1)));tails.append(path[-1]);T+=list(zip(path,path[1:]))
  for bits in product((0,1),repeat=p*q):
   E=[(i,p+j)for i in range(p)for j in range(q)if bits[i*q+j]]
   for i in range(p):
    for j in range(q):ck((dist(N,E+T,tails[i],p+j)<=k)==bool(bits[i*q+j]))
 return count
if __name__=='__main__': print(run())
