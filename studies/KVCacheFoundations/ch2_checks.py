from fractions import Fraction as F
from itertools import product, combinations
from math import comb

def run():
 nchecks=0
 def ck(b):
  nonlocal nchecks
  assert b;nchecks+=1
 def ham(x,y):return sum(a!=b for a,b in zip(x,y))
 def volume(q,n,a):return sum(comb(n,j)*(q-1)**j for j in range(a+1))
 for q,n in [(2,i) for i in range(1,8)]+[(3,i) for i in range(1,5)]+[(4,i) for i in range(1,4)]:
  X=list(product(range(q),repeat=n));origin=(0,)*n
  for a in range(n+1):ck(sum(ham(x,origin)<=a for x in X)==volume(q,n,a))
 for q,n,maxm in [(2,2,4),(2,3,4),(3,2,3),(2,4,3)]:
  X=list(product(range(q),repeat=n));H=len(X)
  for M in range(1,maxm+1):
   for C in combinations(X,M):
    ds=[min(ham(x,y) for y in C) for x in X]
    ck(sum(d==0 for d in ds)==M)
    for a in range(n):ck(sum(d<=a for d in ds)<=min(H,M*volume(q,n,a)))
    lower=sum(max(0,1-F(M*volume(q,n,a),H))for a in range(n))/n
    ck(F(sum(ds),H*n)>=lower)
   if H<=9 and M<=3:
    tail=[0]*n
    for C in product(X,repeat=M):
     d=min(ham(X[0],y) for y in C)
     for a in range(n):tail[a]+=d>a
    for a in range(n):ck(F(tail[a],H**M)==(1-F(volume(q,n,a),H))**M)
 def det(a):
  a=[list(map(F,row))for row in a];d=F(1)
  for j in range(len(a)):
   k=next((i for i in range(j,len(a))if a[i][j]),None)
   if k is None:return F(0)
   if k!=j:a[k],a[j]=a[j],a[k];d=-d
   v=a[j][j];d*=v
   a[j]=[x/v for x in a[j]]
   for i in range(j+1,len(a)):
    v=a[i][j];a[i]=[x-v*y for x,y in zip(a[i],a[j])]
  return d
 for m in range(1,11):
  z=[2**t for t in range(1,m+1)];V=[[u**j for u in z]for j in range(m)];W=[[F(x,sum(row))for x in row]for row in V]
  rhs=F(1)
  for i,j in combinations(range(m),2):rhs*=z[j]-z[i]
  ck(det(V)==rhs)
  for row in V:rhs/=sum(row)
  ck(det(W)==rhs);ck(rhs!=0)
  R=4*m+1
  for j in range(m):
   weights=[F(1,R**((t-j)**2))for t in range(m)];weights=[w/sum(weights)for w in weights]
   ck(1-weights[j]<=F(m-1,R));ck(1-weights[j]<F(1,4))
   for x in product((0,1),repeat=m):
    y=sum(w*b for w,b in zip(weights,x))
    ck(abs(y-x[j])<=1-weights[j]);ck((y>=F(1,2))==bool(x[j]))
 for D,k in [(1,7),(2,5),(3,4),(4,3)]:
  values=set()
  for seq in product((0,1),repeat=D*k):
   y=sum(F(2*b,3**(i+1))for i,b in enumerate(seq));ck(y not in values);values.add(y)
  ck(len(values)==2**(D*k))
 for L in range(1,8):
  for ys in product(range(-1,2),repeat=L):
   mean=F(sum(ys),L)
   for y in [F(-3,2),F(0),F(5,3),mean]:
    ck(sum((y-u)**2 for u in ys)==sum((mean-u)**2 for u in ys)+L*(y-mean)**2)
 for D in range(1,12):
  ss=list(range(D,0,-1))
  for r in range(D+1):
   errs=[0 if j<r else ss[j] for j in range(D)]
   ck(max(errs)==(ss[r]if r<D else 0))
 for L,T,C,d in product(range(1,9),range(1,17),range(1,17),range(1,5)):
  if C>T:continue
  ck(F((T-C)*d+L*C*d,L*T*d)==F(1,L)+(1-F(1,L))*F(C,T))
 for n in range(1,101):
  vals=[]
  for d in range(n+1):
   e=sum(F(comb(d,j),2**d)*abs(F(j)-F(d,2)) for j in range(d+1));vals.append(e)
   if d:ck(e>=vals[d-1])
  e=F(n,2)*F(comb(n-1,(n-1)//2),2**(n-1));ck(vals[-1]==e)
  ck(F(1,2)-e/n==F(1,2)-F(comb(n-1,(n-1)//2),2**n))
 return nchecks
if __name__=='__main__':print(run())
