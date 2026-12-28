from fractions import Fraction as Q
from math import ceil, log2
def run():
 count=0
 def ck(t):
  nonlocal count
  assert t;count+=1
 for n in range(2,65):
  for kap in range(2,7):
   eta=Q(kap-1,4*(n+(n-1)*(kap-1)))
   max_depth=0
   for t in range(1,n+1):
    lo=1;hi=n;depth=0
    while lo<hi:
     k=(lo+hi)//2;den=n+k*(kap-1)
     a=Q(kap,den)-Q(1,n);b=Q(1,den)-Q(1,n)
     ck(a-b>2*eta)
     y=a if t<=k else b
     # both extreme noise signs stay on correct side
     ck((y-eta>(a+b)/2)==(t<=k))
     ck((y+eta>(a+b)/2)==(t<=k))
     if y>(a+b)/2:hi=k
     else:lo=k+1
     depth+=1
    ck(lo==t);max_depth=max(max_depth,depth)
   ck(max_depth==(n-1).bit_length())
   # Nonadaptive all threshold patterns separate; removing threshold k merges labels k,k+1.
   for k in range(1,n):
    ck(all((k<=j)==(k+1<=j) for j in range(1,n) if j!=k))
 return count
if __name__=='__main__':print(run())
