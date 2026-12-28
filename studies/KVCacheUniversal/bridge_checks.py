from fractions import Fraction as Q
from itertools import product
def run():
 c=0
 def ck(t):
  nonlocal c
  assert t;c+=1
 L=256;T=L+1;A=512;N=1024;M=22;p=24;d=5128
 ck(A>L+1);ck(T==257)
 ck(4*M*1027**2<2**31);ck(Q(1027)*(Q(1,2**M)+Q(1,2**p))<Q(1,2*(A+1)))
 ck((A-1)**2<2**31);ck(d%4==0)
 for a,j in product(range(A),repeat=2):
  la=2*a*j-a*a;correct=j*j
  ck(correct-la==(j-a)**2)
 for n in range(2,70):
  for L in range(1,7):
   for a,b in product((1,2,3),repeat=2):
    raw=n*L*(a+b)
    passive=L*((n-1)*a+n*b)
    ck(raw-passive==L*a)
 return c
if __name__=='__main__':print(run())
