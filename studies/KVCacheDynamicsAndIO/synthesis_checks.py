# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
"""Finite rational witnesses for the joint resource/fidelity theorem."""
from fractions import Fraction as F
def run():
    c=0
    for n in range(1,31):
      for n2 in range(n,31):
        for K in [F(1),F(2),F(5,2),F(10),F(100)]:
          t=F(n-1,K+n-1); t2=F(n2-1,K+n2-1)
          assert t2>=t and ((t2==t)==(n2==n)); c+=1
          if n>1:
            K2=K*F(n2-1,n-1)
            assert F(n2-1,K2+n2-1)==t; c+=1
    for n in range(1,41):
      for K in [F(1),F(3),F(7),F(17,2)]:
       for rho in [F(0),F(1,2),F(1),F(3,2),F(2)]:
        for H in range(1,11):
         d=2*F(n-1,K+n-1); a=F(1,7); S=sum((rho**i for i in range(H)),F(0))
         e=F(0)
         for _ in range(H): e=rho*e+d+a
         assert e==S*(d+a); c+=1
         for E in [F(0),S*a,S*(a+F(1,5)),S*(a+d),S*(a+2)]:
          D=E/S-a
          if D<0: pred=False
          elif D==0: pred=n==1
          elif D>=2: pred=True
          else: pred=n<=1+K*D/(2-D)
          assert pred==(e<=E); c+=1
    for L in range(1,25):
     for n in range(1,81):
      baseline = sum(n for _ in range(L))
      expanded=n*L
      cold=sum(expanded for _ in range(L))
      assert expanded==baseline and cold==L*baseline; c+=1
      assert F(L*n*(L*n+1),n*(n+1))==F(L*(L*n+1),n+1); c+=1
    return c

def contamination():
    c=0
    for d in [F(1,i) for i in range(2,101)]:
        exact=[d/2]; wrong=[-d/2]
        for j in range(1,101):
            a=1 if sum(exact)>0 else -1
            b=1 if sum(wrong)>0 else -1
            assert a==1 and b==-1; c+=1
            exact.append(a);wrong.append(b);wrong[0]=d/2
            assert sum(wrong)==d/2-j; c+=1
    return c

def shared_amplification():
    c=0
    from itertools import product
    for L in range(1,7):
        for a in [F(0),F(1,2),F(1),F(3,2)]:
          for b in [F(0),F(1,3),F(1)]:
           for old in [F(0),F(1,5),F(1)]:
            x=F(0)
            for j in range(L): x=a*x+b*old+F(1,7)
            S=sum((a**j for j in range(L)),F(0))
            assert x==(b*old+F(1,7))*S; c+=1
            assert F(1,2)*old+2*x+F(1,4)==(F(1,2)+2*b*S)*old+2*S/7+F(1,4); c+=1
    return c
