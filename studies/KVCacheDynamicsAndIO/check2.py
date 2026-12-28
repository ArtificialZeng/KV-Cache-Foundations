# Author: Zijian Zeng
# Affiliation: PhD in Computer Science, Institute of Computer Science and Digital Innovation, UCSI University, Kuala Lumpur, 56000, MALAYSIA
# ORCID: 0000-0002-6038-5155
# Email: ShawnZengAI@outlook.com
"""Exact finite supporting checks for the two-layer composition schedule."""
from itertools import product
from math import isqrt
from fractions import Fraction as F

def depth(J,L,e):
    D=[[0]*(L+1) for _ in range(J)]
    for j in range(J):
        for l in range(1,L+1):
            hist=max((D[i][e[l-1]] for i in range(j)),default=0)
            D[j][l]=1+max(D[j][l-1],hist)
    return max(max(row) for row in D)

def check():
    ncheck=0
    for L in range(1,6):
        for e in product(range(L+1),repeat=L):
            g=max(0,max(e[l-1]-l+1 for l in range(1,L+1)))
            for J in range(1,5):
                assert depth(J,L,e)==L+(J-1)*g
                ncheck+=1

    # Exact two-map truth tables on two symbols with a two-symbol late query.
    # Test midpoint blend in the actual PRE snapshot vs POST schedule.
    for z1 in product(range(2),repeat=2):
        for z2 in product(range(4),repeat=4):
            for i0,w in product(range(2),repeat=2):
                want=z2[2*w+z1[i0]]
                # PRE: seed's first block performs first lookup before query.
                seed_local=0
                seed_deep=2*z1[i0]
                query_first=F(seed_local+seed_deep,2)
                assert query_first.denominator==1
                assert z2[2*w+int(query_first)]==want
                ncheck+=2
                # PRE with two fixed suffix steps: commit doubled package.
                package=(2*int(query_first),2*w)
                step1=tuple(F(v,2) for v in package)
                step1_deep=tuple(2*v for v in step1)
                step2=tuple(F(v,2) for v in step1_deep)
                assert z2[2*int(step2[1])+int(step2[0])]==want
                ncheck+=1
                # POST alternative: query first reads seed i0, then z1.
                query_second=z1[int(F(2*i0,2))]
                post_package=(2*query_second,2*w)
                final=tuple(F(v,2) for v in post_package)
                assert z2[2*int(final[1])+int(final[0])]==want
                ncheck+=1

    for a in range(1,7):
        A=list(product((-1,1),repeat=a))
        for u in A:
            for v in A:
                mismatch=sum(x!=y for x,y in zip(u,v))
                M=11
                score=M*(sum(x*y for x,y in zip(u,v))-a)
                assert score==-2*M*mismatch
                assert (score==0)==(u==v)
                ncheck+=2

    B=2**48
    K=(2*B)**8*8**8
    n=K**10+K**14+4
    q0=(n+1).bit_length()
    h=(isqrt(16*q0-1)+1)**2
    b=16*q0+16
    P=2*b+q0+8
    g=P+b+q0+3
    assert (q0,b,h,P,g)==(5825,93216,93636,192265,291309)
    assert 6*64*(h+1)*g==10474483519872<B
    assert P*isqrt(h)*(3*q0+4) < 2**(b-1)
    assert 2*(K**14)**2 < 2**(b-1)
    ncheck+=4

    # Key/Value threshold with a finite clipped kernel; use integer score
    # classes instead of approximating exponentials.
    for a in range(1,5):
        codes=list(product((-1,1),repeat=a))
        for q in codes:
            for k in codes:
                for u in (0,1,17,65534,65535):
                    for tau in (1,17,65535):
                        score=-2*P*(2**16)*sum(x!=y for x,y in zip(q,k))+P*(u-tau)
                        assert score>=0 if q==k and u>=tau else score<=-P
                        weight=int(score>=0)
                        marker=F(weight-1,weight+1)
                        assert (2*marker+1>0)==(q==k and u>=tau)
                        ncheck+=2
    a=3*q0+4
    N=10**6
    m_in=N*(2*(h-1)*(b-3)+32*(h-a-2))
    S=b*h*(2*N+70)+64
    assert m_in-S==N*(26*h-32*a-2*b-58)-70*b*h-64>0
    assert P*2**16*isqrt(h)*(a+1)<2**(b-1)
    ncheck+=2

    return ncheck

if __name__=='__main__':
    print('Pillar II exact checks:',check())


run = check
