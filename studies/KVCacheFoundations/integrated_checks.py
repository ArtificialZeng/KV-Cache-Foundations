from fractions import Fraction as Q
from itertools import product
def run():
    count=0
    def ck(v):
        nonlocal count
        assert v
        count+=1
    for b in range(2,40):
        p=[Q(b),Q(1,b),Q(1)];q=[Q(b),Q(b),Q(1,b*b)]
        p=[t/sum(p) for t in p];q=[t/sum(q) for t in q]
        ck(sum(p)==sum(q)==1)
        ck(p[0]/p[2]==b and p[1]/p[2]==Q(1,b))
        ck(q[0]/q[2]==b**3 and q[1]/q[2]==b**3)
        a=[1,-1,0];z=[1,1,-2]
        ck(sum(a)==sum(z)==0 and sum(x*y for x,y in zip(a,z))==0)
        ck(sum(x*x for x in a)==2 and sum(x*x for x in z)==6)
    def mat(A,B):return [[sum(A[i][k]*B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    def transpose(A):return list(map(list,zip(*A)))
    def R(t):
        c=(1-t*t)/(1+t*t);s=2*t/(1+t*t)
        return [[c,-s],[s,c]]
    Z=[[1,0],[0,-1]]
    for x,y in product([Q(i,j) for i in range(-2,3) for j in (1,2,3)],repeat=2):
        rp,rs=R(x),R(y)
        l=mat(transpose(rp),mat([[3,0],[0,1]],rs))
        v=mat(transpose(rp),rs);w=mat(Z,mat(rp,rs))
        ck(l==[[2*v[i][j]+w[i][j] for j in range(2)] for i in range(2)])
    for C in range(2,128):
        i,t=C-1,2*C; j,s=0,C+1
        ck(t-i==s-j==C+1)
        ck(t//C-i//C==2 and s//C-j//C==1)
    for fs in product(list(product(range(2),repeat=2)),repeat=4):
        x=0
        for f in fs:x=f[x]
        a=fs[0][0];b=fs[1][a];c=fs[2][b];d=fs[3][c]
        ck(x==d)
    return count
