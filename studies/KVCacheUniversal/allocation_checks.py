from fractions import Fraction as F
from itertools import product, combinations
def rank(A):
    if not A:return 0
    a=[list(map(F,row)) for row in A];h=len(a);w=len(a[0]);r=0
    for j in range(w):
        i=next((i for i in range(r,h) if a[i][j]),None)
        if i is None:continue
        a[r],a[i]=a[i],a[r];v=a[r][j]
        a[r]=[t/v for t in a[r]]
        for i in range(r+1,h):
            v=a[i][j]
            if v:a[i]=[x-v*y for x,y in zip(a[i],a[r])]
        r+=1
        if r==h:break
    return r
def run():
    count=0
    def ck(v):
        nonlocal count
        assert v;count+=1
    for w in product((1,2,3),repeat=4):
        n=2*sum(w);L=[];offset=0
        for a in w:
            rows=[]
            for j in range(offset,offset+a):
                rows.append([int(t==2*j)-int(t==2*j+1) for t in range(n)])
            L.append(rows);offset+=a
        for mask in range(1,2**len(w)):
            G=[i for i in range(len(w)) if (mask>>i)&1]
            A=[a for i in G for a in L[i]]
            ck(rank(A)==sum(w[i] for i in G))
            ck(all(sum(row)==0 for row in A))
            for i,j in product(range(len(A)),repeat=2):
                ck(sum(x*y for x,y in zip(A[i],A[j]))==2*int(i==j))
        # For orthogonal layers compare greedy contiguous rank count to all cut placements
        for r in range(max(w),sum(w)+1):
            greedy=1;total=0
            for a in w:
                if total+a>r:greedy+=1;total=0
                total+=a
            optimum=len(w)
            for mask in range(2**(len(w)-1)):
                loads=[w[0]]
                for j,x in enumerate(w[1:]):
                    if (mask>>j)&1:loads.append(x)
                    else:loads[-1]+=x
                if max(loads)<=r:optimum=min(optimum,len(loads))
            ck(greedy==optimum)
    # Exact phase defect vs aggregate nominal capacity
    w=(2,2,2)
    for k in (1,2,3):
        opt=min(sum(max(0,sum(w[i] for i,t in enumerate(g) if t==j)-3) for j in range(k)) for g in product(range(k),repeat=len(w)))
        ck(opt=={1:3,2:1,3:0}[k])
    return count
if __name__=='__main__':print(run())
