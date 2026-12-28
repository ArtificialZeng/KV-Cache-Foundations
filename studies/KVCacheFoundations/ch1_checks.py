from fractions import Fraction as Q
from itertools import product

def run():
    checks = 0
    def ck(x):
        nonlocal checks
        assert x
        checks += 1
    
    def exp2(z):
        return Q(2**z) if z >= 0 else Q(1, 2**(-z))
    
    def dot(a,b): return sum(x*y for x,y in zip(a,b))
    
    def attn(H,q,sentinel=None):
        if sentinel is not None: H = H + [sentinel]
        w = [exp2(dot(k,q)) for k,v in H]
        Z = sum(w)
        b = len(H[0][1])
        return Z,tuple(sum(wi*v[j] for wi,(k,v) in zip(w,H))/Z
                       for j in range(b))
    
    # q denotes query divided by log(2), exact weights 2**(q.k).
    for n in range(1,6):
        H=[((i,i*i),(i-2,2*i+1)) for i in range(n)]
        for q in product(range(-2,3),repeat=2):
            Z,A=attn(H,q)
            # Common translation, whole-history duplication, and
            # common convolution are invisible to isolated attention.
            ck(attn([((k[0]+2,k[1]-1),v) for k,v in H],q)[1]==A)
            ck(attn(H+H,q)[1]==A)
            shifts=[(-3,2),(4,0)]
            ck(attn([((k[0]+s[0],k[1]+s[1]),v)
                     for k,v in H for s in shifts],q)[1]==A)
            key=(2,-1)
            t0=(0,0);t1=(1,2)
            _,A0=attn(H,q,(key,t0));_,A1=attn(H,q,(key,t1))
            sq=exp2(dot(key,q))
            ck(tuple(x-y for x,y in zip(A1,A0))==
               tuple(sq*(x-y)/(Z+sq) for x,y in zip(t1,t0)))
            recZ=sq/(A1[0]-A0[0])-sq
            ck(recZ==Z)
            ck(tuple((Z+sq)*x-sq*t for x,t in zip(A0,t0))==
               tuple(Z*x for x in A))
    
    H0=[((0,),(0,)),((0,),(2,))]
    H1=[((0,),(1,)),((0,),(1,))]
    for q in product(range(-5,6),repeat=1):
        for t in range(-3,4):
            ck(attn(H0,q,((2,),(t,)))==attn(H1,q,((2,),(t,))))
    
    def rank(M):
        M=[list(map(Q,r)) for r in M]
        h=len(M);w=len(M[0]);r=0
        for c in range(w):
            piv=next((i for i in range(r,h) if M[i][c]),None)
            if piv is None:continue
            M[r],M[piv]=M[piv],M[r]
            d=M[r][c]
            M[r]=[v/d for v in M[r]]
            for i in range(r+1,h):
                if M[i][c]:
                    d=M[i][c]
                    M[i]=[a-d*b for a,b in zip(M[i],M[r])]
            r+=1
            if r==h:break
        return r
    
    # Exact finite evaluation Jacobian after rescaling key variations
    # by log(2). This nonzero diagonal rescaling does not affect rank.
    for n in range(1,5):
        for a,b in product((1,2),repeat=2):
            K=[(0,)*a]+[(3**i,)+(i+1,)*(a-1) for i in range(n-1)]
            V=[tuple((j+1)*i+i*i for j in range(b)) for i in range(n)]
            sums=[tuple(x+y for x,y in zip(K[i],K[j]))
                  for i in range(n) for j in range(i,n)]
            ck(len(set(sums))==len(sums))
            H=list(zip(K,V))
            rows=[]
            for q in product(range(-4,5),repeat=a):
                Z,A=attn(H,q)
                p=[exp2(dot(k,q))/Z for k in K]
                for j in range(b):
                    # All key columns, then all value columns.
                    row=[p[i]*q[t]*(V[i][j]-A[j])
                         for i in range(n) for t in range(a)]
                    row += [p[i]*int(s==j)
                            for i in range(n) for s in range(b)]
                    for t in range(a):
                        ck(sum(row[i*a+t] for i in range(n))==0)
                    rows.append(row)
            ck(rank(rows)==(n-1)*a+n*b)
            ck(rank([row[a:] for row in rows])==(n-1)*a+n*b)
    
    # Contracted dependency graph longest paths.
    for J,L in product(range(1,13),repeat=2):
        for mode in ('standard','reuse','final'):
            depth={}
            for j in range(J):
                depth[j,0]=0
                for ell in range(1,L+1):
                    parents=[depth[j,ell-1]]
                    for i in range(j):
                        parents.append(depth[i,ell-1])
                        if mode=='reuse':parents.append(depth[i,L-1])
                        if mode=='final':parents.append(depth[i,L])
                    depth[j,ell]=1+max(parents)
            target={'standard':L,'reuse':J*(L-1)+1,'final':J*L}[mode]
            ck(max(depth.values())==target)
        for C in range(1,8):
            for r in range(C):
                ideal=J*C+(L-1)*C+L*r
                ck(ideal==J*C+L*C-C+L*r)
                physical=J*C+L*C+L*r if J>=2 else ideal
                ck(physical-ideal==(C if J>=2 else 0))
    
    return checks

if __name__=="__main__": print(run())
