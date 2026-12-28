"""Exact supporting checks for reachable-state and behavioral rank."""
from fractions import Fraction as F
from itertools import product

def rank(a):
    a=[list(map(F,row)) for row in a]
    n=len(a); m=len(a[0]); z=0
    for j in range(m):
        p=next((i for i in range(z,n) if a[i][j]),None)
        if p is None: continue
        a[p],a[z]=a[z],a[p]
        u=a[z][j]; a[z]=[v/u for v in a[z]]
        for i in range(z+1,n):
            u=a[i][j]
            if u: a[i]=[v-u*w for v,w in zip(a[i],a[z])]
        z+=1
        if z==n: break
    return z

def run():
    count=0
    for D in range(1,10):
        for L in range(1,7):
            for m in range(1,5):
                indices=[k%D for k in range(L*m)]
                P=[[int(i==j) for j in range(D)] for i in indices]
                assert rank(P)==min(D,L*m)
                count+=1
    for D in range(1,7):
        for x in product(range(-1,2),repeat=D):
            for eps in (F(1,3),F(2),F(10)):
                s=eps+F(sum(v*v for v in x),D)
                # DN multiplied by s**(3/2): s I - xx^T/D
                P=[[s*int(i==j)-F(x[i]*x[j],D) for j in range(D)] for i in range(D)]
                assert rank(P)==D
                count+=1
                assert all(sum(P[i][j]*x[j] for j in range(D))==eps*x[i] for i in range(D))
                count+=1
    for T in range(1,8):
        A=[[F(2**(j*t),1+sum(2**(j*s) for s in range(1,T+1))) for t in range(1,T+1)] for j in range(T)]
        assert rank(A)==T
        count+=1
        for L in (1,2,4):
            for r in (1,2,3):
                x=[[[F((7*t+3*l+b)%9-4,4) for b in range(r)] for l in range(L)] for t in range(T)]
                # Prefix forward dynamics: attention with q=0 is uniform,
                # output writes exclusively to currently visited block.
                h=[[z[:] for z in token] for token in x]
                caches=[]
                for l in range(L):
                    vals=[token[l][:] for token in h]
                    assert vals==[token[l] for token in x]
                    count+=1
                    caches.append(vals)
                    for t in range(T):
                        h[t][l]=[h[t][l][b]+sum(vals[s][b] for s in range(t+1))/F(t+1) for b in range(r)]
                for j in range(T):
                    probe=[[F(0) for _ in range(r)] for l in range(L)]
                    for l in range(L):
                        assert probe[l]==[F(0)]*r
                        count+=1
                        weights=[F(2**(j*t),1+sum(2**(j*s) for s in range(1,T+1))) for t in range(1,T+1)]
                        probe[l]=[sum(w*caches[l][t][b] for t,w in enumerate(weights)) for b in range(r)]
                        assert probe[l]==[sum(A[j][t]*x[t][l][b] for t in range(T)) for b in range(r)]
                        count+=1
    for J in range(2,12):
        grid=[F(-1)+F(2*j,J-1) for j in range(J)]
        for i in range(J):
            for j in range(i+1,J):
                assert abs(grid[i]-grid[j])>=F(2,J-1)
                count+=1
    return count

if __name__=="__main__":
    print(f"IV-A: {run():,} exact supporting assertions passed")
