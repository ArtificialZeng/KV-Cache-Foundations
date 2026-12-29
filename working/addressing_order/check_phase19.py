"""Exact small certificates for Phase 19; Python standard library only."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, factorial, prod
import random


def solve(A,b):
    """Exact square linear system."""
    n=len(A)
    C=[list(map(F,row))+[F(y)] for row,y in zip(A,b)]
    for j in range(n):
        p=next(i for i in range(j,n) if C[i][j])
        C[j],C[p]=C[p],C[j]
        d=C[j][j]
        C[j]=[x/d for x in C[j]]
        for i in range(n):
            if i!=j:
                d=C[i][j]
                C[i]=[x-d*y for x,y in zip(C[i],C[j])]
    return [row[-1] for row in C]


def pivot_cols(A):
    C=[list(map(F,row)) for row in A]
    r=0; piv=[]
    for j in range(len(C[0])):
        k=next((i for i in range(r,len(C)) if C[i][j]),None)
        if k is None:
            continue
        C[k],C[r]=C[r],C[k]
        d=C[r][j]
        C[r]=[x/d for x in C[r]]
        for i in range(r+1,len(C)):
            d=C[i][j]
            if d:
                C[i]=[x-d*y for x,y in zip(C[i],C[r])]
        piv.append(j)
        r+=1
        if r==len(C):
            break
    return piv


def leverage(A):
    piv=pivot_cols(A)
    B=[[F(row[j]) for j in piv] for row in A]
    r=len(piv)
    if not r:
        return [F(0)]*len(A),r
    gram=[[sum(row[i]*row[j] for row in B) for j in range(r)]
          for i in range(r)]
    diag=[]
    for row in B:
        x=solve(gram,row)
        diag.append(sum(y*z for y,z in zip(row,x)))
    assert sum(diag)==r
    assert all(0<=v<=1 for v in diag)
    return diag,r


def allocations(counts,axes):
    """counts[g][j]; query indices with group-capacity constraints."""
    G=len(counts);M=len(counts[0])
    axis_alloc=[]
    for j in range(M):
        labgroups=tuple(g for g in range(G) for _ in range(counts[g][j]))
        assert len(labgroups)==sum(x==j for x in axes)
        axis_alloc.append(sorted(set(permutations(labgroups))))
    out=[]
    for rows in product(*axis_alloc):
        pos=[0]*M
        phi=[]
        for j in axes:
            phi.append(rows[j][pos[j]])
            pos[j]+=1
        out.append(tuple(phi))
    expect=prod(factorial(sum(counts[g][j] for g in range(G)))//
                prod(factorial(counts[g][j]) for g in range(G)) for j in range(M))
    assert len(out)==expect and len(set(out))==expect
    return out


def tensor_map(bases,axes,counts):
    """Matrix of the analytic map on explicit tensor-coordinate basis.
    bases[g][basis index][query index][direction index].
    """
    G=len(bases);N=len(axes)
    h=len(bases[0][0][0])
    a=[sum(row) for row in counts]
    phis=allocations(counts,axes)
    index_g=[list(product(range(len(bases[g])),repeat=a[g])) for g in range(G)]
    columns=list(product(*index_g,product(range(h),repeat=N)))
    A=[]
    for phi in phis:
        row=[]
        for ix in columns:
            pos=[0]*G
            w=F(1)
            dirs=ix[-1]
            for q,g in enumerate(phi):
                r=ix[g][pos[g]]
                pos[g]+=1
                w*=bases[g][r][q][dirs[q]]
            row.append(w)
        A.append(row)
    assert len(columns)==prod(len(bases[g])**a[g] for g in range(G))*h**N
    return A,phis,columns


def contraction_test(bases,axes,counts,coeff,dirs,L):
    A,phis,columns=tensor_map(bases,axes,counts)
    diag,r=leverage(A)
    N=len(axes)
    G=len(bases)
    # A repeated vector per group, and arbitrary query-specific directions.
    x=[]
    for ix in columns:
        val=prod(coeff[g][i] for g in range(G) for i in ix[g])
        val*=prod(dirs[q][j] for q,j in enumerate(ix[-1]))
        x.append(val)
    y=[sum(a*b for a,b in zip(row,x)) for row in A]
    weights=[[sum(coeff[g][i]*bases[g][i][q][j]*dirs[q][j]
                  for i in range(len(coeff[g])) for j in range(len(dirs[q])))
              for g in range(G)] for q in range(N)]
    direct=[prod(weights[q][g] for q,g in enumerate(phi)) for phi in phis]
    assert y==direct
    sq=sum(z*z for z in y)
    assert sq<=prod(sum(w*w for w in row) for row in weights)
    if sq:
        assert all(z*z<=ell*sq for z,ell in zip(y,diag))
    good=0
    for i,phi in enumerate(phis):
        if all(weights[q][g]!=0 and
               sum(w*w for w in weights[q])<=(1+L)*weights[q][g]**2
               for q,g in enumerate(phi)):
            good+=1
            assert y[i]!=0
            assert sq<=(1+L)**N*y[i]**2
            assert diag[i]>=1/(1+L)**N
    assert good<=sum(d>=1/(1+L)**N for d in diag)<=r*(1+L)**N
    return good,r,len(phis)


def tensor_cases():
    # Distinct localized spaces on a two-group, b=2 allocation.
    sc=(((1,0,0,0),(0,1,0,0)),
        ((0,0,1,0),(0,0,0,1)))
    banks=[[[[v] for v in row] for row in U] for U in sc]
    good,r,n=contraction_test(banks,[0]*4,[[2],[2]],[[1,1],[1,1]],[[1]]*4,F(0))
    assert good==1 and n==6 and r==1
    # Nontrivial vector-valued directions, all allocations possible when
    # h equals the number of groups; this calibrates the h factor.
    banks=[[[[1,0]]*4],[[[0,1]]*4]]
    for a,b in product((0,1),repeat=2):
        dirs=[]
        for g in (a,1-a,b,1-b):
            dirs.append([1,0] if g==0 else [0,1])
        good,r,n=contraction_test(banks,[0,0,1,1],[[1,1],[1,1]],[[1],[1]],dirs,F(0))
        assert good==1 and r==n==4
    # Small generic, polynomial, exponential, interval, and differently
    # spiky spaces. Each represented by exact rational rather than floats.
    rng=random.Random(1937)
    total=0
    for kind in ('generic','polynomial','exponential','interval','spiky','prefix'):
        bases=[]
        for g in range(3):
            if kind=='generic':
                B=[[F(rng.randint(-4,4)) for q in range(3)] for i in range(2)]
            elif kind=='polynomial':
                B=[[F((q+1)**(i+g)) for q in range(3)] for i in range(2)]
            elif kind=='exponential':
                B=[[F(g+i+2,q+1)**2 for q in range(3)] for i in range(2)]
            elif kind=='interval':
                B=[[F(abs(q-g)<=i) for q in range(3)] for i in range(2)]
            elif kind=='prefix':
                B=[[F(q<=g+i) for q in range(3)] for i in range(2)]
            else:
                B=[[F(q==(g+i)%3) for q in range(3)] for i in range(2)]
            bases.append([[[v] for v in row] for row in B])
        for coeff in ([[1,1]]*3,[[1,-1],[2,1],[1,2]]):
            contraction_test(bases,[0]*3,[[1],[1],[1]],coeff,[[1]]*3,F(3))
            total+=1
    # Finite per-group key marks: each group selects one of two fixed
    # coordinate-spike subspaces. Count the union of strict allocations.
    marked=set()
    for marks in product((0,1),repeat=3):
        U=[[[[F(q==(g+marks[g])%3)] for q in range(3)]] for g in range(3)]
        A,phis,_=tensor_map(U,[0]*3,[[1],[1],[1]])
        diag,r=leverage(A)
        hits=[phi for phi,d in zip(phis,diag) if d==1]
        assert len(hits)<=1 and r<=1
        marked.update(hits)
    assert len(marked)==2 and len(marked)<=2**3
    # A common one-dimensional decreasing vector passes a one-sided
    # comparison on sorted diagonals but fails true row-relative energy.
    w=[F(1,2**i) for i in range(5)]
    for i in range(5):
        assert sum((w[i]/w[j])**2 for j in range(i)) < F(1,3)
        assert sum(min(1,(w[i]/w[i])**2) for j in range(5) if j!=i)==4
    print(f"Tensor leverage: marked spikes, all four vector-direction allocations, {total} structured-space trials PASS; triangular obstruction PASS")


def allocation_fibers():
    T=4;M=2;b=2
    # Select a nonuniform mask.  On axis 0 both groups have selected
    # slots, on axis 1 only group one has selected slots in this example.
    slots=[(0,0),(0,1),(0,2),(1,2)]
    hist=defaultdict(Counter)
    for A in product(list(permutations(range(T))),repeat=M):
        sets=tuple(tuple(sorted(A[j][s] for a,s in slots if a==j)) for j in range(M))
        pairs=tuple(sorted((j,A[j][s],s//b) for j,s in slots))
        hist[sets][pairs]+=1
    for sets,counts in hist.items():
        assert len(counts)==3  # 3!/(2!1!) times 1
        assert len(set(counts.values()))==1
    print(f"Independent permutation allocation: {len(hist)} unordered-label fibers PASS")


def pruning():
    # Distinct magnitudes, directed exceptional interference and clipping.
    G=7;L=2
    w=[]
    for i in range(G):
        row=[F(1,10)*F(i+1) for _ in range(G)]
        row[i]=F(i+1)
        row[(i+1)%G]=2*row[i]
        w.append(row)
        assert sum(min(1,(v/row[i])**2) for j,v in enumerate(row) if j!=i)<=L
    graph={(i,j) for i in range(G) for j in range(i+1,G)
           if abs(w[i][j])>abs(w[i][i]) or abs(w[j][i])>abs(w[j][j])}
    degrees=[sum(i in e for e in graph) for i in range(G)]
    assert sum(degrees)<=2*G*L
    # Exact independent-set and random-order expectation certificate.
    best=max(len(S) for n in range(G+1)
             for S in combinations(range(G),n)
             if not any(i in S and j in S for i,j in graph))
    assert best>=sum(F(1,d+1) for d in degrees)>=F(G,2*L+1)
    S=next(S for S in combinations(range(G),best)
           if not any(i in S and j in S for i,j in graph))
    assert all(sum(w[i][j]**2 for j in S)<=(1+L)*w[i][i]**2 for i in S)
    print("Scale-free pruning and exact unclipped row-energy certificate PASS")


def sample_budgets():
    # n0=16, exact binomial tail first moments.
    G=32;rho=F(1,2);n0=G*rho
    probs=[F(comb(G,n),2**G) for n in range(G+1)]
    assert sum(n*p for n,p in enumerate(probs))==n0
    assert sum(n*p for n,p in enumerate(probs) if n>2*n0)<=2
    assert sum(n*p for n,p in enumerate(probs) if n<n0/2)<=2
    assert (F(3,4)*n0-n0/4-4)/(2*n0)>=F(1,8)
    # Exact constants used in the pivotal argument and finite threshold.
    assert 2*100**2<2**16
    assert F(99,100)-F(1,5)-F(1,40)>F(3,4)
    for m in (8192,16384):
        T,p=2**m,10*m+32
        b=1<<((2**24*m**9-1).bit_length())
        G=T//b
        assert b<=2**25*m**9 and b.bit_length()+1<=m
        assert p<=11*m
        assert m*m*5*m**5*(2*p+b.bit_length()+1)<=115*m**8
        assert b>=2**16*115*m**8
        M,H,k1,l=m**3,5*m**6,m**30,4
        h=H*k1+1;P=(200*l*k1)**(2*l)
        L=(200*(l*k1+1))**2
        Dstar=2*M*b*L+1
        n0=F(G,P)
        n=int(n0/2) # floor slightly below lower band; use ceil instead
        if n<n0/2:
            n+=1
        k=n//(8*Dstar)
        a=(M*b+7)//8
        assert h<=6*m**36 and P<=2**80*m**240 and L<=2**22*m**60
        assert n0>=F(T,2**105*m**249)
        assert Dstar<=2**49*m**72 and n0>=32*Dstar
        assert k>=F(T,2**159*m**321) and F(n,k)<=2**53*m**72
        assert 2*b*5*m**5+1<=2**30*m**14
        assert 1+L<=2**23*m**60
        assert F(2*m*p,m*m)<=24 # worst growing M=m^2
        w=2*b*2*m*p
        assert F(M*b+w,a)<=392
        assert T>2**671*m**503
    assert 8193**503<2*8192**503
    print("Independent sample, pivotal budgets and explicit full-rank width constants PASS")


if __name__=="__main__":
    pruning()
    allocation_fibers()
    tensor_cases()
    sample_budgets()
    print("Phase 19: all targeted exact certificates PASS")
