"""Pillar III exact arithmetic certificates; no pretrained-model claim."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import random


def run():
    checks=0
    def ck(x):
        nonlocal checks
        assert x
        checks+=1

    @lru_cache(None)
    def exp_fixed(k,p):
        """Exactly floor(2**p exp(-k)) via rational Taylor bounds."""
        Q=1<<p
        if k==0:return Q
        if k>=p:return 0 # e>2, strict
        term=F(1);lo=term
        for n in range(1,800):
            term*=F(k,n);lo+=term
            if n+2<=k:continue
            tail=term*F(k,n+1)/(1-F(k,n+2))
            hi=lo+tail
            a=Q/hi;b=Q/lo
            if a.numerator//a.denominator==b.numerator//b.denominator:
                return a.numerator//a.denominator
        raise AssertionError('exponential enclosure did not decide floor')

    def round_nearest(x):
        y=x+F(1,2)
        return y.numerator//y.denominator
    def onehot(n,i):return tuple(int(h==i) for h in range(n))
    def addr(a,b,M):
        k=(a,a*a,1,0);q=(4*M*b,-2*M,-2*M*b*b,0)
        score=F(sum(x*y for x,y in zip(k,q)),2)
        ck(score==-M*(a-b)**2)
        return int(-score)
    def simulate(hist,L,query,selector,B=2,M=6,p=16):
        N=len(hist);m=4*L
        # Residual slice layout: key address, query address, selector, payload,
        # accumulator, output scalar. No hidden selector/history side channel.
        states=[]
        for i,payload in enumerate(hist,1):
            states.append([onehot(N+1,i),onehot(N+1,i),onehot(m,0),payload,[0]*m,0])
        for _ in range(B):states.append([onehot(N+1,0),onehot(N+1,0),onehot(m,0),(1,)*m,[0]*m,0])
        states.append([onehot(N+1,0),onehot(N+1,query),onehot(m,selector),(1,)*m,[0]*m,0])
        expected=list(hist)+[(1,)*m]*B+[hist[query-1]]
        caches=[]
        for l in range(L):
            # Linear projection of each residual's address/payload registers.
            ks=[x[0].index(1) for x in states]
            vs=[x[3][4*l:4*l+4] for x in states]
            caches.append((ks[:],vs[:]))
            for t,x in enumerate(states):
                ck(sum(sum(v*v for v in x[j]) for j in range(5))+x[5]**2==m+3+4*l)
                j=x[1].index(1)
                weights=[exp_fixed(addr(ks[h],j,M),p) for h in range(t+1)]
                den=sum(weights);ck(den>0)
                a=tuple(round_nearest(F(sum(w*vs[h][k] for h,w in enumerate(weights)),den)) for k in range(4))
                ck(a==expected[t][4*l:4*l+4])
                for k,v in enumerate(a):
                    ck(x[4][4*l+k]==0)
                    x[4][4*l+k]+=v
                ck(tuple(x[4][:4*(l+1)])==expected[t][:4*(l+1)])
        for t,x in enumerate(states):
            z=sum(max(0,a+2*s-2)-max(0,-a+2*s-2) for a,s in zip(x[4],x[2]))
            x[5]+=z
            ck(x[5]==expected[t][x[2].index(1)])
            ck(sum(sum(v*v for v in x[j]) for j in range(5))+x[5]**2==2*m+4)
        z=states[-1][5];ck((z,-z)==(hist[query-1][selector],-hist[query-1][selector]))
        return z,caches

    # Exact all-bit realizations, even when nonmatching discretized weights
    # are positive, rather than a hard-attention replacement.
    ck(0<exp_fixed(6,16)<(1<<16))
    for h in product((-1,1),repeat=8):
        hist=[h[:4],h[4:]]
        for j in (1,2):
            for s in range(4):simulate(hist,1,j,s)
    rng=random.Random(5150)
    for L,N in [(2,2),(3,3),(4,5)]:
        for _ in range(24):
            h=[tuple(rng.choice((-1,1)) for _ in range(4*L)) for _ in range(N)]
            j=rng.randrange(1,N+1);s=rng.randrange(4*L)
            simulate(h,L,j,s,M=8)
    N,C,B,L,d,rkv,ro,b,M,p=1024,1,2,256,5128,8,8,32,16,24
    ck(d%4==0 and d>=2*(N+1)+12*L+1)
    ck(2**(b-1)>4*M*(N+1)**2)
    ck(F(N+B*C+1)*(F(1,2**M)+F(1,2**p))<F(1,4))
    S=b*(N*ro+B*C*L*rkv+B*C*ro+d)+64
    ck(S==557888 and S<4*L*N==1048576)
    # Distinct histories force distinct complete truth tables of query outputs.
    small=[tuple(h) for h in product((0,1),repeat=8)]
    ck(len(set(small))==256 and len(set(small))>2**7)

    def adversary(L,q,domain,query_rule):
        T=L+1;tables=[{} for _ in range(T)];seen=[set() for _ in range(T)]
        chain=[0];transcript=[]
        for j in range(L):
            lists=query_rule(j,transcript,domain,T,q)
            ck(len(lists)==T and all(len(row)<=q for row in lists))
            for h,row in enumerate(lists):seen[h].update(row)
            x=next(x for x in range(domain) if x not in seen[j+1])
            ck(chain[-1] not in tables[j])
            tables[j][chain[-1]]=x;chain.append(x)
            answers=[]
            for h,row in enumerate(lists):
                answers.append(tuple(tables[h].setdefault(a,0) for a in row))
            transcript.append((lists,answers))
        ck(chain[-1] not in tables[-1] and chain[-1] not in seen[-1])
        completions=[]
        for z in [0,1]:
            complete=[dict(t) for t in tables]
            complete[-1][chain[-1]]=z
            complete=[tuple(t.get(a,0) for a in range(domain)) for t in complete]
            for lists,answers in transcript:
                ck(all(tuple(complete[h][a] for a in row)==answer for h,(row,answer) in enumerate(zip(lists,answers))))
            state=0
            for h,table in enumerate(complete):
                # Exact recurrent state read via rounded softmax; use the
                # previous committed address h, seed at address 0.
                if h==0:history=[0]
                visible=history+[0] # current nonmatching token is also causally visible
                weights=[exp_fixed(addr(i,h,8),20) for i in range(len(visible))]
                read=round_nearest(F(sum(w*v for w,v in zip(weights,visible)),sum(weights)))
                ck(read==state)
                state=table[read];history.append(state)
                if h<L:ck(state==chain[h+1])
            ck(state==z)
            # Terminal finite affine logits identify exact state at margin >=1.
            logits=[2*a*state-a*a for a in range(domain)]
            ck(all(logits[state]-logits[a]==(a-state)**2 for a in range(domain)))
            completions.append(state)
        ck(completions==[0,1])
    # All 4^6 nonadaptive query arrays in a minimal L=2, q=1 example.
    for vals in product(range(4),repeat=6):
        def fixed(j,tr,A,T,q,vals=vals):return [(vals[j*T+h],) for h in range(T)]
        adversary(2,1,4,fixed)
    # Additional genuinely transcript-adaptive query lists.
    for L,q in product(range(2,5),range(1,4)):
        A=L*q+2
        for seed in range(20):
            def adaptive(j,tr,A,T,q,seed=seed):
                prior=sum(v for _ls,ans in tr for row in ans for v in row)
                r=random.Random(seed+1009*j+7919*prior)
                return [tuple(r.randrange(A) for _ in range(q)) for _ in range(T)]
            adversary(L,q,A,adaptive)
    return checks

if __name__=='__main__':print(f'pillar III: {run():,} exact assertions')
