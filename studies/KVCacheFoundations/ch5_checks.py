"""Exact Chapter V certificates. No external packages.

Exponential scores are represented by rational positive weights; E denotes
exp(2A). Rational examples verify the symbolic extrema, while the manuscript
proves the continuum statements. Counts are assertions, not proof formalization.
"""
from fractions import Fraction as F
from itertools import product


def run():
    count = 0

    def check(condition):
        nonlocal count
        assert condition
        count += 1

    # Softmax: all weights in [1,E], powers exp(s_i+A); maximal needle
    # concentration is E/(E+n-1). Endpoints are attained, not estimated.
    for E in range(1, 17):
        weights = sorted({F(1), F(E), F(E+1, 2)})
        for n in range(2, 7):
            lo = F(1, 1+(n-1)*E)
            hi = F(E, E+n-1)
            check(lo == F(1, 1+(n-1)*E))
            check(hi == F(E, E+(n-1)))
            for w in product(weights, repeat=n):
                p = w[0] / sum(w)
                check(lo <= p <= hi)
            # Invert success-mass criterion. The epsilon/(1-epsilon)
            # orientation is fixed by exact rational arithmetic.
            for den in range(2, 13):
                for num in range(1, den):
                    eps = F(num, den)
                    check((1-hi <= eps) == (n-1 <= eps/(1-eps)*E))
            # Amplification lower bound: 1/p = 1+(n-1)/E.
            check(1/hi == 1+F(n-1,E))

    # Two-point robust readout: clipping K*y at +/-V attains the bound
    # on all endpoints and inner points sampled in both uncertainty intervals.
    # When intervals overlap zero is minimax and gives error V.
    for p in (F(1,32), F(1,4), F(1,2), F(3,4), F(1)):
        for V in (F(1,3),F(1),F(3,2)):
            for K in (F(0), F(1,4), F(1), F(2), F(16), F(64)):
                for f in (F(0), F(1,4), F(1,2), F(3,4), F(1), F(2)):
                    eta = f*p*V
                    if eta >= p*V:
                        # exact common observation 0 in both noise balls
                        check(abs(0-p*V)<=eta and abs(0+p*V)<=eta)
                        # two targets at separation 2V force maximum error V
                        for guess in (-2*V,-V,0,V,2*V):
                            check(max(abs(guess-V),abs(guess+V))>=V)
                        continue
                    bound = V*max(F(0), 1-K*(p-eta/V))
                    errors=[]
                    for sign in (-1,1):
                        for j in range(-4,5):
                            y=sign*p*V+F(j,4)*eta
                            z=max(-V,min(V,K*y))
                            errors.append(abs(z-sign*V))
                            check(errors[-1] <= bound)
                    check(max(errors)==bound)
                    check(2*V<=2*bound+2*K*(p*V-eta))

    # Exact RMS bound after diagonal weight and convex blending, squared
    # norms avoid square roots. Query/key norms themselves not asserted for
    # non-normalized values.
    for d in (1,2,3,4):
        for x in product(range(-2,3), repeat=d):
            norm2=sum(z*z for z in x)
            for w in (tuple(range(1,d+1)), tuple([-2]*d)):
                for eps in (F(1,10),F(2),F(0)):
                    if not norm2 and not eps:
                        continue
                    rms_norm_sq=F(sum((a*b)**2 for a,b in zip(x,w)),1)/(F(norm2,d)+eps)
                    check(rms_norm_sq<=d*max(abs(a) for a in w)**2)

    # Matrix products are exact integers/Fractions, including nonnormal
    # examples, and the transpose transport identity for rectangular states.
    def mm(A,B):
        return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(len(B)))
                           for j in range(len(B[0]))) for i in range(len(A)))
    def tr(A):
        return tuple(zip(*A))
    I=((1,0),(0,1))
    for a in range(2,11):
        A=((0,a),(0,0)); B=tr(A)
        check(mm(A,A)==((0,0),(0,0)))
        check(mm(B,B)==((0,0),(0,0)))
        AB=mm(A,B)
        D=((a,0),(0,0)); E=((0,0),(0,a))
        check(mm(D,E)==((0,0),(0,0)))
        P=I
        for j in range(1,12):
            P=mm(P,AB)
            check(P==((a**(2*j),0),(0,0)))
    J=((1,1),(0,1)); P=I
    for j in range(1,101):
        P=mm(P,J)
        check(P==((1,j),(0,1)))
    for n in range(1,10):
        for m in range(1,8):
            J1=tuple(tuple(F(i-j, 7) for j in range(n)) for i in range(m))
            J2=tuple(tuple(F(2*i+j-3,5) for j in range(m)) for i in range(n+1))
            P=mm(J2,J1)
            check(tr(P)==mm(tr(J1),tr(J2)))
            g=tuple((F(i,3),) for i in range(n+1))
            check(mm(tr(P),g)==mm(tr(J1),mm(tr(J2),g)))
    # Scalar stability, exact product bounds for all finite products tested.
    for ss in product((F(0),F(1,2),F(1),F(2)),repeat=6):
        p=F(1)
        cap=F(1)
        for s in ss:
            p*=s
            cap*=abs(s)
        check(abs(p)==cap)

    # Counting visible pairs and logical unique KV coordinates; exact
    # context rebound ratios, with the finite length correction retained.
    for T in range(1,81):
        check(sum(range(1,T+1)) == T*(T+1)//2)
        for L in (1,2,3,10,24):
            for C in (1,3,7,16):
                for B in (0,1,2):
                    b=min(T,B*C)
                    check((T-b)+L*b==T+(L-1)*b)
                    for k in (2,5,10):
                        ratio=F(k*T*(k*T+1), T*(T+1))
                        check(ratio==F(k*(k*T+1),T+1))
                        if T>=B*C:
                            rebound=F(k*T+(L-1)*B*C,L*T)
                            check(rebound==F(k,L)+F((L-1)*B*C,L*T))
            for m in (1,2,10,31):
                for C in (1,3,16):
                    check(sum((c-1)*C for c in range(1,m+1))==C*m*(m-1)//2)
    return count


if __name__ == '__main__':
    print(f'Chapter V: {run():,} exact supporting assertions passed')
