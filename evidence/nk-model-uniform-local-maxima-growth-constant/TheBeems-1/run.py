"""Uniform adjacent NK, K=2. Integer triangular polynomial transfer."""
from collections import defaultdict
from functools import cache
from fractions import Fraction as Q
from math import comb, factorial, lcm
import json


@cache
def alternating(n):
    return [(-1)**k * comb(n, k) for k in range(n+1)]


def local(side, other, upper, den):
    # Local coordinates X,Y, z on this side, 1-z on the other side.
    # First integrate z^k h(Y,z) on 0..1-Y and on its complement.
    moments = [defaultdict(int) for _ in range(4)]
    for k, row in enumerate(moments):
        for (i,j), c in side.items():
            n = j+k+1
            v = c * (den//n)
            for a, w in enumerate(alternating(n)):
                row[i+a] += v*w
        for (i,j), c in other.items():
            for b, t in enumerate(alternating(k)):
                n = j+b+1
                v = c*t*(den//n)
                for a,w in enumerate(alternating(i)):
                    row[n+a] += v*w

    # Full cubic continuation, in powers of X+Y and z.
    result = defaultdict(int)
    sign, offset = (-1,3) if upper else (1,0)
    for k,row in enumerate(moments):
        for b in range(4-k):
            t = 3-k-b
            v = (comb(3,k)*comb(3-k,b)*sign**(k+b)
                 * (offset**t-3*(offset-1)**t))
            for a in range(b+1):
                w = v*comb(b,a)
                for e,u in row.items():
                    result[a,e+b-a] += w*u

    # Restore the missing truncated cubic on 0..1-X-Y.
    # First collect powers Y^i*(X+Y)^b, then split (X+Y)^b.
    tmp = defaultdict(int)
    for (i,j), c in side.items():
        v = (3 if upper else -3)*c*(den//(4*comb(j+4,4)))
        for b,w in enumerate(alternating(j+4)):
            tmp[i,b] += v*w
    for (i,b), u in tmp.items():
        for a in range(b+1):
            result[a,i+b-a] += u*comb(b,a)
    return dict(result)


def transfer(h,d):
    den = lcm(*range(1,d+5), *(4*comb(j+4,4) for j in range(d+1)))
    return [local(h[s],h[1-s],s,den) for s in range(2)], 6*den


@cache
def falling(n):
    if n == 0:
        return [1]
    a = falling(n-1)
    return [x-(n-1)*y for x,y in zip([0]+a,a+[0])]


def project(row,d):
    # Subtract polynomials vanishing at all points of the degree-d
    # triangular grid. Round only in candidate construction.
    for n in range(d+4,d,-1):
        for a in range(n+1):
            b = n-a
            t = row.pop((a,b),0)
            if not t:
                continue
            for i,x in enumerate(falling(a)):
                if not x:
                    continue
                for j,y in enumerate(falling(b)):
                    if y and i+j<n:
                        row[i,j] = row.get((i,j),0)-t*x*y//d**(n-i-j)


def trial(d, rounds, digits):
    scale = 10**digits
    h = [{(0,0):scale} for _ in range(2)]
    for _ in range(rounds):
        v,_ = transfer(h,d)
        for row in v: project(row,d)
        pivot = v[1][0,0]
        h = [{k:(x*scale+pivot//2)//pivot for k,x in row.items()
              if sum(k)<=d} for row in v]
    return h


def bernstein(row,d):
    # d! times the Bernstein coefficients via two binomial transforms.
    temp = defaultdict(int)
    for (a,b), c in row.items():
        x = c*factorial(a)*factorial(b)*factorial(d-a-b)
        for i in range(a,d-b+1):
            temp[i,b] += x*comb(i,a)
    result = defaultdict(int)
    for (i,b), x in temp.items():
        for j in range(b,d-i+1):
            result[i,j] += x*comb(j,b)
    return result


def bounds(h, v, d, den):
    low, high = [], []
    for side, image in zip(h,v):
        b = bernstein(side,d+4)
        w = bernstein(image,d+4)
        assert len(b)==(d+5)*(d+6)//2 and min(b.values())>0
        ratios = [Q(w[k],x*den) for k,x in b.items()]
        low.append(min(ratios))
        high.append(max(ratios))
    return min(low),max(high)



def pairing(a,b,d,swap=False):
    """Integral of a(x,y)b(x,y), optionally swapping inputs of a."""
    f = [factorial(i) for i in range(2*d+3)]
    weights = [[f[i]*f[j]*(f[-1]//f[i+j+2])
                for j in range(2*d-i+1)] for i in range(2*d+1)]
    total = 0
    for p,q in zip(a,b):
        for (i,j), x in p.items():
            if swap:
                i,j = j,i
            total += x*sum(y*weights[i+k][j+l] for (k,l),y in q.items())
    return Q(total,f[-1])


def hs_square():
    # 15120 times the integrals of F(i+u+x)^2 in x for i=0,1.
    first = [60,420,1260,2100,1470,-252,-840,180]
    second = [4398,10080,5040,-5040,-2310,1512,420,-180]
    z = sum(Q(x*y,i+j+2) for i,x in enumerate(first) for j,y in enumerate(first))
    z += sum(Q(x*y,(i+j+1)*(i+j+2)) for i,x in enumerate(second) for j,y in enumerate(second))
    return z/15120**2


def sharpen(h,v,d,den):
    m,M = bounds(h,v,d,den)
    a, c = Q(62243,100000), Q(132,1000)
    hs = hs_square()
    assert hs == Q(109424921,653837184)
    assert a < m <= M < 1 and hs-a**4 < c**2
    B = pairing(h,h,d+4)
    D = pairing(h,h,d+4,True)
    R = pairing(h,v,d+4,True)/(den*D)
    assert D>0 and m<=R<=M and 1+R < 7*(R**2-c)
    u = R.denominator
    w = [{k:u*x-den*R.numerator*p.get(k,0) for k,x in q.items()}
         for p,q in zip(h,v)]
    assert all(p.keys()<=q.keys() for p,q in zip(h,v))
    W = pairing(w,w,d+4)/(den*u)**2
    assert W>=0 and 56**2*B*W<D**2
    # The squared norm of the first row in a Schur basis can be
    # estimated from (T^2)*h by applying T twice to Jh.
    reflected = [{(j,i):x for (i,j),x in p.items()} for p in h]
    once,g = transfer(reflected,d)
    twice,k = transfer(once,d+4)
    U = pairing(twice,twice,d+8) / ((g*k)**2 * B)
    assert 14**2 * W * 10**80 < B
    assert hs-U+Q(1,10**39) < (a*Q(417,1000))**4
    return R-8*W/D, R+8*W/D


def show(lo,hi,n):
    t = 10**n
    return [f"0.{z:0{n}d}" for z in [lo*t//1,-(-hi*t//1)]]


def main():
    if not __debug__:
        raise ArithmeticError("run with assertions enabled")
    d = 40
    h = trial(d,95,135)
    image,den = transfer(h,d)
    lo,hi = sharpen(h,image,d,den)
    assert 0 < lo < hi < 1 and hi-lo < Q(7,10**95)
    print(json.dumps({"interval": show(lo,hi,99)}))


if __name__ == "__main__":
    main()
