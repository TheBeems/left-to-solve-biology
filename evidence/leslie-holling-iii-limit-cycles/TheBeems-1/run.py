"""Five hyperbolic cycles on a seven-parameter box. Assertions required.

Nominal parameters, centers, jet and return integrator by 0thomas,
LTS biology notes 4833, 4834, 4837. Uniform perturbation proof,
parameter error terms and variation estimates by TheBeems with Codex.
"""

import json
from fractions import Fraction as Q
from math import ceil, isqrt, lcm

if not __debug__:
    raise RuntimeError("Enable assertions")
S = 10**80
A = Q(".483192065")
B = Q("1.049153416")
s = Q(".99022810793")
a = 100 / (A * B)
b = Q("-0.99") - 1 / A - 1 / B
m = a * (1 - A / 100) * Q(".99") * (1 - B / 100)
# r=h_model=1 and K=100. Here h is only the integration step.
h = A * B / 25
assert 0 < A < 1 < B < 100 and min(s, a, m) > 0 and b * b < 4 * a
p0, p1, p2, p3, n, w0, w1, w2 = C = (
    h,
    h * (b - Q(".01")),
    h * (a - b / 100 - m),
    -h * a / 100,
    h * m,
    h * s,
    h * s * b,
    h * s * a,
)
for x in (A, Q(1), B):
    assert p0 + x * (p1 + x * (p2 + x * p3)) == 0
L = lcm(*(q.denominator for q in C))
coeff = [int(q * L) for q in C]


# Each of r,K,m,a,b,s,h_model is independently multiplied by a
# number in [1-rho,1+rho]. h is fixed and is not h_model.
rho = Q(1, 10**19)
assert 0 < rho <= Q(1, 1000)
assert b*b*(1+rho)**2 < 4*a*(1-rho)

# Every summand before collecting coefficients has at most three
# multiplicative parameters and at most one reciprocal (1/K).
# Differentiate along the segment in parameter space.
d = 4*rho*(1+rho)**3/(1-rho)**2
# Absolute coefficient perturbations for P, M, W = step*s*D.
dP = [d*h, d*h*(abs(b)+Q(".01")), d*h*(a+abs(b)/100+m), d*h*a/100]
dM = d*h*m
dW = [d*h*s, d*h*s*abs(b), d*h*s*a]


def drift(u, v):
    # Bounds for |x| <= u, |z| <= v. Trace = xP' + R + (3M-2R)z.
    p = sum(c*u**i for i, c in enumerate(dP))
    xp = sum(i*c*u**i for i, c in enumerate(dP))
    mm = dM*u*u
    ww = sum(c*u**i for i, c in enumerate(dW))
    return (u*(p+mm*v), (1+v)*(p+(mm+ww)*v),
            xp + mm + ww + (mm+2*ww)*v)


class Box:
    def __init__(self, l, r):
        assert l <= r
        self.l = l
        self.r = r

    def __add__(x, y):
        if isinstance(y, Box):
            return Box(x.l + y.l, x.r + y.r)
        return Box(x.l + y, x.r + y)

    __radd__ = __add__

    def __neg__(x):
        return Box(-x.r, -x.l)

    def __sub__(x, y):
        return x + (-y)

    def __rsub__(x, y):
        return -x + y

    def __mul__(x, y):
        if isinstance(y, Box):
            p = x.l * y.l, x.l * y.r, x.r * y.l, x.r * y.r
        else:
            p = x.l * y, x.r * y
        return Box(min(p), max(p))

    __rmul__ = __mul__

    def __abs__(x):
        return max(-x.l, x.r)

    def scaled(x, k):
        return (int((x.l * 10**k).__floor__()), ceil(x.r * 10**k))

    def sign(x):
        return int(x.l > 0) - int(x.r < 0)

    def pad(x, e):
        return Box(x.l - e, x.r + e)


def conv(x, y, k):
    return sum(
        x[i] * y[k - i] for i in range(max(0, k + 1 - len(y)), min(k + 1, len(x)))
    )


def jet(x, z, N=40):
    a0, a1, a2, a3, c, d0, d1, d2 = coeff
    X, Z = [x], [z]
    Y, U, V, T = [], [], [], [0]
    # U,V coefficients have denominator L*S**3. The defect uses L*S**4.
    D = L * S**3
    err = loss = 0
    for k in range(4 * N + 1):
        if k <= 2 * N:
            Y.append(conv(X, X, k))
        if k <= 3 * N:
            x1 = S * S * X[k] if k <= N else 0
            x2 = S * Y[k] if k <= 2 * N else 0
            x3 = conv(Y, X, k)
            nx = c * conv(Y, Z, k)
            wz = (
                (d0 * S * S * Z[k] if k <= N else 0)
                + d1 * S * conv(X, Z, k)
                + d2 * conv(Y, Z, k)
            )
            U.append((a0 * S**3 if k == 0 else 0) + a1 * x1 + a2 * x2 + a3 * x3 + nx)
            V.append(U[k] - wz)
            # T is the primitive of the trace along the approximate solution.
            tr = (a1 - d1) * x1 + (2 * a2 + c - d2) * x2 + 3 * a3 * x3 + nx + 2 * wz
            if k == 0:
                tr -= d0 * S**3
            T.append(tr // (L * S * S * (k + 1)))
        f = conv(X, U, k)
        g = (S * V[k] if k <= 3 * N else 0) - conv(Z, V, k)
        if k < N:
            d = (k + 1) * D
            X.append(f // d)
            Z.append(g // d)
            f -= d * X[-1]
            g -= d * Z[-1]
        err += abs(f)
        loss += abs(g)
    return X, Z, T, Q(err, S * D), Q(loss, S * D)


def cover(X):
    return Box(
        Q(X[0] + sum(min(t, 0) for t in X[1:]), S),
        Q(X[0] + sum(max(t, 0) for t in X[1:]), S),
    )


def value(X, t):
    v = 0
    for c in reversed(X):
        v = c + v * t // S
    return Q(v, S)


def up(x):
    return Q(ceil(S * x), S)


def minabs(x):
    return max(0, x.l, -x.r)


def exp_up(t):
    # exp(t) <= (1 - t/32)^(-32), also for negative t.
    a = Q(ceil(t * 10**12), 32 * 10**12)
    assert a < 1
    return up(1 / (1 - a)**32)


def hits(start, radius):
    """Start on z=0 with x in start +/- radius. Bound the first full return."""
    x, z = int(S * start), 0
    e = 0  # Nominal integration error.
    # Tangential and transverse variation bounds in coordinates (x, 50*z).
    phase = area = 0
    assert Q(x, S) == start
    total = Box(0, 0)
    prev = 0
    other = None
    w = Q(1, 50)
    for k in range(1500):
        X, Z, T, rx, rz = jet(x, z)
        u, v = Q(x, S), Q(z, S)
        j = (1 - v) * (p1 + u * (2 * p2 + 3 * p3 * u) + (2 * (n - w2) * u - w1) * v)
        W = Q(max(1, isqrt(int(abs(j / (n * u**3)) * 10**24))), 10**12)
        e = up(e * max(1, w / W))
        w = W
        r = max(10 * e, Q("1e-5"))
        x = cover(X).pad(r)
        z = cover(Z).pad(max(w, Q(1,50)) * r)
        assert x.l > 0 and z.r < 1
        P = p0 + x * (p1 + x * (p2 + x * p3))
        Px = p1 + x * (2 * p2 + 3 * p3 * x)
        M = n * x * x
        R = (n - w2) * x * x - w1 * x - w0
        Rx = 2 * (n - w2) * x - w1
        U = P + M * z
        V = P + R * z
        df, dg, dtau = drift(abs(x), abs(z))
        F = (x * U).pad(df)
        G = ((1 - z) * V).pad(dg)
        j11 = U + x * (Px + 2 * n * x * z)
        j22 = (1 - z) * R - V
        H = w * x * M + (1 - z) * (Px + Rx * z) * (1 / w)
        # Logarithmic norm in the coordinates (x,z/w).
        lam = max(0, max(j11.r, j22.r) + abs(H) / 2)
        assert lam < 4
        c = Q(ceil(lam * 10**10), 32 * 10**10)
        e = up((e + rx + rz / w) / (1 - c) ** 32)
        assert e < r, (k, e, r)
        tx = Px + x * (2 * p2 + 6 * p3 * x) + Rx + (6 * n * x - 2 * Rx) * z
        tz = 3 * M - 2 * R
        # The variation equation uses the actual Jacobian. Bound the
        # coefficient changes in the two diagonal and off-diagonal terms.
        u, v = abs(x), abs(z)
        dm, dw = dM*u*u, sum(c*u**i for i, c in enumerate(dW))
        dp = sum(c*u**i for i, c in enumerate(dP))
        dxp = sum(i*c*u**(i-1) for i, c in enumerate(dP) if i)
        dxr = 2*dM*u + dW[1] + 2*dW[2]*u
        err11 = dp + 3*dm*v + u*dxp
        err22 = dp + (1+2*v)*(dm+dw)
        err12 = u*dm
        err21 = (1+v)*(dxp + dxr*v)
        sym = abs(j11-j22) + err11 + err22 + abs(x*M*Q(1,50) +
            50*(1-z)*(Px + Rx*z)) + err12/50 + 50*err21
        speed2 = minabs(F)**2 + (50*minabs(G))**2
        assert speed2 > 0, ('speed', k)
        if k == 0:
            area = up(50*abs(G)*radius)
            phase = up(abs(F)*radius/speed2)
        force = up(50*(abs(F)*dg+abs(G)*df))
        growth = exp_up(max(0, (j11+j22).r + dtau))
        qmax = up(growth * (area + force))
        phase = up(phase + (sym*qmax + abs(F)*df + 2500*abs(G)*dg)/speed2)
        ex = up(e + phase*abs(F) + qmax*50*abs(G)/speed2)
        ez = up(e*w + phase*abs(G) + qmax*abs(F)/(50*speed2))
        assert ex < r and ez < max(w, Q(1,50))*r, ('tube', k)
        de = up(dtau + ex*abs(tx) + ez*abs(tz)) + Q(2 * len(T), S)
        area = up(exp_up(Q(sum(T), S)+de)*area + growth*force)
        x, z = sum(X), sum(Z)
        end = Box(Q(z, S), Q(z, S)).pad(ez).sign()
        assert end, ("end", k)
        if not cover(Z).pad(ez).sign():
            sign = G.sign()
            assert sign
            if k == 0:
                assert sign == end == -1
            elif end != prev:
                assert sign == end
                l, r = 0, S
                for _ in range(S.bit_length()):
                    t = (l + r) // 2
                    if sign * value(Z, t) > 0:
                        r = t
                    else:
                        l = t
                dt = (abs(value(Z, t)) + e * w + Q(len(Z), S)) / (sign * G).l
                y = value(X, t)
                t_all = (abs(value(Z, t)) + ez + Q(len(Z), S)) / (sign * G).l
                # Variation on the section cancels the phase term.
                section = qmax / (50 * (sign * G).l)
                cross = Box(y, y).pad(e + Q(len(X), S) + dt * abs(F) + section)
                I = (total + value(T, t)).pad(de + t_all * (abs(j11 + j22) + dtau))
                if sign == 1:
                    assert other is None and cross.r < A
                    other = cross
                else:
                    assert other is not None and cross.l > A
                    return other, cross - start, I
        else:
            assert end == prev
        prev = end
        total = (total + Q(sum(T), S)).pad(de)
    raise ArithmeticError


centers = [
    ".974789403621158396888915995855683977",
    "1.076496284961313116445011757381503822",
    "1.077077961869790708446586438509994114",
    "1.079431118863530537435330127112723208",
    "1.087493478854498701959209815868094566",
]
rad = Q("1e-10")
print("Relative radius", rho, "section radius unit", rad)
left = right = A
count = 0
for text, expected in zip(centers, [1, 1, -1, 1, -1], strict=True):
    rad = Q([10, 2, 8, 7, 3][count], 10**10)
    mid = Q(text)
    assert right < mid - rad and mid + rad < 100
    assert mid + rad < 1 if count == 0 else mid - rad > B
    print("Center", text, "radius", rad)
    for offset in (-1, 1, 0):
        other, gap, I = hits(mid + offset * rad, 0 if offset else rad)
        assert (
            other.r < left and gap.sign() == expected * offset and I.sign() == expected
        )
        if offset:
            print("  endpoint", offset, "gap * 10^34", gap.scaled(34))
        else:
            print(
                "  other x * 10^12",
                other.scaled(12),
                "log multiplier * 10^9",
                I.scaled(9),
                flush=True,
            )
    left, right = other.l, mid + rad
    count += 1
assert count == 5
print(json.dumps({"interval": [str(count)] * 2}))
