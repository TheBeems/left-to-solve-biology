"""Two layers of constraints for many strict quadratic maxima.

Based on the grid, cycles and uniform penalty proof in woud420-4
(929e7abf9369c30654d80e0c55f222e38e0baea8, LTS desk #2420).
Extends TheBeems #350 (b4c1f3b0b18ef9b4f7e59c6a96660d77ec45c6c5)
and #380 (41b79ad890f86e7b89ec99a35d731edc6256633b). Six additional
multipliers are used in ordinary groups with restricted tree catalogs,
including two with a slope-two exceptional direction.
"""
import json
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations

K, B = 63, 28
N = 28*K*B
L = 112*K*B
TARGET, SECOND = 377, 21173
R = 10*K*B+B+1
H = 100*R
Q_BOUND = 12
PENALTY = 1 + H**2 * Q_BOUND + 2 * (2 * H + 1) * H**2 * Q_BOUND**2 * L
MARK = tuple(int(e // 4 < 3 and e % 4 < 2) for e in range(28))
GLOBAL = tuple(int(e // 4 in (0, 3, 4) and e % 4 < 2) for e in range(28))
GOOD = (4, 12, 20, 28)
EXTRA = ((44, 52, 86), (-12, -20, -54))
E_MULTIPLIERS = GOOD + tuple(mu for group in EXTRA for mu in group)
SLOPE_TWO_MULTIPLIERS = (86, -54)


def game(i, j):
    """Integer payoff at any pair of strategy indices."""
    def rows(index):
        block, e = divmod(index, 28)
        col, row = divmod(e, 4)
        result = {10*block + col: 16}
        if row < 3:
            result[10*block+7+row] = 28
        if MARK[e]:
            result[10*K*B+block//K] = 4*TARGET+2
        if GLOBAL[e]:
            result[R-1] = 2*SECOND
        return result

    a, b = rows(i), rows(j)
    norm = K*B*(7*16**2 + 3*28**2) + B*(4*TARGET+2)**2 + (2*SECOND)**2
    gram = (L**2 * len(a.keys() & b.keys())
            - L*(sum(a.values())+sum(b.values())) + norm)
    reward = q_entry(i % 28, j % 28) if i // 28 == j // 28 else 0
    return L*L*reward - PENALTY*gram


def q_entry(e, f):
    if e // 4 != f // 4:
        return 0
    d = 4 if e // 4 < 3 else 5
    return (7 + d) * (e == f) - d * (e % 4 < 2 and f % 4 < 2)


def margins(x):
    cols = tuple(sum(x[j:j + 4]) for j in range(0, 28, 4))
    rows = tuple(sum(x[i::4]) for i in range(4))
    return cols + rows


def charge(x):
    return sum(a * b for a, b in zip(x, MARK))


def trees():
    """Choose an undirected tree on the four rows, then three marked columns."""
    def component(root, edges):
        seen = {root}
        for _ in range(3):
            for i, j in edges:
                if i in seen or j in seen:
                    seen.update((i, j))
        return seen

    for edges in combinations(combinations(range(4), 2), 3):
        if len(component(0, edges)) != 4:
            continue
        columns = [[16 * (i == j) for i in range(4)] for j in range(4)]
        for edge in edges:
            i, j = edge
            size = len(component(i, set(edges) - {edge}))
            col = [0] * 4
            col[i], col[j] = 4 * (4 - size), 4 * size
            columns.append(col)
        for first in combinations(range(7), 3):
            order = first + tuple(j for j in range(7) if j not in first)
            yield tuple(x for j in order for x in columns[j])


def directions(v):
    """One signed cycle per absent cell, positive at that cell."""
    adj = [[] for _ in range(11)]
    for e, x in enumerate(v):
        if x:
            i, j = e % 4, 4 + e // 4
            adj[i].append((j, e))
            adj[j].append((i, e))
    for e, x in enumerate(v):
        if x:
            continue
        source, goal = e % 4, 4 + e // 4
        paths = {source: ()}
        todo = [source]
        while todo:
            i = todo.pop()
            for j, edge in adj[i]:
                if j not in paths:
                    paths[j] = paths[i] + (edge,)
                    todo.append(j)
        assert len(paths) == 11
        d = [(e, 1)]
        d.extend((f, -1 if i % 2 == 0 else 1)
                 for i, f in enumerate(paths[goal]))
        vector = [0] * 28
        for f, sign in d:
            vector[f] = sign
        assert margins(vector) == (0,) * 11
        yield d, charge(vector)


def gaps(x, cycles):
    """The inactive gaps are a + s*mu/2 for shared multiplier mu/2."""
    pay = []
    for e in range(28):
        j = 4 * (e // 4)
        pay.append(sum(q_entry(e, f) * x[f] for f in range(j, j + 4)))
    return [(-sum(sign * pay[f] for f, sign in d), s) for d, s in cycles]


def local():
    """Type, multiplier, array and direction of the extra edge."""
    for v in trees():
        assert margins(v) == (16,)*7+(28,)*4
        assert min(v) >= 0 and sum(x > 0 for x in v) == 10
        cycles = list(directions(v))
        assert len(cycles) == 18
        tree_gaps = gaps(v, cycles)
        valid = tuple(mu for mu in E_MULTIPLIERS
                      if all(2*a+s*mu >= 1 for a, s in tree_gaps))
        assert all(mu in valid for mu in GOOD)
        for group in EXTRA:
            assert all((mu in valid) == (group[0] in valid) for mu in group)
        yield 'V', valid, v, {}
        for j, (d, s) in enumerate(cycles):
            if s not in (0, 1, 2):
                continue
            step_bound = min(v[i] for i, sign in d if sign < 0)
            start, stride = (2//s, 4//s) if s else (2, 2)
            for step in range(start, step_bound, stride):
                x = list(v)
                for i, sign in d:
                    x[i] += step*sign
                assert margins(x) == margins(v)
                assert min(x) >= 0 and sum(a > 0 for a in x) == 11
                g = gaps(x, cycles)
                # On E the active equation forces the multiplier. An F grid
                # only occurs in the special group, where the old range applies.
                if s:
                    mu, remainder = divmod(-2*g[j][0], s)
                    if remainder or (s == 2 and mu not in SLOPE_TWO_MULTIPLIERS):
                        continue
                    multipliers = (mu,)
                else:
                    multipliers = GOOD
                for mu in multipliers:
                    if mu not in E_MULTIPLIERS:
                        continue
                    if 2*g[j][0]+s*mu != 0:
                        continue
                    if min(2*a+t*mu for l, (a, t) in enumerate(g) if l != j) >= 1:
                        yield 'E' if s else 'F', mu, x, dict(d)


def catalog():
    """Return all local masks with the two degree indices, in deterministic order."""
    rows = {('V', 0): [], **{('V', mu): [] for group in EXTRA for mu in group}}
    for mu in E_MULTIPLIERS:
        rows['E', mu] = []
    for mu in GOOD:
        rows['F', mu] = []
    used = set()
    odd_second = Counter()
    for tag, mu, x, d in local():
        assert charge(x) % 4 == (2 if tag == 'E' else 0)
        first = charge(x)//4
        bits = [sum(1 << i for i in range(4) if x[4*j+i]) for j in range(7)]
        for order1 in permutations(range(3)):
            for order2 in permutations(range(3, 7)):
                order = order1+order2
                ix = [4*order[j]+i for j in (0, 3, 4) for i in (0, 1)]
                if tag == 'F' and sum(d.get(i, 0) for i in ix) <= 0:
                    continue
                total = sum(x[i] for i in ix)
                if total % 2:
                    assert tag == 'E' and mu in SLOPE_TWO_MULTIPLIERS
                    odd_second[mu] += 1
                    continue
                second = total//2
                assert first <= 12 and second <= 24
                mask = sum(bits[c] << (4*j) for j, c in enumerate(order))
                key = (tag, mask, first)
                if tag == 'F':
                    key += (mu, second)
                assert key not in used
                used.add(key)
                row = (mask, first, second)
                if tag == 'V':
                    rows['V', 0].append(row)
                    for m in mu:
                        if m not in GOOD:
                            rows['V', m].append(row)
                else:
                    rows[tag, mu].append(row)
    assert len(rows['V', 0]) == 80640
    assert [len(rows['E', m]) for m in GOOD] == [28800, 23040, 23040, 28800]
    for group in EXTRA:
        assert [len(rows['E', m]) for m in group] == [8064, 2304, 960]
    assert odd_second == {mu: 768 for mu in SLOPE_TWO_MULTIPLIERS}
    assert [len(rows['F', m]) for m in GOOD] == [39168, 38976, 38976, 39168]
    assert all(len(rows['V', mu]) == 69120 for group in EXTRA for mu in group)
    # Each restricted list retains the common tree traversal order.
    assert rows['V', EXTRA[0][0]] != rows['V', EXTRA[1][0]]
    return rows


def catalog_g():
    """Two extra cells on one grid, supplying both shared constraints."""
    rows = set()
    orders = [a + b for a in permutations(range(3)) for b in permutations(range(3, 7))]
    for v in trees():
        cycles = list(directions(v))
        neutral = [(f, d, sum(a * b * q_entry(i, j) for i, a in d for j, b in d))
                   for f, (d, s) in enumerate(cycles) if s == 0]
        for e, (d1, s) in enumerate(cycles):
            if s != 1:
                continue
            for step1 in range(2, 16, 4):
                x1 = list(v)
                for i, sign in d1:
                    x1[i] += step1 * sign
                first_gaps = gaps(x1, cycles)
                for f, d2, curvature in neutral:
                    assert curvature > 0
                    # The neutral stationarity equation is independent of mu.
                    step2, remainder = divmod(first_gaps[f][0], curvature)
                    if remainder or not 0 < step2 < 16 or step2 % 2:
                        continue
                    x = x1.copy()
                    for i, sign in d2:
                        x[i] += step2 * sign
                    if min(x) < 0 or sum(a > 0 for a in x) != 12:
                        continue
                    g = gaps(x, cycles)
                    mu = -2 * g[e][0]
                    if mu not in GOOD or g[f][0] != 0:
                        continue
                    if any(2 * a + s * mu < 1 for k, (a, s) in enumerate(g) if k not in (e, f)):
                        continue
                    assert margins(x) == (16,) * 7 + (28,) * 4
                    assert charge(x) % 4 == 2
                    first = charge(x) // 4
                    bits = [sum(1 << i for i in range(4) if x[4 * j + i]) for j in range(7)]
                    d2 = dict(d2)
                    for order in orders:
                        indices = [4 * order[j] + i for j in (0, 3, 4) for i in (0, 1)]
                        second = sum(x[i] for i in indices)
                        if second % 2 or not sum(d2.get(i, 0) for i in indices):
                            continue
                        mask = sum(bits[c] << (4 * j) for j, c in enumerate(order))
                        rows.add((mask, first, second // 2))
    assert len(rows) == 20736
    return sorted(rows)


def block_list(rows, special, degree, quota):
    """Lazy support sequence of a group, cut off after quota masks."""
    def visit(pos, masks, a, b):
        if not (0 <= a <= 12*(K-pos) and 0 <= b <= 24*(K-pos)):
            return
        if pos == K:
            yield tuple(masks)
            return
        kind = 'G' if pos == e == f else 'E' if pos == e else 'F' if pos == f else 'V'
        key = mu if kind in ('E', 'F') or (kind == 'V' and mu not in GOOD) else 0
        for mask, i, j in rows[kind, key]:
            masks.append(mask)
            yield from visit(pos+1, masks, a-i, b-j)
            masks.pop()
    for mu in GOOD if special else E_MULTIPLIERS:
        for e in range(K):
            for f in (range(K) if special else (-1,)):
                if f != e or mu == GOOD[0]:
                    for mask in visit(0, [], TARGET, degree):
                        if not quota:
                            return
                        quota -= 1
                        yield mask


def supports(rows, U, W):
    """Compressed list. The outer product below counts it without expansion."""
    unit = 10**290
    def visit(pos, total, masks):
        if pos == B:
            if total == 0:
                yield tuple(masks)
            return
        for j, count in enumerate(W if pos == special else U):
            take = count//unit*unit
            if take and 0 <= total-j <= (B-pos-1)*24*K:
                for block in block_list(rows, pos == special, j, take):
                    yield from visit(pos+1, total-j, masks+[block])
    for special in range(B):
        yield from visit(0, SECOND, [])


def conv(a,b):
    out=Counter()
    for (i,j),u in a.items():
        for (r,t),v in b.items():
            out[i+r,j+t]+=u*v
    return out


def inner(v,e,f,g):
    w=Counter()
    all_e=Counter()
    for mu in GOOD:
        w.update(conv(e[mu],f[mu]))
        all_e.update(e[mu])
    u=conv(v[0],all_e)
    # W = K [X^TARGET] V^(K-2) ((K-1) sum E_mu F_mu + V G).
    w=Counter({key: (K-1)*num for key,num in w.items()})
    w.update(conv(v[0],g))
    def powers(trees, *ends):
        # Pack the z'/4 coefficients as base 2^width digits. The same tree
        # power can be shared by all multipliers with identical V families.
        width = 1072
        max_tail = max(sum(poly.values()) for poly in ends)
        assert sum(trees.values())**(K-2) * max_tail * K < 1 << width
        p = [1]
        terms = [(i, j//2, c) for (i, j), c in trees.items()]
        assert all(j % 2 == 0 for i, j in trees)
        for k in range(1, K-1):
            low = max(0, TARGET-12*(K-k))
            high = min(TARGET, 12*k)
            out = [0]*(high+1)
            for t, x in enumerate(p):
                if not x:
                    continue
                for i, j, c in terms:
                    if low <= t+i <= high:
                        out[t+i] += (x*c) << (width*j)
            p = out
        return tuple(extract(p, poly, width) for poly in ends)

    def extract(p, poly, width):
        parts=[0,0]
        for (i,j),c in poly.items():
            parts[j%2]+=(p[TARGET-i]*(K*c))<<(width*(j//2))
        size=width//8
        data=[x.to_bytes(757*size,'little') for x in parts]
        r=[int.from_bytes(data[i%2][(i//2)*size:(i//2+1)*size],'little')
           for i in range(1513)]
        assert parts[1]>>(width*756)==0
        return r
    U, W = powers(v[0], u, w)
    for group in EXTRA:
        extra_e = Counter()
        for mu in group:
            extra_e.update(e[mu])
        (extra_u,) = powers(v[group[0]], conv(v[group[0]], extra_e))
        U = [a+b for a, b in zip(U, extra_u)]
    return U, W


def outer(U,W):
    from decimal import Decimal, localcontext, Inexact, Rounded
    unit=10**290
    u,w=[[c//unit for c in row] for row in (U,W)]
    assert 28*sum(u)**27*sum(w)<10**600
    def encode(row):
        return Decimal(''.join(str(c).zfill(600) for c in reversed(row)))
    with localcontext() as ctx:
        ctx.prec=30000000
        ctx.Emax=30000000
        ctx.traps[Inexact]=ctx.traps[Rounded]=True
        a=encode(u)
        r=28*encode(w)
        for i in [1,2,4,8,16]:
            if 27&i:
                r*=a
            if i<16:
                a*=a
        s=format(r,'f')
    c=int(s[-600*(SECOND+1):-600*SECOND])
    return c*unit**28


def catalog_digest(rows):
    return sha256(''.join(f'{mask},{i},{j}\n' for mask, i, j in sorted(rows)).encode()).hexdigest()


def coefficient_digest(coefficients):
    return sha256(b''.join(c.to_bytes(134, 'big') for c in coefficients)).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertion checks")
    assert R == 17669 and N == 49392
    assert max(sum(abs(q_entry(i, j)) for j in range(28))
               for i in range(28)) == Q_BOUND
    assert all(q_entry(i, j) == q_entry(j, i) for i in range(28) for j in range(28))
    assert game(0, N-1) == game(N-1, 0)
    assert PENALTY-H**2*Q_BOUND > 2*(2*H+1)*H**2*Q_BOUND**2*L
    rows = catalog()
    def poly(t, m):
        return Counter((i, j) for mask, i, j in rows[t, m])
    v = {m: poly('V', m) for m in (0, *(group[0] for group in EXTRA))}
    e = {m: poly('E', m) for m in E_MULTIPLIERS}
    f = {m: poly('F', m) for m in GOOD}
    for m in v:
        print('V rows', m, len(rows['V', m]), catalog_digest(rows['V', m]))
    for m in E_MULTIPLIERS:
        print('E rows', m, len(rows['E', m]), catalog_digest(rows['E', m]))
    rows['G', 0] = catalog_g()
    assert all(mask.bit_count() == 12 and 0 <= i <= 12 and 0 <= j <= 24
               for mask, i, j in rows['G', 0])
    sig = catalog_digest(rows['G', 0])
    assert sig == '3956e03afed77af5b49ed74024deabd9a68dde58366ad261119c870c4058e409'
    print('G rows', len(rows['G', 0]), sig)
    U, W = inner(v, e, f, poly('G', 0))
    print('group rows SHA256, 134 bytes per coefficient', coefficient_digest(U), coefficient_digest(W))
    total = outer(U, W)
    print("strategies", N, "support size", R, "penalty", PENALTY)
    print("support count SHA256, 4000-byte big-endian",
          sha256(total.to_bytes(4000,'big')).hexdigest())
    # Print the integer count without relying on the interpreter digit limit.
    pieces = []
    rest = total
    while rest:
        rest, part = divmod(rest, 10**1000)
        pieces.append(str(part).zfill(1000))
    print("supports", ''.join(reversed(pieces)).lstrip('0'))
    lo = 1497478929825
    assert lo**N < total*10**(12*N) < (lo+1)**N
    print(json.dumps({"interval":[f"{n // 10**12}.{n % 10**12:012d}" for n in (lo, lo+1)]}))


if __name__ == "__main__":
    main()
