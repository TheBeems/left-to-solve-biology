"""Universal upper bound 87 for tanglegrams on 21 leaves.
Adapted under CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/.
Sources in https://github.com/lefttosolve-bio/left-to-solve-biology:
woud420 PRs #310 (projection and parity search) and #313 (two-child projections),
ajghergich #305 (free-column recurrence and shifted dominance).
Changes: memoized free profiles by child costs, reciprocal cherry counts,
and unique integer root overlap by a certified budget, at size 21.
"""
import json
from bisect import bisect_right
from collections import defaultdict
from functools import cache, lru_cache
from itertools import combinations_with_replacement, groupby, product

N = 21
SCALE = 1 << N
LEAF = ()
CHERRY = (LEAF, LEAF)
CUTOFF = 34
G = CUTOFF * SCALE


def require(test):
    if not test:
        raise ArithmeticError("unexpected census or inequality")


@cache
def splits(t):
    if isinstance(t, int):
        return frozenset([t]), ()
    (a, A), (b, B) = map(splits, t)
    require(a.isdisjoint(b))
    return a | b, A + B + ((a, b),)


def matrix(t, u):
    left, A = splits(t)
    right, B = splits(u)
    require(left == right)
    return tuple(
        tuple(len(a & c) * len(b & d) - len(a & d) * len(b & c) for c, d in B)
        for a, b in A
    )


def vectors(rows):
    choices = [(0,) * len(rows[0])]
    for row in rows:
        choices = [
            tuple(i + s * j for i, j in zip(v, row)) for v in choices for s in (1, -1)
        ]
    return choices


@cache
def size(t):
    return sum(map(size, t)) if t else 1


@lru_cache(maxsize=16384)
def curve(A):
    """Scaled expectations of the absolute shifted signed sum."""
    counts = {0: 1}
    for d in A:
        after = defaultdict(int)
        for s, k in counts.items():
            after[s + d] += k
            after[s - d] += k
        counts = after
    # For integer shifts the first difference changes by twice the
    # mass of the signed sum at the negated shift.
    values = [sum(abs(s) * k for s, k in counts.items())]
    delta = counts.get(0, 0)
    for t in range(sum(A)):
        values.append(values[-1] + delta)
        delta += 2 * counts.get(-t - 1, 0)
    return tuple(x << (N - len(A)) for x in values)


@lru_cache(maxsize=120000)
def mean(A):
    if not A:
        return 0
    if 2 * A[0] >= sum(A):
        return A[0] * SCALE
    return curve(A[1:])[A[0]]


def retain(values):
    if len(values) == 1:
        return tuple(values)
    kept = []
    for b in sorted(values, key=lambda v: (sum(v), v)):
        if not any(all(x <= y for x, y in zip(curve(a), curve(b))) for a in kept):
            kept.append(b)
    return tuple(kept)


def merge(A, B, d):
    return tuple(sorted(A + B + ((d,) if d else ()), reverse=True))


def totals(types):
    r, rr, b, bb, rb = types
    return r + 2 * rr + rb, b + 2 * bb + rb


@cache
def free(types):
    """Profiles from arbitrary trees on contracted color types."""
    red, blue = totals(types)
    if red * blue == 0 or sum(types) == 1:
        return ((),)
    out = set()
    for u in product(*(range(x + 1) for x in types)):
        if not any(u):
            continue
        v = tuple(a - b for a, b in zip(types, u))
        if u > v:
            continue
        r, b = totals(u)
        d = abs(r * blue - b * red)
        out.update(merge(A, B, d) for A, B in product(free(u), free(v)))
    return retain(out)


@cache
def fees(r, b, i, j):
    a = r - 2 * i
    c = b - 2 * j
    return tuple(
        z * SCALE + min(map(mean, free((a - z, i, c - z, j, z))))
        for z in range(1 + min(a, c))
    )


@cache
def first(t):
    if not t:
        return (0,)
    if t == CHERRY:
        return (SCALE, SCALE)
    a, b = t
    table = [1000 * SCALE] * (1 + size(t) // 2)
    for i, x in enumerate(first(a)):
        for j, y in enumerate(first(b)):
            for z, fee in enumerate(fees(size(a), size(b), i, j)):
                k = i + j + z
                table[k] = min(table[k], x + y + fee)
    return tuple(table)


@lru_cache(maxsize=50000)
def root_profiles(t, r):
    """One fully colored tree. Group by numbers of red and blue cherries."""
    if not t:
        return {(0, 0): ((),)}
    if t == CHERRY:
        return {(int(r == 2), int(r == 0)): ((),)}
    a, b = t
    out = defaultdict(set)
    for x in range(max(0, r - size(b)), min(r, size(a)) + 1):
        d = abs(x * size(t) - r * size(a))
        U, V = root_profiles(a, x), root_profiles(b, r - x)
        for ((i, j), As), ((k, l), Bs) in product(U.items(), V.items()):
            out[i + k, j + l].update(merge(A, B, d) for A, B in product(As, Bs))
    return {key: retain(vals) for key, vals in out.items()}


def tables(rows):
    groups = defaultdict(list)
    for j, row in enumerate(rows):
        for key, cost in row.items():
            groups[key].append((cost, j))
    out = {}
    for key, items in groups.items():
        thresholds = []
        masks = [0]
        for fee, block in groupby(sorted(items), key=lambda x: x[0]):
            mask = masks[-1]
            for _, j in block:
                mask |= 1 << j
            thresholds.append(fee)
            masks.append(mask)
        out[key] = thresholds, masks
    return out


def query(table, row, limit):
    allowed = 0
    for key, cost in row.items():
        if key in table:
            fees, masks = table[key]
            allowed |= masks[bisect_right(fees, limit - cost)]
    return allowed


# Projected tree IDs 0,1,2 represent empty, singleton and original cherry.
# The unmarked tree (1,1) has a different ID from a surviving original cherry.
children = [(), (), (1, 1)]
weight = [0, 1, 2]
marked = [0, 0, 1]


@cache
def join(i, j):
    if i > j:
        return join(j, i)
    if not i:
        return j
    children.append((i, j))
    weight.append(weight[i] + weight[j])
    marked.append(marked[i] + marked[j])
    return len(children) - 1


@cache
def project(t):
    if not t:
        return 1
    if t == CHERRY:
        return 2
    return join(*map(project, t))


@lru_cache(maxsize=600)
def colors(t, r):
    if t == 1:
        return ((r, 1 - r, ()),)
    if t == 2:
        return ((r, 2 - r, ()),)
    a, b = children[t]
    out = defaultdict(set)
    for x in range(max(0, r - weight[b]), min(r, weight[a]) + 1):
        d = abs(x * weight[t] - r * weight[a])
        for (i, j, A), (k, l, B) in product(colors(a, x), colors(b, r - x)):
            out[join(i, k), join(j, l)].add(merge(A, B, d))
    return tuple((i, j, A) for (i, j), values in out.items() for A in retain(values))


def charge(t, i, j, A):
    return (marked[t] - marked[i] - marked[j]) * SCALE + mean(A)


@lru_cache(maxsize=1024)
def choices(t, r):
    groups = defaultdict(dict)
    for i, j, A in colors(t, r):
        row = groups[marked[i], marked[j]]
        cost = charge(t, i, j, A)
        if (i, j) not in row or cost < row[i, j]:
            row[i, j] = cost
    return tuple(
        (k, l, sorted((cost, i, j) for (i, j), cost in values.items()))
        for (k, l), values in groups.items()
    )


@cache
def directional(t, u):
    if weight[t] <= 2:
        return (weight[t] - 1) * SCALE
    a, b = u
    A, B = first(a), first(b)
    best = 1000 * SCALE
    for k, l, values in choices(t, size(a)):
        base = A[k] + B[l]
        for fee, i, j in values:
            if fee + base >= best:
                break
            x = directional(i, a)
            if fee + x + B[l] < best:
                best = min(best, fee + x + directional(j, b))
    return best


def possible(t, u, limit):
    a, b = u
    A, B = first(a), first(b)
    for k, l, values in choices(project(t), size(a)):
        base = A[k] + B[l]
        for fee, i, j in values:
            if fee + base > limit:
                break
            x = directional(i, a)
            if fee + x + B[l] <= limit and fee + x + directional(j, b) <= limit:
                return True
    return False


def projected_screen(pairs, limit):
    for _ in range(2):
        pairs.sort(key=lambda q: (q[0], size(q[1][0])))
        pairs = [(u, t) for t, u in pairs if possible(t, u, limit)]
        print("Pairs after directional test", len(pairs), flush=True)
    return pairs


@cache
def full(t):
    return (1 << size(t)) - 1


@lru_cache(maxsize=80000)
def projected(t, m):
    if not m:
        return 0
    if m == full(t):
        return project(t)
    a, b = t
    return join(projected(a, m & full(a)), projected(b, m >> size(a)))


@cache
def masks(t):
    if not t:
        return ()
    a, b = t
    h = size(a)
    return (
        masks(a)
        + tuple((x << h, y << h) for x, y in masks(b))
        + ((full(a), full(b) << h),)
    )


@lru_cache(maxsize=80000)
def options(t, m, r):
    if not r:
        return (0,)
    if r == m.bit_count():
        return (m,)
    a, b = t
    h = size(a)
    x, y = m & full(a), m >> h
    symmetric = a == b and m == full(t)
    return tuple(
        i | (j << h)
        for k in range(max(0, r - y.bit_count()), min(r, x.bit_count()) + 1)
        for i in options(a, x, k)
        for j in options(b, y, r - k)
        if not symmetric or i <= j
    )


@cache
def ordinary(t):
    return tuple(i for i, (x, y) in enumerate(masks(t)) if (x | y).bit_count() > 2)


@lru_cache(maxsize=100000)
def column(t, u, m, x):
    a, b = u
    y = m ^ x
    row = tuple(
        (x & i).bit_count() * (y & j).bit_count()
        - (x & j).bit_count() * (y & i).bit_count()
        for i, j in masks(t)
    )
    A = tuple(sorted((abs(row[i]) for i in ordinary(t) if row[i]), reverse=True))
    U, I, J = projected(t, m), projected(t, x), projected(t, y)
    delta = (
        charge(U, I, J, A) + directional(I, a) + directional(J, b) - directional(U, u)
    )
    require(delta >= 0)
    return delta, row


def extend(sums, col, limit):
    if not sums:
        return [col] if sum(map(abs, col)) <= limit else None
    out = []
    for v in sums:
        a = tuple(x + y for x, y in zip(v, col))
        if sum(map(abs, a)) > limit:
            return None
        b = tuple(x - y for x, y in zip(v, col))
        if sum(map(abs, b)) > limit:
            return None
        out.extend((a, b))
    return out


def exclude(pairs, g):
    calls = branches = 0

    def visit(t, frontier, slack, sums):
        nonlocal calls, branches
        calls += 1
        s, i = max((size(u), i) for i, (u, _) in enumerate(frontier))
        require(s > 2)
        u, m = frontier[i]
        a, b = u
        parity = (
            sum(size(v) // 2 for v, _ in frontier)
            - s // 2
            + size(a) // 2
            + size(b) // 2
        )
        for x in options(t, m, size(a)):
            branches += 1
            delta, col = column(t, u, m, x)
            if delta > slack:
                continue
            values = extend(sums, col, g - parity)
            if values is None:
                continue
            after = frontier[:i] + ((a, x), (b, m ^ x)) + frontier[i + 1 :]
            visit(t, after, slack - delta, values)

    for t, u in pairs:
        cost = directional(project(t), u)
        reverse = directional(project(u), t)
        if reverse > cost:
            t, u, cost = u, t, reverse
        visit(t, ((u, full(t)),), g * SCALE - cost, ())
    print("Partial assignments and split choices", calls, branches)
    require((calls, branches) == (150339, 3344193))


@cache
def combine(n, m, left, right):
    """Same free-column bound as first, memoized by sizes and cost arrays."""
    if n == m == 1:
        return (SCALE, SCALE)
    result = [1000 * SCALE] * (1 + (n + m) // 2)
    for i, x in enumerate(left):
        for j, y in enumerate(right):
            for z, cost in enumerate(fees(n, m, i, j)):
                k = i + j + z
                result[k] = min(result[k], x + y + cost)
    return tuple(result)


def profiles():
    """Group by actual and opposite cherry counts and smaller root size."""
    trees = [[], [LEAF]]
    entries = {LEAF: (1, 0, (0,))}
    groups = defaultdict(list)
    total = 0
    for s in range(2, N + 1):
        row = []
        for i in range(1, s // 2 + 1):
            pairs = (
                combinations_with_replacement(trees[i], 2)
                if 2 * i == s
                else product(trees[i], trees[s - i])
            )
            for a, b in pairs:
                n, k, x = entries[a]
                m, l, y = entries[b]
                t = (a, b)
                c = combine(n, m, x, y)
                marks = k + l + int(s == 2)
                if s < N:
                    entries[t] = (s, marks, c)
                    row.append(t)
                else:
                    total += 1
                    if min(c) <= G:
                        for j, v in enumerate(c):
                            if v <= G:
                                groups[marks, j, n].append((t, x, y))
        trees.append(row)
    combine.cache_clear()
    counts = defaultdict(int)
    for (k, j, _), group in groups.items():
        counts[k, j] += len(group)
    initial = sum(
        x * (x + 1) // 2 if k == j else x * counts.get((j, k), 0)
        for (k, j), x in counts.items() if k <= j
    )
    print("Shapes, free pairs", total, initial, flush=True)
    require(initial == 689926)
    return {key: group for key, group in groups.items() if (key[1], key[0]) in counts}


@cache
def budgets(A, B, m):
    """Allow even some infeasible counts. The later coloring ensures feasibility."""
    out = {}
    for i, x in enumerate(A):
        for j, y in enumerate(B):
            z = m - i - j
            if z >= 0 and x + y + z * SCALE <= G:
                out[i, j] = G - x - y - z * SCALE
    return out


@cache
def roots(t, r):
    """Minimum noncherry root-column expectation at the forced overlap."""
    a, b = t
    p = size(a)
    x = (r * p + 10) // 21
    d = abs(21 * x - r * p)
    require(d <= 10 and 0 <= x <= p and 0 <= r - x <= size(b))
    out = {}
    child_rows = product(root_profiles(a, x).items(), root_profiles(b, r - x).items())
    for ((i, j), As), ((k, l), Bs) in child_rows:
        key = i + k, j + l
        for A, B in product(As, Bs):
            v = mean(merge(A, B, d))
            if v < out.get(key, 1000 * SCALE):
                out[key] = v
    return out


@cache
def price(A, B, m):
    return {key: G - v for key, v in budgets(A, B, m).items()}


def possible_group(groups, k, j, p, r):
    # The smallest possible root determinant for ANY integer overlap.
    d = abs(21 * ((r * p + 10) // 21) - r * p)
    return [
        (t, A, B) for t, A, B in groups[k, j, p]
        if max(budgets(A, B, j).values(), default=-1) >= d * SCALE
    ]


def root_pairs(groups):
    pairs = []
    for k, j, p in sorted(groups):
        if k > j:
            continue
        for r in range(1, 11):
            if (j, k, r) not in groups or (k == j and r < p):
                continue
            A = possible_group(groups, k, j, p, r)
            B = possible_group(groups, j, k, r, p)
            if not A or not B:
                continue
            # Verify uniqueness of the nearest overlap before using roots.
            require(all(max(budgets(C, D, j).values()) < 11 * SCALE for _, C, D in A))
            require(all(max(budgets(C, D, k).values()) < 11 * SCALE for _, C, D in B))
            costs = tables(price(C, D, k) for t, C, D in B)
            vals = tables(roots(t, p) for t, C, D in B)
            for ii, (t, C, D) in enumerate(A):
                live = query(costs, roots(t, r), G)
                if k == j and p == r:
                    live &= (1 << (ii + 1)) - 1
                if live:
                    live &= query(vals, price(C, D, j), G)
                while live:
                    bit = live & -live
                    pairs.append((t, B[bit.bit_length() - 1][0]))
                    live -= bit
    print("Pairs after root test", len(pairs), flush=True)
    return pairs


def lower_witness():
    # Size 21 from Darby Bailey's PR #256. Equal labels are matched.
    left = ((((0, 3), 5), (((1, 2), 6), 4)), (((((7, 13), 9), 12), ((8, 11), 10)), ((((14, 18), 17), 20), ((15, 19), 16))))
    right = ((((0, 14), 7), ((1, 8), 15)), ((((2, 16), 9), ((3, 17), 10)), (((4, 11), 18), (((5, 19), 12), ((6, 13), 20)))))
    require(splits(left)[0] == frozenset(range(21)))
    m = matrix(left,right)
    a = vectors(m[:10])[:512]
    b = vectors(m[10:])
    peak = max(sum(abs(i+j) for i,j in zip(x,y)) for x,y in product(a,b))
    require(peak == 40)
    print("Newick L =",str(left).replace(" ","")+";")
    print("Newick R =",str(right).replace(" ","")+";")
    print("Identity matching 0..20, signed peak",peak,flush=True)
    return (210-peak)//2

def check21():
    lower = lower_witness()
    pairs = root_pairs(profiles())
    require(len(pairs) == 775)
    for f in (price, budgets, roots, root_profiles):
        f.cache_clear()
    pairs = projected_screen(pairs, G)
    require(len(pairs) == 3)
    exclude(pairs, CUTOFF)
    upper = (210 - CUTOFF - 1) // 2
    require((lower, upper) == (85, 87))
    print("Bounds for the unrestricted maximum at 21 leaves:", lower, upper)


# The 23-leaf witnesses and the one-hole grid optimum.
"""A 23-leaf tanglegram and an exhaustive upper bound for its grid family."""
import json
from functools import cache
from itertools import product, combinations_with_replacement
import numpy as np


@cache
def shapes(n):
    if n == 1:
        return ((),)
    return tuple((a, b) for i in range(1, n // 2 + 1)
                 for a, b in product(shapes(i), shapes(n - i))
                 if 2 * i < n or a <= b)


def layouts(t, start=0):
    if not t:
        return [(start,)]
    a = layouts(t[0], start)
    b = layouts(t[1], start + len(a[0]))
    return [p for x, y in product(a, b) for p in (x + y, y + x)]


def attachment_tables(t):
    orders = layouts(t)[::2]  # fix the root flip
    n = len(orders[0])
    def imbalance(h):
        return np.array([abs(n - 1 - 2 * p.index(h)) for p in orders])

    @cache
    def profiles(a):
        if a & (a - 1) == 0:
            return {(0,) * len(orders)}
        result = set()
        b = (a - 1) & a
        while b > a // 2:  # exactly one child contains the high bit
            cut = tuple(abs(sum(1 if p.index(i) < p.index(j) else -1
                                for i in range(n) if b >> i & 1
                                for j in range(n) if (a ^ b) >> j & 1))
                        for p in orders)
            for x, y in product(profiles(b), profiles(a ^ b)):
                result.add(tuple(u + v + z for u, v, z in zip(x, y, cut)))
            b = (b - 1) & a
        return result

    @cache
    def reduced(a):
        values = np.array(sorted(profiles(a), key=sum), dtype=np.int64)
        keep = np.ones(len(values), dtype=bool)
        for i, x in enumerate(values):
            if keep[i]:
                keep[i+1:] &= ~(values[i+1:] >= x).all(axis=1)
        return values[keep]

    return imbalance, reduced


def row_costs():
    pairs = set()
    for t in shapes(4):
        rank, get = attachment_tables(t)
        full = get(15)
        for hole in range(4):
            q = rank(hole)
            for indices in combinations_with_replacement(range(len(full)), 5):
                total = full[list(indices)].sum(axis=0)
                for extra in get(15 ^ (1 << hole)):
                    scores = total + extra
                    pairs.add((max(scores[q == 1], default=-1000), max(scores[q == 3])))
    return {k for k in pairs
            if not any(j != k and j[0] <= k[0] and j[1] <= k[1] for j in pairs)}


def grid_upper():
    pairs = row_costs()
    assert pairs == {(-1000, 21), (21, 15), (23, 11), (19, 17), (17, 19)}
    cases = 0
    for t in shapes(6):
        rank, get = attachment_tables(t)
        v = get(63)
        totals = v.sum(axis=1)
        floor = totals.min()
        for hole in range(6):
            w = get(63 ^ (1 << hole))
            q = rank(hole)
            for i, j in pairs:
                cases += 1
                target = 47 - np.maximum(i + q, j + 3 * q)
                for row in w:
                    slack = target.sum() - 3 * floor - row.sum()
                    if slack < 0:
                        continue
                    cand = np.where(totals <= floor + slack)[0]
                    for a, b in combinations_with_replacement(cand, 2):
                        rem = target - row - v[a] - v[b]
                        if rem.sum() >= floor:
                            assert not (v[cand] <= rem).all(axis=1).any()
    assert cases == 180
    print("4 by 6 with one hole: no maximum signed score at most 47")


def witness23():
    # Entry (3,4) missing, label 22 replaces label 23.
    def label(i, j):
        assert (i, j) != (3, 4)
        return min(22, 6 * i + j)
    def replace(t, f):
        if isinstance(t, int):
            return f(t)
        return (replace(t[0], f), replace(t[1], f))
    rows = [(((5, 1), 3), ((4, 0), 2)), (((5, 1), 2), ((4, 0), 3)),
            (5, ((4, 1), (3, (2, 0)))), (((5, 1), 2), (3, 0))]
    cols = [(((3, 0), 1), 2)] * 3 + [((3, (1, 0)), 2), ((2, 0), 1), (3, ((2, 0), 1))]
    left = replace((0, (1, (2, 3))), lambda i: replace(rows[i], lambda j: label(i, j)))
    right = replace(((0, 1), (2, (3, (4, 5)))), lambda j: replace(cols[j], lambda i: label(i, j)))
    return left, right


def peak23(left, right):
    print("Left Newick", str(left).replace(" ", "") + ";")
    print("Right Newick", str(right).replace(" ", "") + ";")
    print("Identity matching 0..22")
    def ancestors(tree):
        entries = {}
        def rec(t):
            if isinstance(t, int):
                return [t]
            a, b = rec(t[0]), rec(t[1])
            for i, j in product(a, b):
                entries[i, j] = (t, 1)
                entries[j, i] = (t, -1)
            return a + b
        assert sorted(rec(tree)) == list(range(23))
        return entries
    a, b = ancestors(left), ancestors(right)
    left_nodes = list(dict.fromkeys(t for t, _ in a.values()))
    right_nodes = list(dict.fromkeys(t for t, _ in b.values()))
    mat = np.zeros((22, 22), dtype=np.int64)
    for i in range(23):
        for j in range(i):
            x, s = a[i, j]
            y, u = b[i, j]
            mat[left_nodes.index(x), right_nodes.index(y)] += s * u
    best = 0
    for start in range(0, 1 << 21, 16384):
        indices = np.arange(start, start + 16384, dtype=np.int64)
        signs = 1 - 2 * ((indices[:, None] >> np.arange(22)) & 1)
        best = max(best, int(np.abs(signs @ mat).sum(axis=1).max()))
    assert best == 49
    return (253 - best) // 2


def check23():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    grid_upper()
    value = peak23(*witness23())
    second = ((((((14,4),((1,17),7)),(11,10)),(((12,13),(19,21)),((8,20),((6,16),22)))),((2,0),((5,18),((3,15),9)))),((((14,(12,2)),(11,(8,3))),((1,(19,5)),6)),((((7,(21,0)),(20,(4,18))),(13,(10,(22,9)))),((17,15),16))))

    def sizes(tree):
        if isinstance(tree, int):
            return [1]
        a, b = map(sizes, tree)
        return a + b + [a[-1] + b[-1]]

    assert [sizes(t).count(6) for t in second] == [0, 2]
    assert peak23(*second) == value
    print(json.dumps({"interval": [str(value), str(value)]}))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check21()
    check23()
