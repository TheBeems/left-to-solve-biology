"""Exact eleven-leaf HSPR and RSPR pair distance, using Theorems 8 and 10."""

from collections import Counter, deque
from functools import lru_cache
from itertools import permutations
import hashlib
import json


SOURCE = (0x300, 0x003, 0x00C, 0x40C, 0x030, 0x0C0, 0x303, 0x43C, 0x3C3, 0x7FF)
TARGET = (0x0C0, 0x420, 0x300, 0x003, 0x00C, 0x01C, 0x0DC, 0x0DF, 0x4FF, 0x7FF)
ORIGINAL_SOURCE = (0x410, 0x300, 0x003, 0x00C, 0x430, 0x0C0, 0x303, 0x43C, 0x3C3, 0x7FF)
ORIGINAL_TARGET = (0x0C0, 0x4C0, 0x300, 0x003, 0x00C, 0x01C, 0x4DC, 0x4DF, 0x4FF, 0x7FF)


def encode(clusters):
    n = len(clusters) + 1
    active = {i: 1 << i for i in range(n)}
    code = 0
    for rank, cluster in enumerate(clusters, n):
        children = [v for v, mask in active.items() if mask & cluster == mask]
        if len(children) != 2 or (active[children[0]] | active[children[1]]) != cluster:
            raise ValueError('invalid ranked tree')
        for child in children:
            code |= rank << (5 * child)
            del active[child]
        active[rank] = cluster
    if active != {2 * n - 2: (1 << n) - 1}:
        raise ValueError('invalid root cluster')
    return code


def parent_array(code, root):
    return [(code >> (5 * v)) & 31 for v in range(root)]


def moves(code, parent, low, high):
    if low > high:
        return
    children = [[] for _ in range(len(parent) + 1)]
    for v, p in enumerate(parent):
        children[p].append(v)
    for rank in range(low, high + 1):
        grafts = [v for v in range(rank) if parent[v] > rank]
        for other in children[rank]:
            promoted = code + ((parent[rank] - rank) << (5 * other))
            for graft in grafts:
                neighbor = promoted + ((parent[graft] - parent[rank]) << (5 * rank))
                neighbor += (rank - parent[graft]) << (5 * graft)
                yield neighbor, rank


def orbit_key(code, swaps):
    for a, b in swaps:
        first, second = (code >> a) & 31, (code >> b) & 31
        if first > second:
            code += ((first - second) << b) - ((first - second) << a)
    return code


def reverse_ball(source_parent, target, n, root, swaps, depth_limit):
    target = orbit_key(target, swaps)
    seen = {target: root - 1}
    layer = seen.copy()
    sizes = [1]
    for _ in range(depth_limit):
        following = {}
        for code, last in layer.items():
            parent = parent_array(code, root)
            low = n
            for i in range(root - 1, n, -1):
                if parent[i] != source_parent[i]:
                    low = i
                    break
            for neighbor, rank in moves(code, parent, low, last):
                key = orbit_key(neighbor, swaps)
                if rank > seen.get(key, -1):
                    seen[key] = rank
                    following[key] = rank
        layer = following
        sizes.append(len(seen))
    return seen, sizes


def first_intersection(source, target_clusters, reverse, n, root, swaps, depth_limit):
    if source in reverse:
        return 0, [1]
    seen = {source: n}
    layer = seen.copy()
    sizes = [1]
    for depth in range(1, depth_limit + 1):
        following = {}
        for code, last in layer.items():
            parent = parent_array(code, root)
            clusters = [1 << v for v in range(n)] + [0] * (root - n + 1)
            for v, p in enumerate(parent):
                clusters[p] |= clusters[v]
            high = n
            while high < root - 1 and clusters[high] == target_clusters[high - n]:
                high += 1
            for neighbor, rank in moves(code, parent, last, high):
                previous = seen.get(neighbor)
                if previous is None and orbit_key(neighbor, swaps) in reverse:
                    return depth, sizes
                if previous is None or rank < previous:
                    seen[neighbor] = rank
                    following[neighbor] = rank
        layer = following
        sizes.append(len(seen))
    return None, sizes


def check(source, target, forward_depth, reverse_depth):
    n = len(source) + 1
    root = 2 * n - 2
    source_code, target_code = encode(source), encode(target)
    source_parent = parent_array(source_code, root)
    swaps = [(5 * a, 5 * b) for a in range(n) for b in range(a + 1, n)
             if source_parent[a] == source_parent[b]]
    reverse, reverse_sizes = reverse_ball(source_parent, target_code, n, root, swaps, reverse_depth)
    meeting, forward_sizes = first_intersection(source_code, target, reverse, n, root, swaps,
                                               forward_depth)
    return meeting, forward_sizes, reverse_sizes


def rerankings(clusters, budget):
    seen = {clusters}
    queue = deque([(clusters, 0)])
    while queue:
        order, cost = queue.popleft()
        yield order, cost
        if cost == budget:
            continue
        for i in range(len(order) - 2):
            a, b = order[i:i + 2]
            if a & b:
                continue
            neighbor = (*order[:i], b, a, *order[i + 2:])
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, cost + 1))


def confirm_hspr_fourteen(source, target):
    print('source (ranked hexadecimal clusters):', ' '.join(f'{mask:03x}' for mask in source))
    print('target (ranked hexadecimal clusters):', ' '.join(f'{mask:03x}' for mask in target))
    meeting, forward, reverse = check(source, target, 7, 7)
    if meeting != 7:
        raise AssertionError(f'expected first intersection at forward depth 7, got {meeting}')
    print('forward cumulative states before meeting:', forward)
    print('reverse cumulative quotient states:', reverse)


def verify_eleven_leaf_witnesses():
    confirm_hspr_fourteen(ORIGINAL_SOURCE, ORIGINAL_TARGET)
    confirm_hspr_fourteen(SOURCE, TARGET)
    checked = Counter({0: 1})
    for candidate, swap_cost in rerankings(TARGET, 13):
        if swap_cost == 0:
            continue
        budget = 13 - swap_cost
        split = budget // 2
        meeting, _, _ = check(SOURCE, candidate, split, budget - split)
        if meeting is not None:
            raise AssertionError(f'RSPR route within 13 via {candidate} at swap cost {swap_cost}')
        checked[swap_cost] += 1
    print('number of target rankings checked by swap distance:', sorted(checked.items()))



# Additional witnesses from woud420, PR #296 at bb4bcca5fe25285dcc56ab9827eaf036ff83e9aa.
# Cluster masks in increasing rank order, with bit j for leaf j.
S14 = (0x0003, 0x000C, 0x0030, 0x00C0, 0x0300, 0x0C00, 0x1030,
       0x0303, 0x2C00, 0x03C3, 0x03CF, 0x2FCF, 0x3FFF)
T14 = (0x00C0, 0x0C00, 0x1004, 0x1014, 0x0003, 0x2100, 0x0C08,
       0x10D4, 0x0203, 0x0C28, 0x2303, 0x1CFC, 0x3FFF)
S15 = (0x0003, 0x000C, 0x0030, 0x00C0, 0x0300, 0x0C00, 0x1030,
       0x20C0, 0x0C0C, 0x1033, 0x0F0C, 0x60C0, 0x70F3, 0x7FFF)
T15 = (0x0C00, 0x0300, 0x5000, 0x7000, 0x7040, 0x000C, 0x0003,
       0x0030, 0x7340, 0x734C, 0x00B0, 0x734F, 0x0CB0, 0x7FFF)

# The 14-leaf path runs S14 to T14. The 15-leaf path runs T15 to S15.
SWAPS14 = (17, 19, 22)
PATH14 = ((14, 0, 6), (14, 1, 0), (14, 6, 7), (14, 0, 6),
          (15, 2, 10), (15, 3, 11), (16, 4, 13), (16, 5, 12),
          (16, 13, 2), (17, 9, 4), (17, 8, 16), (21, 9, 17),
          (24, 21, 19))
SWAPS15 = (21, 22, 25)
PATH15 = ((15, 10, 0), (15, 11, 1), (16, 8, 2), (16, 9, 3),
          (17, 14, 4), (17, 12, 5), (18, 13, 7), (18, 14, 6),
          (19, 13, 8), (19, 18, 9), (20, 19, 15), (20, 16, 10),
          (20, 15, 11), (24, 19, 21), (24, 22, 15))

# Auxiliary internal orders reduce the number of feedback-arc tests.
ORDERS14 = (
    (14, 17, 23, 16, 20, 15, 26, 24, 19, 22, 18, 25, 21),
    (14, 15, 24, 19, 22, 18, 25, 21, 17, 23, 16, 20, 26),
    (14, 17, 16, 23, 15, 20, 26, 24, 19, 22, 18, 25, 21),
    (14, 16, 20, 15, 26, 24, 19, 22, 18, 25, 21, 23, 17),
    (14, 15, 24, 19, 22, 17, 18, 25, 21, 23, 16, 20, 26),
    (14, 17, 23, 16, 20, 15, 18, 26, 24, 19, 22, 25, 21),
    (14, 17, 23, 16, 15, 19, 20, 26, 24, 22, 18, 25, 21),
    (14, 17, 20, 23, 16, 15, 21, 26, 24, 19, 22, 18, 25),
)
ORDERS15 = (
    (15, 21, 26, 17, 22, 18, 28, 25, 19, 16, 23, 20, 27, 24),
    (15, 21, 26, 17, 22, 18, 28, 25, 19, 23, 16, 20, 27, 24),
    (15, 21, 17, 26, 16, 22, 18, 28, 25, 19, 23, 20, 27, 24),
    (15, 16, 19, 23, 27, 24, 21, 26, 17, 22, 18, 20, 28, 25),
    (15, 16, 20, 21, 26, 17, 22, 18, 28, 25, 19, 23, 27, 24),
    (15, 17, 21, 22, 18, 25, 19, 16, 23, 20, 27, 24, 26, 28),
    (15, 21, 26, 17, 18, 23, 28, 25, 19, 16, 20, 22, 27, 24),
    (15, 21, 25, 27, 26, 17, 22, 18, 19, 16, 23, 20, 24, 28),
)


def parents(masks):
    n = len(masks) + 1
    active = {1 << x: x for x in range(n)}
    p = bytearray(2 * n - 2)
    for r, mask in enumerate(masks, n):
        a, b = [m for m in active if m & mask]
        assert a | b == mask
        p[active.pop(a)] = r
        p[active.pop(b)] = r
        active[mask] = r
    assert active == {(1 << n) - 1: len(p)}
    assert all(x < p[x] <= len(p) for x in range(len(p)))
    return bytes(p)


def swap_tables(n):
    tables = {}
    for r in range(n, 2 * n - 3):
        table = bytearray(range(256))
        table[r], table[r + 1] = r + 1, r
        tables[r] = bytes(table)
    return tables


def ranked_swap(p, r, table):
    assert p[r] != r + 1
    renamed = p.translate(table)
    return renamed[:r] + renamed[r + 1:r + 2] + renamed[r:r + 1] + renamed[r + 2:]


def hspr(p, r, x, y):
    assert 0 <= x < r and 0 <= y < r and p[x] == r < p[y]
    out = bytearray(p)
    out[x], out[r], out[y] = p[r], p[y], r
    return bytes(out)


def check_path(p, q, swaps, path, tables):
    n = len(p) // 2 + 1
    for r in swaps:
        p = ranked_swap(p, r, tables[r])
    for r, x, y in path:
        assert n <= r < len(p)
        p = hspr(p, r, x, y)
    assert p == q


def ranked_starts(p, cap, tables):
    layers = [[p]]
    visited = {p}
    for _ in range(cap):
        layer = []
        for u in layers[-1]:
            for r, table in tables.items():
                if u[r] == r + 1:
                    continue
                v = ranked_swap(u, r, table)
                if v not in visited:
                    visited.add(v)
                    layer.append(v)
        layers.append(layer)
    return layers


def fixed_gap(r, p, q, z):
    score = 0
    for x in range(r):
        score += z[q[x]] < z[p[x]]
    for x in range(r, len(p)):
        score += (z[x] < z[p[x]]) - (z[x] < z[q[x]])
    return score


def directed_cycle(adj):
    color = [0] * len(adj)
    parent = [-1] * len(adj)

    def visit(a):
        color[a] = 1
        row = adj[a]
        while row:
            bit = row & -row
            row ^= bit
            b = bit.bit_length() - 1
            if color[b] == 1:
                cycle = [(a, b)]
                while a != b:
                    cycle.append((parent[a], a))
                    a = parent[a]
                return cycle
            if color[b] == 0:
                parent[b] = a
                cycle = visit(b)
                if cycle:
                    return cycle
        color[a] = 2
        return None

    for a in range(len(adj)):
        if color[a] == 0:
            cycle = visit(a)
            if cycle:
                return cycle
    return None


def exceeds_budget(r, p, q, remaining):
    """Whether some linear order gives an ascent gap above remaining."""
    m = len(p) - r + 1
    w = [[0] * m for _ in range(m)]
    for x, (a, b) in enumerate(zip(p, q)):
        if a == b:
            continue
        assert min(a, b) >= r
        if x < r:
            w[b - r][a - r] += 1
        else:
            w[x - r][a - r] += 1
            w[x - r][b - r] -= 1

    ideal = 0
    adj = [0] * m
    penalty = [[0] * m for _ in range(m)]
    for a in range(m):
        for b in range(a + 1, m):
            forward, backward = w[a][b], w[b][a]
            ideal += max(forward, backward)
            if forward > backward:
                adj[a] |= 1 << b
                penalty[a][b] = forward - backward
            elif backward > forward:
                adj[b] |= 1 << a
                penalty[b][a] = backward - forward
    allowance = ideal - remaining - 1
    if allowance < 0:
        return False

    def affordable(left):
        cycle = directed_cycle(adj)
        if cycle is None:
            return True
        if left == 0:
            return False
        for a, b in cycle:
            cost = penalty[a][b]
            if cost > left:
                continue
            adj[a] ^= 1 << b
            found = affordable(left - cost)
            adj[a] ^= 1 << b
            if found:
                return True
        return False

    return affordable(allowance)


def canonical(r, p, q):
    # Earlier merges agree. Only active roots have parents at or above r.
    active = sorted(32 * p[x] + q[x] for x in range(r) if p[x] >= r)
    return ''.join(map(chr, (*p[r:], *active)))


def exclude(p, q, cap, orders, tables):
    n = len(p) // 2 + 1
    positions = []
    for order in orders:
        assert sorted(order) == list(range(n, len(p) + 1))
        z = [0] * (len(p) + 1)
        for i, x in enumerate(order):
            z[x] = i
        positions.append(tuple(z))

    pending = ranked_starts(p, cap, tables)
    starts = sum(map(len, pending))
    digest = hashlib.sha256()
    counts = []
    for r in range(n, len(p)):
        seen = set()
        next_rank = [[] for _ in pending]
        retained = 0
        targets = tuple(x for x in range(r) if q[x] == r)
        for cost, bucket in enumerate(pending):
            remaining = cap - cost
            for u in bucket:
                key = canonical(r, u, q)
                if key in seen:
                    continue
                seen.add(key)
                if any(fixed_gap(r, u, q, z) > remaining for z in positions):
                    continue
                if exceeds_budget(r, u, q, remaining):
                    continue
                assert u != q, 'A path within the exclusion budget was reached'
                retained += 1
                line = json.dumps([r, cost, key], ensure_ascii=False, separators=(',', ':'))
                digest.update((line + '\n').encode())
                children = tuple(x for x in range(r) if u[x] == r)
                if children == targets:
                    next_rank[cost].append(u)
                if remaining:
                    grafts = [x for x in range(r) if u[x] > r]
                    for x in children:
                        for y in grafts:
                            pending[cost + 1].append(hspr(u, r, x, y))
            pending[cost] = []
        counts.append(retained)
        print(f'{n} leaves, rank {r - n + 1}: {len(seen)} tested, {retained} retained', flush=True)
        if not retained:
            break
        pending = next_rank
    else:
        raise AssertionError('The exclusion should finish before the root')
    return starts, counts, digest.hexdigest()


def verify(source, target, swaps, path, orders, expected, reference):
    p, q = parents(source), parents(target)
    tables = swap_tables(len(source) + 1)
    check_path(p, q, swaps, path, tables)
    distance = len(swaps) + len(path)
    assert distance == expected
    record = exclude(p, q, distance - 1, orders, tables)
    print(f'{len(source) + 1} leaves: {record}', flush=True)
    assert record == reference
    return distance


def verify_extensions():
    source = tuple(29 - v for v in parents(S15))
    target = tuple(29 - v for v in parents(T15))

    def search(x_tree, y_tree):
        # A joint leaf record is 16*source_parent + target_parent.
        # All lower-rank contractions keep higher internal parents fixed.
        def choices(records, rank, h, k):
            free, left, right = [], [], []
            for record in records:
                x, y = divmod(record, 16)
                if x == y == rank:
                    continue
                if x == rank:
                    left.append(y)
                elif y == rank:
                    right.append(x)
                else:
                    free.append(record)
            assert len(left) == len(right) <= 2
            if not left:
                yield 0, free + [16*h + k]
            elif len(left) == 1:
                a, b = left[0], right[0]
                yield 1, free + [16*h + a, 16*b + k]
                yield 2, free + [16*h + k, 16*b + a]
            else:
                for a, c in permutations(left):
                    for b, d in permutations(right):
                        yield 2, free + [16*h + a, 16*b + c, 16*d + k]

        @lru_cache(maxsize=40000)
        def short(records, budget):
            rank = len(records) - 1
            if rank == 1:
                return True
            if budget < 0:
                return False
            h, k = x_tree[29 - rank], y_tree[29 - rank]
            return any(cost <= budget and short(bytes(sorted(rest)), budget-cost)
                       for cost, rest in choices(records, rank, h, k))

        def extension(records, h, k):
            return any(short(bytes(sorted(rest)), 23-cost)
                       for cost, rest in choices(records, 15, h, k))
        return extension

    forward = search(source, target)
    reverse = search(target, source)
    checked = 0
    for i, j, k in permutations(range(15), 3):
        records = [16*(15 if x == i else source[x]) +
                   (15 if x in (j, k) else target[x]) for x in range(15)]
        records.append(16*15 + target[j])
        h, parent_k = source[i], target[k]
        if not forward(records, h, parent_k):
            transposed = [16*(v % 16) + v//16 for v in records]
            assert reverse(transposed, parent_k, h)
        checked += 1
    assert checked == 2730
    print("HSPR distance at most 23 for all", checked, "ordered extensions of the 15-leaf pair")


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    verify_eleven_leaf_witnesses()
    verify(S14, T14, SWAPS14, PATH14, ORDERS14, 16, (
        70424, [134, 41, 45, 15, 5, 0],
        'a083fe2fea844a68dd2e04342b47f543c83f78e68af4cc508fc5645fde503ef2'))
    verify(T15, S15, SWAPS15, PATH15, ORDERS15, 18, (
        158383, [2673, 539, 249, 457, 59, 12, 2, 2, 0],
        '14a2c9066eff7968fc947d1275c40e5b4f5883cba5ae280e61e15fd744a14633'))
    verify_extensions()
    print(json.dumps({'interval': ['14', '14']}))


if __name__ == '__main__':
    main()
