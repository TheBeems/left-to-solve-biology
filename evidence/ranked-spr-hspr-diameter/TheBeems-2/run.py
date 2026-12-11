"""Exact eleven-leaf HSPR and RSPR pair distance, using Theorems 8 and 10."""

from collections import Counter, deque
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


def main():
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
    print(json.dumps({'interval': ['14', '14']}))


if __name__ == '__main__':
    main()
