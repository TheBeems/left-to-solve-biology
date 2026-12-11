"""Exact crossing number of an explicit tanglegram on 1024 leaves.

Both trees are perfect binary trees. Leaves are numbered from left to right
before any flips. A matching maps left leaf i to right leaf matching[i].
"""

import json
from collections import Counter, deque
from itertools import product
from math import comb


# Matching from jeremyfo-1/run.py, PR #16 in lefttosolve-bio/left-to-solve-biology,
# commit 6bc3677aa53416550fe78c1a63c37fd4393ae30c.
BASE_MATCHING = (
    30, 6, 11, 19, 12, 23, 3, 24, 28, 5, 20, 15, 8, 17, 1, 27,
    14, 25, 7, 18, 21, 2, 9, 29, 4, 16, 13, 26, 0, 22, 10, 31,
)


def signed_lca_graph(matching):
    """Sum +1 for agreement and -1 for disagreement at each LCA pair."""
    n = len(matching)
    assert n > 0 and n & (n - 1) == 0
    assert sorted(matching) == list(range(n))

    # In heap numbering, i+n is leaf i; the ancestors of a leaf are obtained
    # by shifting right. The highest differing bit identifies the first split.
    shifts = [difference.bit_length() for difference in range(n)]
    left_rows = [{} for _ in range(n)]
    pair_count = 0
    for i, right_i in enumerate(matching):
        for j in range(i + 1, n):
            right_j = matching[j]
            left_lca = (n + i) >> shifts[i ^ j]
            right_lca = (n + right_i) >> shifts[right_i ^ right_j]
            agreement = 1 if right_i < right_j else -1
            row = left_rows[left_lca]
            row[right_lca] = row.get(right_lca, 0) + agreement
            pair_count += 1
    assert pair_count == comb(n, 2)

    # Vertex labels on the right are offset by n. A zero coefficient contributes
    # zero for every choice of flips and can be discarded after summing all pairs.
    graph = [{} for _ in range(2 * n)]
    for left, row in enumerate(left_rows):
        for right_lca, weight in row.items():
            if weight:
                right = n + right_lca
                graph[left][right] = weight
                graph[right][left] = weight
    return graph, pair_count


def peel_leaves(graph):
    """Eliminate a one-neighbor vertex by choosing its sign to earn |weight|."""
    leaves = deque(vertex for vertex, row in enumerate(graph) if len(row) == 1)
    removed = []
    while leaves:
        leaf = leaves.popleft()
        if len(graph[leaf]) == 1:
            neighbor, weight = graph[leaf].popitem()
            del graph[neighbor][leaf]
            removed.append((leaf, neighbor, weight))
            if len(graph[neighbor]) == 1:
                leaves.append(neighbor)
    return removed


def connected_components(graph):
    seen = set()
    for root, row in enumerate(graph):
        if not row or root in seen:
            continue
        component = [root]
        seen.add(root)
        for vertex in component:
            for neighbor in graph[vertex]:
                if neighbor not in seen:
                    component.append(neighbor)
                    seen.add(neighbor)
        yield sorted(component)


def optimize_component(graph, fixed, free, flips):
    """For each assignment of one side, maximize each free vertex separately."""
    columns = Counter()
    for vertex in free:
        vector = tuple(graph[vertex].get(neighbor, 0) for neighbor in fixed)
        # A column and its negation have the same absolute dot product.
        if next(weight for weight in vector if weight) < 0:
            vector = tuple(-weight for weight in vector)
        columns[vector] += 1

    best = -1
    # Simultaneously negating all signs preserves every edge product, so the
    # first sign on the enumerated side can be fixed to +1.
    for rest in product((1, -1), repeat=len(fixed) - 1):
        signs = (1,) + rest
        agreement = sum(
            count * abs(sum(weight * sign for weight, sign in zip(vector, signs)))
            for vector, count in columns.items()
        )
        if agreement > best:
            best, best_signs = agreement, signs

    for vertex, sign in zip(fixed, best_signs):
        flips[vertex] = sign
    for vertex in free:
        field = sum(weight * flips[neighbor] for neighbor, weight in graph[vertex].items())
        flips[vertex] = 1 if field >= 0 else -1
    return best, len(columns)


def leaf_order(n, flips, offset, vertex=1):
    if vertex >= n:
        return [vertex - n]
    first, second = 2 * vertex, 2 * vertex + 1
    if flips[offset + vertex] == -1:
        first, second = second, first
    return leaf_order(n, flips, offset, first) + leaf_order(n, flips, offset, second)


def literal_crossings(matching, left_order, right_order):
    position = {leaf: index for index, leaf in enumerate(right_order)}
    partners = [position[matching[leaf]] for leaf in left_order]
    return sum(a > partners[j] for i, a in enumerate(partners) for j in range(i + 1, len(partners)))


def crossing_number(matching):
    n = len(matching)
    graph, pair_count = signed_lca_graph(matching)
    removed = peel_leaves(graph)
    agreement = sum(abs(weight) for _, _, weight in removed)
    flips = [1] * (2 * n)
    report = []
    for component in connected_components(graph):
        left = [vertex for vertex in component if vertex < n]
        right = [vertex for vertex in component if vertex >= n]
        fixed, free = (left, right) if len(left) <= len(right) else (right, left)
        contribution, columns = optimize_component(graph, fixed, free, flips)
        agreement += contribution
        report.append({"enumerated": len(fixed), "free": len(free), "columns": columns})

    for leaf, neighbor, weight in reversed(removed):
        flips[leaf] = flips[neighbor] if weight > 0 else -flips[neighbor]

    # The crossing status of a pair changes only at either of its two LCAs,
    # so the score of any layout is the weighted sum of the flip products.
    assert 0 <= agreement <= pair_count and (pair_count - agreement) % 2 == 0
    optimum = (pair_count - agreement) // 2
    left_order = leaf_order(n, flips, 0)
    right_order = leaf_order(n, flips, n)
    assert literal_crossings(matching, left_order, right_order) == optimum
    return optimum, {"pairs": pair_count, "agreement": agreement,
                     "peeled_edges": len(removed), "components": report}


def perfect_newick(first, n):
    if n == 1:
        return str(first)
    half = n // 2
    return f"({perfect_newick(first, half)},{perfect_newick(first + half, half)})"


def main():
    assert crossing_number((0,))[0] == 0
    assert crossing_number((1, 0))[0] == 0
    assert crossing_number((0, 2, 1, 3))[0] == 1
    assert crossing_number((2, 4, 0, 6, 1, 5, 3, 7))[0] == 9
    assert crossing_number(BASE_MATCHING)[0] == 220

    m = len(BASE_MATCHING)
    matching = [m * BASE_MATCHING[b] + BASE_MATCHING[a] for a in range(m) for b in range(m)]
    optimum, report = crossing_number(matching)
    print(json.dumps({"n": len(matching), "crt": optimum, **report}, separators=(",", ":")))
    newick = perfect_newick(0, len(matching)) + ";"
    print("L =", newick)
    print("R =", newick)
    print("matching =", json.dumps(matching, separators=(",", ":")))
    print(json.dumps({"interval": [str(optimum), str(optimum)]}, separators=(",", ":")))


if __name__ == "__main__":
    main()
