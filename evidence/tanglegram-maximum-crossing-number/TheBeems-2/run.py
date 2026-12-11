"""Exact crossing count for an explicitly specified rooted binary tanglegram."""

import json
from itertools import combinations


LEFT = (
    ((((0, 1), 2), ((3, 4), (5, 6))), (((7, 8), (9, 10)), ((11, 12), (13, 14)))),
    ((((15, 16), (17, 18)), ((19, 20), (21, 22))), (((23, 24), (25, 26)), ((27, 28), (29, 30)))),
)
RIGHT = (
    (((15, (7, 23)), ((1, 27), (11, 19))), (((3, 17), (13, 29)), ((5, 25), (9, 21)))),
    ((((0, 22), (8, 30)), ((6, 24), (14, 16))), (((2, 20), (12, 26)), ((4, 28), (10, 18)))),
)
MATCHING = dict(enumerate((0, 7, 2, 3, 4, 5, 6, 1, *range(8, 31))))


def index_tree(tree):
    """Use each vertex's path from the root as its index and record pair LCAs."""
    ancestors = {}
    cherries = set()

    def visit(node, path):
        if isinstance(node, int):
            return (node,)
        first, second = node
        if isinstance(first, int) and isinstance(second, int):
            cherries.add(path)
        left = visit(first, path + (0,))
        right = visit(second, path + (1,))
        for i in left:
            for j in right:
                ancestors[i, j] = path
        return left + right

    leaves = visit(tree, ())
    assert len(set(leaves)) == len(leaves)
    assert len(ancestors) == len(leaves) * (len(leaves) - 1) // 2
    return leaves, ancestors, cherries


def signed_matrix(left, right, matching):
    leaves_l, lca_l, cherries_l = left
    leaves_r, lca_r, cherries_r = right
    assert len(leaves_l) == len(leaves_r)
    assert set(matching) == set(leaves_l)
    assert set(matching.values()) == set(leaves_r)
    rows = sorted(set(lca_l.values()) - cherries_l)
    cols = sorted(set(lca_r.values()) - cherries_r)
    row_index = {path: i for i, path in enumerate(rows)}
    col_index = {path: j for j, path in enumerate(cols)}
    weights = [[0] * len(cols) for _ in rows]
    omitted = []
    retained = 0
    for (i, j), row in lca_l.items():
        a = matching[i]
        b = matching[j]
        base = (a, b) not in lca_r
        col = lca_r[b, a] if base else lca_r[a, b]
        if row in cherries_l or col in cherries_r:
            omitted.append((row, col, base))
        else:
            retained += 1
            weights[row_index[row]][col_index[col]] += -1 if base else 1
    return rows, cols, weights, retained, omitted


def best_score(weights, reject_at=None):
    """Maximise the sum of absolute column scores, enumerating rows in Gray order."""
    if not weights:
        return 0, 0, 1
    scores = list(map(sum, zip(*weights)))
    changes = [tuple((j, 2 * w) for j, w in enumerate(row) if w) for row in weights[1:]]
    score = sum(map(abs, scores))
    maximum = score
    best_mask = 0
    mask = 0
    evaluated = 1
    if reject_at is not None and maximum >= reject_at:
        return maximum, best_mask, evaluated
    for step in range(1, 1 << len(changes)):
        bit = step & -step
        sign = 1 if mask & bit else -1
        mask ^= bit
        for column, change in changes[bit.bit_length() - 1]:
            old = scores[column]
            new = old + sign * change
            scores[column] = new
            score += abs(new) - abs(old)
        evaluated += 1
        if score > maximum:
            maximum = score
            best_mask = mask
            if reject_at is not None and maximum >= reject_at:
                break
    return maximum, best_mask, evaluated


def minimum(left, right, matching, incumbent=None):
    """Return the exact value, or None when an observed layout rules out improvement."""
    rows, cols, weights, retained, omitted = signed_matrix(left, right, matching)
    reject_at = None if incumbent is None else retained - 2 * incumbent
    score, mask, evaluated = best_score(weights, reject_at)
    if reject_at is not None and score >= reject_at:
        return None
    assert evaluated == 1 << max(0, len(rows) - 1)
    assert (retained - score) % 2 == 0
    crossing_count = (retained - score) // 2
    return crossing_count, (rows, cols, weights, omitted, mask, retained, score, evaluated)


def order(tree, flips, path=()):
    if isinstance(tree, int):
        return (tree,)
    left = order(tree[0], flips, path + (0,))
    right = order(tree[1], flips, path + (1,))
    return right + left if flips[path] else left + right


def layout(l_tree, r_tree, matching, result):
    value, (rows, cols, weights, omitted, mask, retained, score, evaluated) = result
    flips_l = {row: int(i > 0 and bool(mask & (1 << (i - 1)))) for i, row in enumerate(rows)}
    flips_r = {
        col: int(sum(-w if flips_l[row] else w for row, w in zip(rows, column)) < 0)
        for col, column in zip(cols, zip(*weights))
    }
    for row, col, base in omitted:
        if row not in flips_l:
            flips_l[row] = flips_r.get(col, 0) ^ base
            flips_r.setdefault(col, 0)
        else:
            flips_r[col] = flips_l[row] ^ base
    left_order = order(l_tree, flips_l)
    right_order = order(r_tree, flips_r)
    right_position = {leaf: i for i, leaf in enumerate(right_order)}
    matched_positions = [right_position[matching[leaf]] for leaf in left_order]
    count = sum(i > j for i, j in combinations(matched_positions, 2))
    assert count == value
    return left_order, right_order


def newick(tree):
    if isinstance(tree, int):
        return str(tree)
    return f"({newick(tree[0])},{newick(tree[1])})"


def main():
    result = minimum(index_tree(LEFT), index_tree(RIGHT), MATCHING)
    value, (_, _, _, _, _, retained, score, evaluated) = result
    left_order, right_order = layout(LEFT, RIGHT, MATCHING, result)
    assert value == 196
    print(json.dumps({
        "n": 31,
        "L": newick(LEFT) + ";",
        "R": newick(RIGHT) + ";",
        "matching": sorted(MATCHING.items()),
        "minimizing_left_order": left_order,
        "minimizing_right_order": right_order,
        "retained_pairs": retained,
        "max_agreements_minus_crossings_on_retained_pairs": score,
        "layouts_enumerated": evaluated,
    }))
    print(json.dumps({"interval": [str(value), str(value)]}))


if __name__ == "__main__":
    main()
