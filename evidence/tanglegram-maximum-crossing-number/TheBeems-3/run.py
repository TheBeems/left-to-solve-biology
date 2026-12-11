"""Exact tanglegram crossing results at 14, 18 and 63 leaves.

The shape screens extend work by t-choudhury in LTS PRs #129 and #130
(CC BY-SA 4.0). The small witnesses are from theopavlove (#15) and
chambersmason (#95). See README.md for the derivations and sources.
"""

from collections import defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
from math import comb, gcd, inf
import gc
import json


def verify_fourteen():
    N = 14
    AGREEMENT_CUTOFF = 21
    SCALE = 1 << N
    CUTOFF = AGREEMENT_CUTOFF * SCALE
    INFINITY = 1 << 60
    W = [
        SCALE * k * comb(2 * (k // 2), k // 2) // (1 << (2 * (k // 2)))
        for k in range(N + 1)
    ]


    def rooted_shapes():
        """Unordered full binary shapes, with canonical child order."""
        shapes = [{}, {"x": 0}]
        for leaves in range(2, N + 1):
            current = {}
            for r in range(1, leaves // 2 + 1):
                b = leaves - r
                pairs = (
                    combinations_with_replacement(shapes[r], 2)
                    if r == b else product(shapes[r], shapes[b])
                )
                for left, right in pairs:
                    text = "(" + left + right + ")"
                    current[text] = shapes[r][left] + shapes[b][right] + W[leaves - gcd(r, b)]
            shapes.append(current)
        return shapes[N]


    @cache
    def parse(text):
        if text in ("x", "h"):
            return text
        depth = 0
        for i, character in enumerate(text[1:], 1):
            depth += (character == "(") - (character == ")")
            if depth == 0:
                return parse(text[1:i + 1]), parse(text[i + 1:-1])
        raise ValueError(text)


    @cache
    def shape(tree):
        if isinstance(tree, str):
            return tree
        return "(" + "".join(sorted(map(shape, tree))) + ")"


    @cache
    def variants(tree, count):
        """Choose exactly count light cherries and replace them by heavy leaves."""
        if count == 0:
            return frozenset({parse(shape(tree))})
        if tree == "x":
            return frozenset()
        left, right = tree
        if left == right == "x":
            return frozenset({"h"}) if count == 1 else frozenset()
        return frozenset(
            parse(shape((a, b)))
            for i in range(count + 1)
            for a in variants(left, i)
            for b in variants(right, count - i)
        )


    @cache
    def profile(tree):
        """Return light count, heavy count, light cherry count and other splits."""
        if tree == "x":
            return 1, 0, 0, ()
        if tree == "h":
            return 0, 1, 0, ()
        left, right = tree
        al, ah, ac, sa = profile(left)
        bl, bh, bc, sb = profile(right)
        if left == right == "x":
            return 2, 0, 1, ()
        return al + bl, ah + bh, ac + bc, sa + sb + ((al, ah, bl, bh),)


    def combine(dp, fees, count):
        """Minimise total fee over choices whose counts sum to the target."""
        return [
            min(dp[i - j] + fees[j] for j in range(min(i, len(fees) - 1) + 1))
            for i in range(count + 1)
        ]


    @cache
    def basic(tree, opposite_exclusive):
        _, common, exclusive, splits = profile(tree)
        dp = [0] + [INFINITY] * opposite_exclusive
        for rl, rh, bl, bh in splits:
            r, b = rl + 2 * rh, bl + 2 * bh
            mass = r + b - gcd(r, b)
            divisor = 2 ** (int(rl == 0) + int(bl == 0))
            fees = [
                z * SCALE + divisor * W[(mass - z + divisor - 1) // divisor]
                for z in range(min(rl, bl) + 1)
            ]
            dp = combine(dp, fees, opposite_exclusive)
        return (common + exclusive) * SCALE + dp[opposite_exclusive]


    @cache
    def states(tree, rl, rh, bl, bh):
        """Possible (noncherry magnitudes, crossing light cherry count) profiles."""
        if (rl, rh) > (bl, bh):
            return states(tree, bl, bh, rl, rh)
        light, heavy, _, _ = profile(tree)
        if rl + bl > light or rh + bh > heavy:
            return frozenset()
        if rl == rh == 0:
            return frozenset({((), 0)})
        if tree == ("x", "x"):
            assert rl == bl == 1 and rh == bh == 0
            return frozenset({((), 1)})
        left, right = tree
        al, ah, _, _ = profile(left)
        ql, qh, _, _ = profile(right)
        r, b = rl + 2 * rh, bl + 2 * bh
        output = set()
        for arl in range(max(0, rl - ql), min(rl, al) + 1):
            for arh in range(max(0, rh - qh), min(rh, ah) + 1):
                for abl in range(max(0, rl + bl - ql - arl), min(bl, al - arl) + 1):
                    for abh in range(max(0, rh + bh - qh - arh), min(bh, ah - arh) + 1):
                        magnitude = abs((arl + 2 * arh) * b - (abl + 2 * abh) * r)
                        extra = (magnitude,) if magnitude else ()
                        for a, i in states(left, arl, arh, abl, abh):
                            for c, j in states(right, rl - arl, rh - arh, bl - abl, bh - abh):
                                output.add((tuple(sorted(a + c + extra)), i + j))
        return frozenset(output)


    @cache
    def mean(magnitudes):
        distribution = {0: 1}
        for coefficient in magnitudes:
            updated = defaultdict(int)
            for value, multiplicity in distribution.items():
                updated[value - coefficient] += multiplicity
                updated[value + coefficient] += multiplicity
            distribution = updated
        total = sum(abs(value) * count for value, count in distribution.items())
        return total << (N - len(magnitudes))


    @cache
    def column(tree, rl, rh, bl, bh):
        fees = [INFINITY] * (N // 2 + 1)
        for magnitudes, units in states(tree, rl, rh, bl, bh):
            fees[units] = min(fees[units], units * SCALE + mean(magnitudes))
        return fees


    @cache
    def exact(tree, opposite):
        _, common, exclusive, splits = profile(tree)
        _, _, opposite_exclusive, _ = profile(opposite)
        dp = [0] + [INFINITY] * opposite_exclusive
        for split in splits:
            dp = combine(dp, column(opposite, *split), opposite_exclusive)
        return (common + exclusive) * SCALE + dp[opposite_exclusive]


    def screen(ordinary_shapes, common):
        groups = defaultdict(list)
        for ordinary in ordinary_shapes:
            tree = parse(ordinary)
            exclusive = profile(tree)[2] - common
            if exclusive >= 0:
                groups[exclusive].append(tuple(variants(tree, common)))
        ordinary_pairs = 0
        coloured_pairs = set()
        surviving = []
        for left_count, left_group in sorted(groups.items()):
            for right_count, right_group in sorted(groups.items()):
                if left_count > right_count:
                    continue
                left_options = [
                    allowed for group in left_group
                    if (allowed := [t for t in group if basic(t, right_count) <= CUTOFF])
                ]
                right_options = [
                    allowed for group in right_group
                    if (allowed := [t for t in group if basic(t, left_count) <= CUTOFF])
                ]
                for i, left_variants in enumerate(left_options):
                    for right_variants in right_options[i if left_count == right_count else 0:]:
                        ordinary_pairs += 1
                        for left, right in product(left_variants, right_variants):
                            key = tuple(sorted((shape(left), shape(right))))
                            if key in coloured_pairs:
                                continue
                            coloured_pairs.add(key)
                            if exact(left, right) <= CUTOFF and exact(right, left) <= CUTOFF:
                                surviving.append(key)
        digest = sha256("".join(f"{a} {b}\n" for a, b in sorted(coloured_pairs)).encode()).hexdigest()
        return ordinary_pairs, len(coloured_pairs), len(surviving), digest


    def orders(tree):
        if isinstance(tree, int):
            return [(tree,)]
        return [result for left, right in product(*map(orders, tree))
                for result in (left + right, right + left)]


    def witness_minimum(left, right, n):
        pairs = list(combinations(range(n), 2))
        right_orders = orders(right)
        left_orders = [a + b for a, b in product(*map(orders, left))]
        assert len(right_orders) == 1 << (n - 1)
        assert len(left_orders) == 1 << (n - 2)

        def inversions(order):
            positions = [0] * n
            for i, leaf in enumerate(order):
                positions[leaf] = i
            return sum(1 << i for i, (a, b) in enumerate(pairs) if positions[a] > positions[b])

        right_masks = list(map(inversions, right_orders))
        best = len(pairs) + 1
        attaining = None
        for left_order in left_orders:
            left_mask = inversions(left_order)
            for j, right_mask in enumerate(right_masks):
                value = (left_mask ^ right_mask).bit_count()
                if value < best:
                    best = value
                    attaining = left_order, right_orders[j]
        return best, attaining


    def run_checks():
        shapes = rooted_shapes()
        ordinary = [s for s, value in shapes.items() if value <= CUTOFF]
        assert (len(shapes), len(ordinary)) == (2179, 1597)
        expected = [
            (39003, 39003, 0), (28714, 161568, 0), (12711, 117016, 0), (2904, 18841, 0),
            (195, 393, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0),
        ]
        for common, counts in enumerate(expected):
            row = screen(ordinary, common)
            assert row[:3] == counts, (common, row)
            print("common cherries, ordinary pairs, coloured pairs, survivors, SHA256:", common, *row)
            # These caches depend on the coloured shapes for the current common count.
            for function in (states, mean, column, exact):
                function.cache_clear()

        assert witness_minimum(((0, 1), (2, 3)), ((0, 2), (1, 3)), 4)[0] == 1
        left = (((5, (7, 13)), (1, ((10, 6), 4))), ((8, (3, 0)), ((2, (11, 9)), 12)))
        right = ((((6, 11), ((12, 7), (8, 1))), ((4, 3), (5, 2))), ((13, 0), (10, 9)))
        assert sorted(orders(left)[0]) == sorted(orders(right)[0]) == list(range(N))
        minimum, attaining = witness_minimum(left, right, N)
        assert minimum == 34
        print(json.dumps({"n": N, "left": left, "right": right, "matching": list(range(N)),
                          "minimizing_orders": attaining, "witness_crt": minimum}))
        return minimum

    return run_checks()


def verify_eighteen():
    N = 18
    CUTOFF = 25
    SCALE = 1 << N
    LIMIT = N // 2
    LIGHT, HEAVY = 'x', 'h'


    @cache
    def signed_mean(coefficients):
        counts = {0: 1}
        for value in coefficients:
            after = defaultdict(int)
            for subtotal, multiplicity in counts.items():
                after[subtotal - value] += multiplicity
                after[subtotal + value] += multiplicity
            counts = after
        return sum(abs(value) * count for value, count in counts.items()) << (N - len(coefficients))


    UNIT_MEAN = tuple(signed_mean((1,) * k) for k in range(N + 1))


    def all_shapes():
        by_size = [{}, {LIGHT: 0}]
        for size in range(2, N + 1):
            shapes = {}
            for r in range(1, size // 2 + 1):
                b = size - r
                pairs = (combinations_with_replacement(by_size[r], 2) if r == b
                         else product(by_size[r], by_size[b]))
                for left, right in pairs:
                    shapes['(' + left + right + ')'] = (
                        by_size[r][left] + by_size[b][right] + UNIT_MEAN[size - gcd(r, b)]
                    )
            by_size.append(shapes)
        return by_size[N]


    def split_shape(string):
        iterator = iter(string)

        def parse():
            first = next(iterator)
            if first in (LIGHT, HEAVY):
                return first
            if first != '(':
                raise ValueError(f'bad shape {string}')
            a = parse()
            b = parse()
            if next(iterator) != ')':
                raise ValueError(f'bad shape {string}')
            return a, b

        result = parse()
        if next(iterator, None) is not None:
            raise ValueError(f'bad shape {string}')
        return result


    def ordinary_splits(shape):
        splits = []
        cherries = 0

        def visit(t):
            nonlocal cherries
            if t == LIGHT:
                return 1, 0
            a, b = t
            if a == b == LIGHT:
                bit = 1 << cherries
                cherries += 1
                return 2, bit
            r, am = visit(a)
            b, bm = visit(b)
            splits.append((r, b, am, bm))
            return r + b, am | bm

        visit(shape)
        return cherries, splits


    def weak_scores(tree):
        cherry_count, splits = ordinary_splits(tree)
        best = [[inf] * (LIMIT + 1) for _ in range(cherry_count + 1)]
        for mask in range(1 << cherry_count):
            common = mask.bit_count()
            bounds = [cherry_count * SCALE] + [inf] * LIMIT
            for r, b, left_mask, right_mask in splits:
                red_lights = r - 2 * (left_mask & mask).bit_count()
                blue_lights = b - 2 * (right_mask & mask).bit_count()
                capacity = min(red_lights, blue_lights)
                divisor = (1 if red_lights else 2) * (1 if blue_lights else 2)
                mass = r + b - gcd(r, b)
                fees = [z * SCALE + divisor * UNIT_MEAN[(mass - z + divisor - 1) // divisor]
                        for z in range(capacity + 1)]
                newer = [inf] * (LIMIT + 1)
                for prior, cost in enumerate(bounds):
                    if cost < inf:
                        for z, fee in enumerate(fees[:LIMIT + 1 - prior]):
                            newer[prior + z] = min(newer[prior + z], cost + fee)
                bounds = newer
            best[common] = [min(a, b) for a, b in zip(best[common], bounds)]
        return cherry_count, best


    def weak_pairs():
        shapes = all_shapes()
        groups = defaultdict(list)
        for shape, score in shapes.items():
            if score <= CUTOFF * SCALE:
                tree = split_shape(shape)
                cherries, scores = weak_scores(tree)
                groups[cherries].append((tree, scores))
        print('shape counts:', len(shapes), sum(map(len, groups.values())), flush=True)
        pairs = [[] for _ in range(LIMIT + 1)]
        for a, left_group in sorted(groups.items()):
            for b, right_group in sorted(groups.items()):
                if a > b:
                    continue
                for common in range(a + 1):
                    left = [tree for tree, score in left_group if score[common][b - common] <= CUTOFF * SCALE]
                    right = [tree for tree, score in right_group if score[common][a - common] <= CUTOFF * SCALE]
                    pairs[common].extend(combinations_with_replacement(left, 2) if a == b else product(left, right))
        return pairs


    @cache
    def leaf_counts(t):
        if t == LIGHT:
            return 1, 0
        if t == HEAVY:
            return 0, 1
        a, b = map(leaf_counts, t)
        return a[0] + b[0], a[1] + b[1]


    def weight(t):
        light, heavy = leaf_counts(t)
        return light + 2 * heavy


    @cache
    def profiles(t, red, blue):
        if red > blue:
            return profiles(t, blue, red)
        if red + blue > weight(t):
            return frozenset()
        if red == 0:
            light, heavy = leaf_counts(t)
            feasible = any(0 <= blue - 2 * k <= light for k in range(heavy + 1))
            return frozenset({((), 0)}) if feasible else frozenset()
        if isinstance(t, str):
            return frozenset()
        if t == (LIGHT, LIGHT):
            return frozenset({((), 1)})
        a, b = t
        left_weight, right_weight = weight(a), weight(b)
        result = set()
        for r in range(max(0, red - right_weight), min(red, left_weight) + 1):
            for c in range(max(0, red + blue - right_weight - r), min(blue, left_weight - r) + 1):
                determinant = abs(r * blue - c * red)
                extra = (determinant,) if determinant else ()
                for first, i in profiles(a, r, c):
                    for second, j in profiles(b, red - r, blue - c):
                        result.add((tuple(sorted(first + second + extra)), i + j))
        return frozenset(result)


    @cache
    def exact_fees(left, red, blue):
        best = [inf] * (LIMIT + 1)
        for coefficients, k in profiles(left, red, blue):
            # All k actual exclusive cherry rows of this column can be aligned.
            best[k] = min(best[k], k * SCALE + signed_mean(coefficients))
        return best


    def exact_score(right, left):
        @cache
        def allocate(t):
            if isinstance(t, str):
                return (0,)
            if t == (LIGHT, LIGHT):
                return (SCALE,)
            a, b = t
            na, nb = leaf_counts(a)[0], leaf_counts(b)[0]
            result = [inf] * (1 + (na + nb) // 2)
            fee = exact_fees(left, weight(a), weight(b))
            for i, ca in enumerate(allocate(a)):
                if ca == inf:
                    continue
                for j, cb in enumerate(allocate(b)):
                    if cb == inf:
                        continue
                    for k in range(1 + min(na - 2 * i, nb - 2 * j)):
                        count = i + j + k
                        result[count] = min(result[count], ca + cb + fee[k])
            return tuple(result)

        def cherries(t):
            if isinstance(t, str):
                return 0
            if t == (LIGHT, LIGHT):
                return 1
            return sum(map(cherries, t))

        scores = allocate(right)
        exclusive = cherries(left)
        return leaf_counts(right)[1] * SCALE + (scores[exclusive] if exclusive < len(scores) else inf)


    def mark_one_cherry(t):
        if isinstance(t, str):
            return set()
        if t == (LIGHT, LIGHT):
            return {HEAVY}
        a, b = t
        return {(r, b) for r in mark_one_cherry(a)} | {(a, r) for r in mark_one_cherry(b)}


    def witness_agreement(left, right):
        def lowest_pairs(tree):
            entries = {}
            next_node = 0

            def visit(t):
                nonlocal next_node
                if isinstance(t, int):
                    return [t]
                i = next_node
                next_node += 1
                a, b = map(visit, t)
                for x in a:
                    for y in b:
                        entries[min(x, y), max(x, y)] = i, 1 if x < y else -1
                return a + b

            if sorted(visit(tree)) != list(range(N)):
                raise ValueError('bad witness labels')
            return entries

        matrix = [[0] * (N - 1) for _ in range(N - 1)]
        other = lowest_pairs(right)
        for pair, (i, sign) in lowest_pairs(left).items():
            j, direction = other[pair]
            matrix[i][j] += sign * direction
        sparse = [[(j, coefficient) for j, coefficient in enumerate(row) if coefficient] for row in matrix]
        sums = list(map(sum, zip(*matrix)))
        agreement = best = sum(map(abs, sums))
        state = 0
        for step in range(1, 1 << (N - 2)):
            flipped = step & -step
            direction = 2 if state & flipped else -2
            state ^= flipped
            for j, coefficient in sparse[flipped.bit_length() - 1]:
                old = sums[j]
                sums[j] += direction * coefficient
                agreement += abs(sums[j]) - abs(old)
            best = max(best, agreement)
        return best


    def run_checks():
        pairs = weak_pairs()
        counts = list(map(len, pairs))
        print('ordinary pairs by common-cherry count:', counts, flush=True)
        if counts != [100, 21] + [0] * (LIMIT - 1):
            raise ArithmeticError('weighted screen count mismatch')
        minimum = inf
        checked = 0
        for common in (0, 1):
            for left, right in pairs[common]:
                left_variants = mark_one_cherry(left) if common else (left,)
                right_variants = mark_one_cherry(right) if common else (right,)
                for a, b in product(left_variants, right_variants):
                    bound = max(exact_score(a, b), exact_score(b, a))
                    checked += 1
                    minimum = min(minimum, bound)
                    if bound <= CUTOFF * SCALE:
                        raise ArithmeticError(f'unexcluded shape pair {a}, {b}')
        print('exact shape comparisons:', checked, 'least scaled score:', minimum)
        left = (((6, (12, 11)), ((16, 9), 10)), (((14, (17, 3)), (0, (1, 2))), ((15, (13, 4)), ((5, 7), 8))))
        right = (((((6, 13), 2), (3, (10, 8))), ((7, (11, 14)), ((0, 9), 15))), ((4, (16, 17)), ((5, 12), 1)))
        agreements = witness_agreement(left, right), witness_agreement(right, left)
        if agreements != (29, 29):
            raise ArithmeticError(f'lower witness disagreed: {agreements}')
        print('18 leaves: gamma is between 62 and 63 inclusive')

    return run_checks()


MACRO_7 = ((0, (1, 2)), ((3, 4), (5, 6)))
MACRO_9 = ((0, (1, 2)), ((3, (4, 5)), (6, (7, 8))))
COPIES_7 = (
    ((5, (4, 0)), ((3, 2), (1, 6))),
    ((6, (2, 4)), ((3, 0), (1, 5))),
    ((5, (4, 2)), ((0, 3), (6, 1))),
    ((3, (2, 6)), ((4, 1), (5, 0))),
    ((4, (1, 5)), ((2, 3), (6, 0))),
    ((3, (6, 0)), ((1, 5), (4, 2))),
    ((6, (1, 3)), ((0, 5), (4, 2))),
    ((3, (5, 0)), ((6, 2), (4, 1))),
    ((3, (5, 1)), ((0, 4), (2, 6))),
)
COPIES_9 = (
    ((8, (0, 5)), ((7, (1, 3)), (4, (6, 2)))),
    ((5, (6, 2)), ((7, (0, 4)), (3, (8, 1)))),
    ((8, (5, 1)), ((7, (3, 2)), (4, (0, 6)))),
    ((5, (2, 7)), ((8, (0, 3)), (4, (6, 1)))),
    ((7, (4, 1)), ((6, (3, 2)), (8, (0, 5)))),
    ((5, (8, 1)), ((4, (6, 2)), (3, (0, 7)))),
    ((5, (1, 7)), ((4, (0, 6)), (8, (3, 2)))),
)
GRID_CROSSINGS = 906



def grid_tree(macro, copies, label):
    def relabel(t, a):
        if isinstance(t, int):
            return label(a, t)
        return tuple(relabel(child, a) for child in t)

    def expand(t):
        if isinstance(t, int):
            return relabel(copies[t], t)
        return tuple(expand(child) for child in t)
    return expand(macro)


def agreement_indices(tree):
    rows = {}
    branches = []

    def visit(t):
        if isinstance(t, int):
            return [t]
        a = visit(t[0])
        b = visit(t[1])
        index = len(branches)
        branches.append(t)
        for u in a:
            for v in b:
                edge = tuple(sorted((u, v)))
                if edge in rows:
                    raise ValueError('repeated leaf labels')
                rows[edge] = index, (1 if u < v else -1)
        return a + b

    leaves = visit(tree)
    if sorted(leaves) != list(range(63)):
        raise ValueError('the tree must contain each of the 63 labels exactly once')
    return rows, branches


def crossing_witness_63(left_tree, right_tree):
    left, left_branches = agreement_indices(left_tree)
    right, right_branches = agreement_indices(right_tree)
    weights = {}
    for pair, (i, sign) in left.items():
        j, other = right[pair]
        edge = (i, j + 62)
        weights[edge] = weights.get(edge, 0) + sign * other
    graph = {}
    for (i, j), weight in weights.items():
        if weight:
            graph.setdefault(i, {})[j] = weight
            graph.setdefault(j, {})[i] = weight
    unvisited = set(graph)
    flips = {}
    total = 0
    while unvisited:
        component = [unvisited.pop()]
        for vertex in component:
            for neighbor in graph[vertex]:
                if neighbor in unvisited:
                    unvisited.remove(neighbor)
                    component.append(neighbor)
        fixed, optimized = sorted(([v for v in component if v < 62],
                                   [v for v in component if v >= 62]), key=len)
        best = -1
        for signs in product((-1, 1), repeat=len(fixed)-1):
            assignment = dict(zip(fixed, (1, *signs)))
            score = 0
            for v in optimized:
                value = sum(weight * assignment[u] for u, weight in graph[v].items())
                assignment[v] = -1 if value < 0 else 1
                score += abs(value)
            if score > best:
                best, best_assignment = score, assignment
        total += best
        flips.update(best_assignment)

    def order(t, indices):
        if isinstance(t, int):
            return [t]
        a, b = t if flips.get(indices[t], 1) == 1 else t[::-1]
        return order(a, indices) + order(b, indices)

    left_order = order(left_tree, {t: i for i,t in enumerate(left_branches)})
    right_order = order(right_tree, {t: i+62 for i,t in enumerate(right_branches)})
    positions = {a: i for i,a in enumerate(right_order)}
    crossings = sum(positions[a] > positions[b] for a,b in combinations(left_order,2))
    if 2*crossings != len(left)-total:
        raise ArithmeticError('the attaining layout does not have the certified score')
    return crossings, total, left_order, right_order


def check_grid():
    left = grid_tree(MACRO_7, COPIES_9, lambda i, j: 9*i+j)
    right = grid_tree(MACRO_9, COPIES_7, lambda j, i: 9*i+j)
    crossings, score, first, second = crossing_witness_63(left, right)
    if crossings != GRID_CROSSINGS:
        raise ArithmeticError("grid witness distance mismatch")
    print("63 leaves:", crossings, "crossings, optimized agreement", score)
    print("attaining leaf orders:", first, second)
    return crossings


if __name__ == '__main__':
    maximum_fourteen = verify_fourteen()
    gc.collect()
    verify_eighteen()
    gc.collect()
    check_grid()
    print(json.dumps({'interval': [str(maximum_fourteen), str(maximum_fourteen)]}))
