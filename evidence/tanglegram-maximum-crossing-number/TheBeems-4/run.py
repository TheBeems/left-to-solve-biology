"""Replay the crossing counts of seven explicit incomplete-grid tanglegrams."""

from itertools import combinations
import json


# BEGIN WITNESSES
CASES = [
    {"n":37,"left":[[[[[5,0],[7,6]],[[1,3],[4,2]]],[[[18,15],[17,19]],[[16,21],[20,22]]]],[[[[30,32],[33,36]],[[29,35],[34,31]]],[[[8,[10,11]],[[9,13],[14,12]]],[[[23,27],[25,28]],[26,24]]]]],"right":[[[[[15,29],[0,8]],[[16,9],[30,[23,1]]]],[[[24,17],[31,[2,10]]],[[7,14],[36,[22,28]]]]],[[[[27,6],[35,[13,21]]],[[19,12],[4,33]]],[[[[25,18],32],[11,3]],[[26,20],[5,34]]]]],"crt":289,"rows":5,"columns":9},
    {"n":41,"left":[[[[6,[0,1]],[[4,2],[3,5]]],[[27,[22,24]],[[25,26],[23,21]]]],[[[[[11,8],12],[[7,9],[13,10]]],[[[14,19],[[18,16],20]],[17,15]]],[[[[35,40],[37,36]],[38,39]],[[[28,34],[32,30]],[[31,29],33]]]]],"right":[[[[14,[0,35]],[7,[28,21]]],[[[17,[3,31]],[37,[10,24]]],[[18,[4,38]],[11,[25,32]]]]],[[[[[22,29],15],[[36,1],8]],[[23,16],[9,[30,2]]]],[[[20,[27,40]],[[34,6],13]],[[12,[26,39]],[33,[5,19]]]]]],"crt":362,"rows":6,"columns":7},
    {"n":43,"left":[[[[[[21,18],[23,20]],[[19,22],[25,24]]],[[[13,[15,16]],9],[[12,[17,10]],[11,14]]]],[[[3,[2,0]],[7,6]],[[5,8],[1,4]]]],[[[[33,27],[29,31]],[[30,32],[26,28]]],[[[35,42],[38,[40,36]]],[[41,34],[39,37]]]]],"right":[[[[[[10,35],[1,27]],19],[[[26,18],0],[34,9]]],[[[32,15],[24,[40,6]]],[[23,[5,39]],[14,31]]]],[[[[22,[30,4]],[13,38]],[[[37,12],[29,3]],21]],[[[20,[2,28]],[11,36]],[[16,[7,41]],[[42,25],[[17,33],8]]]]]],"crt":401,"rows":5,"columns":9},
    {"n":47,"left":[[[[[12,9],[15,11]],[[13,8],[14,10]]],[[[2,5],[0,4]],[[1,6],[7,3]]]],[[[[24,[30,25]],[[27,29],[28,26]]],[[[20,16],[17,23]],[[21,19],[22,18]]]],[[[[35,31],[33,38]],[[34,37],[36,32]]],[[[41,46],[39,45]],[[44,42],[40,43]]]]]],"right":[[[[[[24,31],0],[39,[16,8]]],[[42,[11,27]],[[3,19],34]]],[[[[9,25],32],[40,[1,17]]],[[[18,2],33],[41,[10,26]]]]],[[[[35,[4,28]],[43,[20,12]]],[[45,[22,6]],[37,[14,29]]]],[[[46,[7,30]],[38,[23,15]]],[[13,36],[44,[21,5]]]]]],"crt":485,"rows":6,"columns":8},
    {"n":53,"left":[[[[[9,4],[0,[2,6]]],[[3,8],[1,[5,7]]]],[[[16,[14,17]],[11,[13,18]]],[[10,19],[15,[12,20]]]]],[[[[41,33],[32,[37,40]]],[[31,[35,38]],[36,[39,34]]]],[[[[25,[21,28]],[29,24]],[[27,23],[22,[30,26]]]],[[[[43,51],44],[46,[52,47]]],[[48,49],[42,[45,50]]]]]]],"right":[[[[[[[12,33],44],[[23,[34,2]],[13,45]]],[[[46,14],[3,35]],24]],[[[47,[36,4]],[25,15]],[[48,[37,5]],[16,26]]]],[[[42,10],[21,[0,31]]],[[[32,1],22],[11,43]]]],[[[[20,52],[41,[30,9]]],[[50,7],[39,[18,28]]]],[[[29,[19,40]],[8,51]],[[[6,38],49],[17,27]]]]],"crt":624,"rows":5,"columns":11},
    {"n":59,"left":[[[[[12,16],[13,9]],[17,[[14,10],[11,15]]]],[[[[[24,18],21],[20,22]],[19,23]],[[[40,35],[32,36]],[[34,39],[38,[33,37]]]]]],[[[[[28,26],[31,27]],[29,[30,25]]],[[[52,56],[54,[57,50]]],[[53,55],[58,51]]]],[[[[[42,46],[43,49]],[48,[45,44]]],[41,47]],[[[0,5],[2,7]],[[4,1],[8,[6,3]]]]]]],"right":[[[[[25,[50,32]],[[0,18],[9,41]]],[[[10,42],51],[33,1]]],[[[2,[[26,11],[34,52]]],[19,43]],[[[44,20],[3,[27,12]]],[35,53]]]],[[[[[13,54],[45,21]],[4,[36,28]]],[[[14,55],[37,46]],[29,[22,5]]]],[[[56,[6,23]],[[30,15],[47,38]]],[[[[57,16],[7,39]],48],[[[[8,17],58],24],[[31,40],49]]]]]],"crt":779,"rows":7,"columns":9},
    {"n":61,"left":[[[[[2,8],[5,1]],[[6,3],[0,[7,4]]]],[[[[16,12],[10,17]],[[15,13],[9,[14,11]]]],[[[21,23],[18,19]],[[24,20],[25,22]]]]],[[[[[26,28],[31,30]],[[27,33],[32,29]]],[[[36,39],[42,[40,35]]],[[41,38],[37,34]]]],[[[[43,47],[48,45]],[[51,[46,49]],[50,44]]],[[[60,[55,59]],[56,58]],[[54,52],[57,53]]]]]],"right":[[[[[[13,47],[30,4]],[38,[22,56]]],[[[27,[44,19]],[1,53]],[10,35]]],[[[36,[45,20]],[[28,2],[54,11]]],[[[37,3],[29,[55,21]]],[12,46]]]],[[[[52,[34,18]],[[43,9],[0,26]]],[[[[42,8],33],[17,60]],[51,25]]],[[[[31,15],[23,58]],[49,[40,6]]],[[[59,[16,32]],[[41,7],[24,50]]],[[48,[39,5]],[14,57]]]]]],"crt":836,"rows":7,"columns":9},
]
# END WITNESSES


def leaves(tree):
    if isinstance(tree, int):
        return [tree]
    left, right = tree
    return leaves(left) + leaves(right)


def macro_options(tree, group_count, capacity, start=0):
    """Replace subtrees of at most capacity leaves by macro leaves."""
    if not group_count <= len(leaves(tree)) <= capacity * group_count:
        return
    if group_count == 1:
        yield start, [tree]
        return
    left, right = tree
    for k in range(1, group_count):
        for a, first in macro_options(left, k, capacity, start):
            for b, second in macro_options(right, group_count - k, capacity, start + k):
                yield (a, b), first + second


def grid_decomposition(n, left, right, rows, columns):
    column_options = list(macro_options(right, columns, rows))
    for row_top, row_attachments in macro_options(left, rows, columns):
        row_of = {leaf: i for i, t in enumerate(row_attachments) for leaf in leaves(t)}
        for col_top, col_attachments in column_options:
            col_of = {leaf: j for j, t in enumerate(col_attachments) for leaf in leaves(t)}
            cells = {(row_of[leaf], col_of[leaf]) for leaf in range(n)}
            if len(cells) == n:
                return row_top, col_top, row_attachments, col_attachments, row_of, col_of, cells
    raise ValueError(f"No {rows}-by-{columns} decomposition for n = {n}")


def orders(tree):
    if isinstance(tree, int):
        return [(tree,)]
    left, right = tree
    return [order for a in orders(left) for b in orders(right) for order in (a + b, b + a)]


def cuts(tree, other_group):
    """List opposite-child group pairs for every internal attachment node."""
    if isinstance(tree, int):
        return []
    left, right = tree
    pairs = [(other_group[a], other_group[b]) for a in leaves(left) for b in leaves(right)]
    return [pairs] + cuts(left, other_group) + cuts(right, other_group)


def layout_profiles(top, own_attachments, other_group, rectangle_pairs):
    attachment_cuts = [cut for attachment in own_attachments for cut in cuts(attachment, other_group)]
    profiles = []
    for order in orders(top):
        position = [0] * len(order)
        for i, group in enumerate(order):
            position[group] = i
        # A pair compares two leaves using the flip at its unique local LCA.
        score = 0
        for cut in attachment_cuts:
            reversed_pairs = sum(position[a] > position[b] for a, b in cut)
            score += min(reversed_pairs, len(cut) - reversed_pairs)
        bits = sum(1 << k for k, (a, b) in enumerate(rectangle_pairs) if position[a] > position[b])
        profiles.append((score, bits))
    return profiles


def exact_crossings(n, left, right, rows, columns):
    assert sorted(leaves(left)) == sorted(leaves(right)) == list(range(n))
    row_top, col_top, row_attachments, col_attachments, row_of, col_of, cells = grid_decomposition(
        n, left, right, rows, columns
    )

    fixed_crossings = 0
    fixed_reversed = 0
    row_pairs = []
    col_pairs = []
    for i, k in combinations(range(rows), 2):
        for j, l in combinations(range(columns), 2):
            diagonal = (i, j) in cells and (k, l) in cells
            antidiagonal = (i, l) in cells and (k, j) in cells
            if diagonal and antidiagonal:
                # The two diagonal pairs always have opposite crossing status.
                fixed_crossings += 1
            elif diagonal or antidiagonal:
                if antidiagonal:
                    fixed_reversed |= 1 << len(row_pairs)
                row_pairs.append((i, k))
                col_pairs.append((j, l))

    row_layouts = layout_profiles(row_top, col_attachments, row_of, row_pairs)
    col_layouts = layout_profiles(col_top, row_attachments, col_of, col_pairs)
    return fixed_crossings + min(
        row_score + col_score + (fixed_reversed ^ row_bits ^ col_bits).bit_count()
        for row_score, row_bits in row_layouts
        for col_score, col_bits in col_layouts
    )


def newick(tree):
    if isinstance(tree, int):
        return str(tree)
    left, right = tree
    return f"({newick(left)},{newick(right)})"


def main():
    assert [case["n"] for case in CASES] == [37, 41, 43, 47, 53, 59, 61]
    for case in CASES:
        n = case["n"]
        left = case["left"]
        right = case["right"]
        value = exact_crossings(n, left, right, case["rows"], case["columns"])
        assert value == case["crt"], (n, value, case["crt"])
        print(f"n = {n}, crt = {value}")
        print(f"Left Newick: {newick(left)};")
        print(f"Right Newick: {newick(right)};")
        print(f"Matching: left i to right i for i = 0, ..., {n - 1}")
    print(json.dumps({"interval": [str(value), str(value)]}))


if __name__ == "__main__":
    main()
