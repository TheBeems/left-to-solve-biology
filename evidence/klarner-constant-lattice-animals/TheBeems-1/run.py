"""Recompute all fixed-polyomino motif counts and verify a rational growth bound."""


from fractions import Fraction


from collections import defaultdict
from hashlib import sha256
from math import comb
import json
from time import perf_counter


# Rows are top to bottom. A dot is unconstrained.
SHAPES = {
    'C': ('x.x', 'x#x', 'xxx'),
    'D': ('x..', 'x#x', 'xxx'),
    'E': ('x#x', 'xxx'),
    'F': ('.#.', 'xxx'),
    'G': ('x#.', 'xxx'),
    'H': ('x..', 'x#.', 'xxx'),
    'P': ('##.', 'xxx'),
    'Q': ('x##', 'xxx'),
    'R': ('x...', 'x##.', 'xxxx'),
    'S': ('x..', 'x##', 'xxx'),
    'T': ('x##.', 'xxxx'),
    'U': ('.##.', 'xxxx'),
    'V': ('x###', 'xxxx'),
    'W': ('x...', 'x###', 'xxxx'),
    'X': ('x##x', 'xxxx'),
    'Y': ('x...', 'x##x', 'xxxx'),
    'Z': ('x..x', 'x##x', 'xxxx'),
}
IDENTITIES = {'G': ('E', 'Q'), 'H': ('D', 'S'), 'T': ('V', 'X'),
              'R': ('W', 'Y'), 'F': ('G', 'P')}


def row_runs(row):
    """Masks of the nonempty runs in a row."""
    runs = []
    while row:
        left = row & -row
        end = (row + left) & ~row
        run = end - left
        runs.append(run)
        row ^= run
    return tuple(runs)


def successors(groups, rows, excess, spans):
    """New frontier partitions for rows that touch all the old groups."""
    # Each surviving old group needs an edge across this row boundary. At
    # most one of those edges can account for spanning a new row boundary.
    if len(groups) > excess + 1:
        return ()
    results = []
    for row, runs, cuts, size in rows:
        overlaps = [row & group for group in groups]
        if not all(overlaps):
            continue
        components = list(runs)
        for overlap in overlaps:
            merged = 0
            independent = []
            for component in components:
                if component & overlap:
                    merged |= component
                else:
                    independent.append(component)
            independent.append(merged)
            components = independent
        components.sort()
        spanned = 0
        for component in components:
            spanned |= spans[component]
        results.append((row, tuple(components), cuts,
                        size - 1 + len(groups) - len(components), spanned))
    return results


def shifted_bits(marks, offset, width):
    return sum(1 << (x + offset) for x, mark in enumerate(marks)
               if mark and 0 <= x + offset < width)


def placements(width):
    """Horizontal placements of each orientation with every required bit in bounds."""
    for label, diagram in SHAPES.items():
        if label in IDENTITIES:
            continue
        for transpose, template in enumerate((diagram, tuple(zip(*diagram)))):
            required_columns = [x for row in template for x, mark in enumerate(row)
                                if mark == '#']
            for offset in range(-min(required_columns), width - max(required_columns)):
                conditions = []
                for row in template:
                    need = shifted_bits([m == '#' for m in row], offset, width)
                    empty = shifted_bits([m == 'x' for m in row], offset, width)
                    conditions.append((need, empty))
                yield label, transpose, conditions


class MotifWeights:
    """Pack degree coefficients into lanes for unfinished and completed matches."""

    def __init__(self, width, max_excess, coefficient_bits):
        self.bits = coefficient_bits
        self.digit = (1 << coefficient_bits) - 1
        self.lane_bits = coefficient_bits * (max_excess + 1)
        self.lane_mask = (1 << self.lane_bits) - 1
        self.lanes = []
        self.persist = self.lane_mask
        lane = 1
        for label, transpose, conditions in placements(width):
            start = lane
            lane += len(conditions) - 1
            self.lanes.append((label, transpose, conditions, start))
            self.persist |= self.lane_mask << ((lane - 1) * self.lane_bits)
        self.clip = []
        geometric = ((1 << (lane * self.lane_bits)) - 1) // self.lane_mask
        for degree in range(max_excess + 1):
            self.clip.append(geometric * ((1 << ((degree + 1) * self.bits)) - 1))

        self.operations = []
        for row in range(1 << width):
            start_factor = begin = advance = 0
            for label, transpose, conditions, start in self.lanes:
                need, empty = conditions[0]
                if row & (need | empty) == need:
                    start_factor |= 1 << (start * self.lane_bits)
                for stage, (need, empty) in enumerate(conditions[1:]):
                    if row & (need | empty) == need:
                        offset = (start + stage) * self.lane_bits
                        if stage == 0:
                            begin |= self.lane_mask << offset
                        else:
                            advance |= self.lane_mask << offset
            self.operations.append((start_factor, begin, advance))

    def step(self, weight, previous, row):
        persisted, seeds, advanced = self.prepare(weight, previous)
        _, begin, advance = self.operations[row]
        return persisted + ((seeds & begin) | (advanced & advance))

    def prepare(self, weight, previous):
        return (weight & self.persist,
                (weight & self.lane_mask) * self.operations[previous][0],
                weight << self.lane_bits)

    def polynomial(self, weight, lane):
        return (weight >> (lane * self.lane_bits)) & self.lane_mask

    def add_totals(self, weight, width, height, totals, motifs):
        first_size = width + height - 1
        poly = self.polynomial(weight, 0)
        offset = 0
        while poly:
            factor = 1 if height == width else 2
            totals[first_size + offset] += factor * (poly & self.digit)
            poly >>= self.bits
            offset += 1
        for label, transpose, conditions, start in self.lanes:
            if transpose and width == height:
                continue
            poly = self.polynomial(weight, start + len(conditions) - 2)
            offset = 0
            while poly:
                motifs[label][first_size + offset] += poly & self.digit
                poly >>= self.bits
                offset += 1


def transfer(limit, width, bits, rows, table, motifs, totals, verbose):
    start = perf_counter()
    max_height = limit - width + 1
    max_excess = limit - 2 * width + 1
    wall_to_wall = (1 << (width - 1)) - 1
    spans = [0] + [(1 << (row.bit_length() - 1)) - (row & -row)
                   for row in range(1, 1 << width)]
    cut_deficit = [width - cuts.bit_count() for cuts in range(1 << (width - 1))]
    cut_endpoints = [(wall_to_wall ^ cuts) | ((wall_to_wall ^ cuts) << 1)
                     for cuts in range(1 << (width - 1))]
    digit = (1 << bits) - 1
    weights = None if motifs is None else MotifWeights(width, max_excess, bits)
    initial = 1
    if weights is None:
        clips = [(1 << ((e + 1) * bits)) - 1 for e in range(max_excess + 1)]
    else:
        for _ in range(2):
            initial = weights.step(initial, 0, 0)
        clips = weights.clip
    records = {(groups, cuts): weights.step(initial, 0, row) if weights else initial
               for row, groups, cuts, size in rows if size <= limit - width + 1}
    max_count = 0
    for height in range(1, max_height + 1):
        if height >= width:
            if weights:
                # The last occupied row supplies the local matching state for
                # the first empty padding row. Subsequently all histories
                # have the same previous row and can be added together.
                complete = sum(weights.step(weight, groups[0], 0)
                               for (groups, cuts), weight in records.items()
                               if len(groups) == 1 and cuts == wall_to_wall)
                for _ in range(2):
                    complete = weights.step(complete, 0, 0)
                weights.add_totals(complete, width, height, totals, motifs)
            else:
                complete = sum(weight for (groups, cuts), weight in records.items()
                               if len(groups) == 1 and cuts == wall_to_wall)
                first_size = width + height - 1
                factor = 1 if width == height else 2
                for n in range(first_size, limit + 1):
                    count = complete & digit
                    max_count = max(max_count, count)
                    totals[n] += factor * count
                    complete >>= bits
        if verbose:
            print(f'width={width} height={height} states={len(records)} '
                  f'bits={bits} motifs={weights is not None} t={perf_counter()-start:.3f}',
                  flush=True)
        if weights is None:
            # At any fixed state and degree, each placement lane counts at
            # most one match start per row for each of these partial shapes.
            for value in records.values():
                while value:
                    max_count = max(max_count, value & digit)
                    value >>= bits
        if height == max_height:
            break
        next_excess = limit - width - max(width, height + 1) + 1
        newer = defaultdict(int)
        for (groups, cuts), weight in records.items():
            if len(groups) > next_excess + 1:
                continue
            steps = table.get(groups)
            if steps is None:
                steps = table[groups] = successors(groups, rows, max_excess, spans)
            if weights:
                persisted, seeds, advanced = weights.prepare(weight, sum(groups))
                polynomial = weight & weights.lane_mask
            else:
                polynomial = weight
            least_degree = ((polynomial & -polynomial).bit_length() - 1) // bits
            excess_budget = next_excess - least_degree
            for row, components, new_cuts, raw_excess, spanned in steps:
                extra = raw_excess - (new_cuts & ~cuts).bit_count()
                if extra > excess_budget:
                    continue
                joined = cuts | new_cuts
                # The partial shape has excess + height + components - 1
                # + crossed cuts cells. Its unfinished rows need a cell each.
                reserve = len(components) - cut_deficit[joined]
                # All frontier cells and endpoints of the missing cuts have
                # to connect. A cut separating these terminals, not spanned
                # by any one old group, must therefore be crossed in a future
                # row. Charge the cuts already crossed once and the mandatory
                # len(components) - 1 repeated edges at the next row boundary.
                demands = row | cut_endpoints[joined]
                repeated = (spans[demands] & joined & ~spanned).bit_count()
                future = len(components) - 1 + repeated
                cap = next_excess - max(future, reserve) - extra
                if least_degree > cap:
                    continue
                if weights:
                    _, begin, advance = weights.operations[row]
                    value = persisted + ((seeds & begin) | (advanced & advance))
                else:
                    value = weight
                value &= clips[cap]
                newer[components, joined] += value << (bits * extra)
        records = newer
    return max_count


def prefix_counts(limit, totals_only=False, verbose=False):
    totals = [0] * (limit + 1)
    motifs = {label: [0] * (limit + 1) for label in SHAPES if label not in IDENTITIES}
    for width in range(1, (limit + 1) // 2 + 1):
        max_height = limit - width + 1
        rectangle = width * max_height
        # A partial or complete shape at a fixed state and degree is a subset
        # of this rectangle with a prescribed size. Use this binomial bound in
        # the lightweight pass, then its actual counts to size the motif lanes.
        max_shapes = comb(rectangle, min(rectangle // 2, limit))
        rows = [(row, row_runs(row), row & (row >> 1), row.bit_count())
                for row in range(1, 1 << width)]
        table = {}
        counted = [0] * (limit + 1)
        max_count = transfer(limit, width, max_shapes.bit_length(), rows, table,
                             None, counted, verbose)
        if totals_only:
            for index, value in enumerate(counted):
                totals[index] += value
            continue
        bits = ((max_height + 6) * max_count).bit_length()
        weighted = [0] * (limit + 1)
        transfer(limit, width, bits, rows, table, motifs, weighted, verbose)
        if weighted != counted:
            raise ArithmeticError(f'weighted and unweighted fixed counts differ at width {width}')
        for index, value in enumerate(weighted):
            totals[index] += value
    for label, (a, b) in IDENTITIES.items():
        motifs[label] = [x + y for x, y in zip(motifs[a], motifs[b])]
    if verbose or totals_only:
        print('Fixed counts', totals, flush=True)
    return motifs, totals


# A pair denotes a power of the counting variable and a product of series.
RULES = {
    "C": ((1, ""), (1, "E")),
    "D": ((1, ""), (1, "G")),
    "E": ((1, ""), (1, "F")),
    "F": ((0, "G"), (0, "P")),
    "G": ((0, "E"), (0, "Q")),
    "H": ((0, "D"), (0, "S")),
    "P": ((0, "EH"), (0, "QD"), (0, "XR"), (0, "VY"), (0, "UYZ")),
    "Q": ((1, "G"), (1, "GE"), (2, "U"), (2, "TG"), (2, "RU")),
    "R": ((0, "Y"), (0, "W")),
    "S": ((1, "G"), (1, "EE"), (2, "T"), (2, "XG"), (2, "YU")),
    "T": ((0, "X"), (0, "V")),
    "U": ((0, "DH"), (0, "SD"), (0, "YR"), (0, "WY"), (0, "UZZ")),
    "V": ((1, "S"), (2, "GG"), (2, "TE"), (2, "RT")),
    "W": ((1, "S"), (2, "EG"), (2, "XE"), (2, "YT")),
    "X": ((1, "D"), (2, "G"), (2, "U")),
    "Y": ((1, "C"), (2, "G"), (2, "T")),
    "Z": ((1, "C"), (2, "E"), (2, "X")),
}


def product_coefficient(prefix, factors, degree):
    if not factors:
        return int(degree == 0)
    if len(factors) == 1:
        return prefix[factors[0]][degree] if degree > 0 else 0
    return sum(
        prefix[factors[0]][i] * product_coefficient(prefix, factors[1:], degree - i)
        for i in range(1, degree - len(factors) + 2)
    )


def rule_coefficient(prefix, state, degree):
    return sum(
        product_coefficient(prefix, factors, degree - shift)
        for shift, factors in RULES[state]
    )


def evaluate_rule(z, values, terms):
    total = 0
    for shift, factors in terms:
        term = z**shift
        for state in factors:
            term *= values[state]
        total += term
    return total


def evaluate_row(z, coefficients):
    total = 0
    for coefficient in reversed(coefficients):
        total = total * z + coefficient
    return total


def truncations(prefix):
    limit = len(prefix["F"]) - 1
    if set(prefix) != set(RULES):
        raise ValueError("the coefficient table must cover all 17 states")
    for state, row in prefix.items():
        if len(row) != limit + 1 or row[0] != 0:
            raise ValueError(f"invalid degree range or constant term for {state}")
        if any(type(value) is not int or value < 0 for value in row):
            raise ValueError(f"invalid coefficient in {state}")
    return {
        state: [rule_coefficient(prefix, state, degree) for degree in range(limit + 1)]
        for state in RULES
    }


def verify_supersolution(prefix, upper, values):
    """Return each state's exact nonnegative slack, or reject the vector."""
    z = 1 / Fraction(upper)
    if z <= 0:
        raise ValueError("the proposed bound must be positive")
    values = {state: Fraction(values[state]) for state in RULES}
    discarded = truncations(prefix)
    slack = {}
    for state, terms in RULES.items():
        known = evaluate_row(z, prefix[state])
        tail_bound = values[state] - known
        required_tail = evaluate_rule(z, values, terms) - evaluate_row(z, discarded[state])
        if not 0 <= required_tail <= tail_bound:
            raise ArithmeticError(f"the exact supersolution fails for {state}")
        slack[state] = tail_bound - required_tail
    return slack


CERTIFICATE = {
    "C": "17423154973331/50000000000000",
    "D": "8560159351487/20000000000000",
    "E": "56420506497747/100000000000000",
    "F": "15467475305809/10000000000000",
    "G": "92617140117307/100000000000000",
    "H": "9087486161701/12500000000000",
    "P": "31028806465391/50000000000000",
    "Q": "36196633609561/100000000000000",
    "R": "5850115103239/25000000000000",
    "S": "29899092526173/100000000000000",
    "T": "28305852947851/100000000000000",
    "U": "6065762490321/12500000000000",
    "V": "11845602537329/100000000000000",
    "W": "9749491690869/100000000000000",
    "X": "16460250400523/100000000000000",
    "Y": "13650968712087/100000000000000",
    "Z": "5638363853137/50000000000000"
}


UPPER = "448584149/100000000"


DEPTH = 22


EXPECTED = "3647c99b1b814428dc20c0c110069be89a9e1c4c6a402f2e8285fbeeb990d6e0"


def pair_count(fixed, degree, hook_size):
    pair_size = degree + 1 - hook_size
    first = max(1, pair_size - len(fixed) + 1)
    last = min(len(fixed) - 1, pair_size - 1)
    return sum(fixed[i] * fixed[pair_size - i] for i in range(first, last + 1))


def corrected_prefix(counts, fixed, cutoff):
    if len(fixed) != len(counts["F"]) or any(
        not a <= f <= n * a for n, (a, f) in enumerate(zip(fixed, counts["F"]))
    ):
        raise ValueError("fixed counts disagree with the F anchor bounds")
    parents = {"C": "E", "D": "G", "E": "F"}
    missing = {
        state: [0, 0] + [counts[parent][j - 1] - counts[state][j] for j in range(2, len(fixed))]
        for state, parent in parents.items()
    }
    if any(value < 0 for row in missing.values() for value in row):
        raise ArithmeticError("negative missing-image count")
    prefix = {state: row + [0] * (cutoff + 1 - len(row)) for state, row in counts.items()}
    # Within each degree, only unshifted linear terms need this order.
    order = "CDEPQSUVWXYZGFHTR"
    for degree in range(len(fixed), cutoff + 1):
        short = pair_count(fixed, degree, 6)
        long = pair_count(fixed, degree, 8)
        corrections = {"C": 2 * long, "D": short, "E": 2 * short,
                       "P": long + pair_count(fixed, degree, 9)}
        for state in missing:
            enlarged = max((missing[state][j] * fixed[degree - j]
                            for j in range(max(2, degree - len(fixed) + 1), len(fixed))),
                           default=0)
            corrections[state] = max(corrections[state], enlarged)
        for state in order:
            upper = rule_coefficient(prefix, state, degree) - corrections.get(state, 0)
            if upper < 0:
                raise ArithmeticError(f"negative corrected coefficient at {state}({degree})")
            prefix[state][degree] = upper
    return prefix


def main():
    counts, fixed = prefix_counts(DEPTH)
    encoded = json.dumps(counts, sort_keys=True, separators=(",", ":")).encode()
    if sha256(encoded).hexdigest() != EXPECTED:
        raise ArithmeticError("motif count table differs from the certificate")
    extended = corrected_prefix(counts, fixed, 52)
    verify_supersolution(extended, UPPER, CERTIFICATE)
    print(json.dumps({"interval": ["4.00253", UPPER]}))


if __name__ == "__main__":
    main()
