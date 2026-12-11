"""Exact lower and upper bounds for the axial exponential first-passage metric."""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, factorial
import hashlib
import json
import sys
import time

import numpy as np


LENGTH = 17
RADIUS = LENGTH // 2 - 1
X = Fraction(269, 100)
THETA = Fraction("3.0127")
ENVELOPE_SCALE = 1000000
RATE_SCALE = 20
FEE_PAIRS = ((8, 0), (8, 1), (9, 0), (9, 1), (10, 0), (10, 1), (12, 1), (14, 1))
FEE_SLOT = np.full((RATE_SCALE + 1, 2), -1, dtype=np.int8)
for slot, pair in enumerate(FEE_PAIRS):
    FEE_SLOT[pair] = slot
# The packing is injective on all relative displacements seen in a window.
STEP = np.array([1, -1, 64, -64], dtype=np.int16)


def geometry(codes, length):
    shifts = np.arange(2 * (length - 1), -1, -2, dtype=np.uint64)
    directions = ((codes[:, None] >> shifts) & 3).astype(np.int8)
    vertices = np.zeros((len(codes), length + 1), dtype=np.int16)
    np.cumsum(STEP[directions], axis=1, dtype=np.int16, out=vertices[:, 1:])
    return directions, vertices


def extend(codes, length):
    """Enumerate canonical self-avoiding words in increasing code order."""
    pieces = []
    for start in range(0, len(codes), 32768):
        block = codes[start:start + 32768]
        directions, vertices = geometry(block, length)
        straight_horizontal = (directions < 2).all(axis=1)
        ends = vertices[:, -1]
        legal = np.column_stack([
            ~np.any(vertices == (ends + step)[:, None], axis=1) for step in STEP
        ])
        # Vertical reflection selects the representative whose first vertical step is north.
        legal[straight_horizontal, 3] = False
        children = (block[:, None] << 2) + np.arange(4, dtype=np.uint64)
        pieces.append(children[legal])
    return np.concatenate(pieces)


def eligible(d, p, k):
    opposite = p[:, k] + STEP[d[:, k + 1]]
    turn = (d[:, k] >> 1) != (d[:, k + 1] >> 1)
    nearby = np.any(p[:, k + 2 - RADIUS:k + RADIUS + 1] == opposite[:, None], axis=1)
    return turn & ~nearby


def gap_slopes(span, common_third):
    """Return 20 times the exponent in the local exponential envelope."""
    width = np.minimum(span, 2 * (1 + LENGTH // 2) - span)
    ordinary = np.select([width == 4, width == 6], [8, 9], default=10)
    sharpened = np.select([width == 4, width == 6], [12, 14], default=10)
    return np.where(common_third, sharpened, ordinary).astype(np.int16)


def extra_detours(vertices, mid):
    """Count product factors, scaled rate penalties and detour fees."""
    original = np.zeros(len(vertices), dtype=np.int16)
    enveloped = np.zeros_like(original)
    fees = np.zeros((len(vertices), len(FEE_PAIRS)), dtype=np.int8)
    for i in range(mid+1):
        start = vertices[:, i]
        for step in STEP:
            center = start + step
            rows = np.flatnonzero(~np.any(vertices == center[:, None], axis=1))
            window = vertices[rows]
            distances = np.abs(window[:, i+1:] - center[rows, None])
            contact = (distances == 1) | (distances == 64)
            first = np.argmax(contact, axis=1)
            j = i + 1 + first
            crosses = contact[np.arange(len(rows)), first] & (j > mid)
            # There are two contacts on each side. If the center is external
            # this is a middle gap. Otherwise a second chord spans this edge.
            if i > 0:
                cross_rows = rows[crosses]
                inner = np.abs(vertices[cross_rows] - center[cross_rows, None])
                neighbors = (inner == 1) | (inner == 64)
                has_two_left = np.count_nonzero(neighbors[:, :mid+1], axis=1) == 2
                has_two_right = np.count_nonzero(neighbors[:, mid+1:], axis=1) == 2
                original[cross_rows[has_two_left & has_two_right]] += 1
            valid = crosses & (j-i >= 4)
            enhanced = valid & (j-i <= LENGTH-3)
            original[rows[valid & ~enhanced]] += 1
            inner_span = j[enhanced] - i
            # The intersection of all charging windows for j-i <= 9 is
            # [j-9 .. i+9]. A third contact here is found on every row.
            enhanced_rows = rows[enhanced]
            contact_all = np.abs(vertices[enhanced_rows] - center[enhanced_rows, None])
            index = np.arange(LENGTH + 1)[None, :]
            common = ((index >= j[enhanced,None] - (1 + mid)) &
                      (index <= i + (1 + mid)) & (inner_span[:, None] <= 9))
            common_third = np.count_nonzero(common & ((contact_all == 1) |
                                                     (contact_all == 64)), axis=1) >= 3
            slope = gap_slopes(inner_span, common_third)
            enveloped[enhanced_rows] += slope
            begin = (i==mid) | (j==LENGTH)
            anchor = begin[enhanced]
            many = (np.count_nonzero((contact_all[anchor] == 1) |
                                     (contact_all[anchor] == 64), axis=1) >= 3)
            slots = FEE_SLOT[slope[anchor], many.astype(np.int8)]
            assert slots.min(initial=0) >= 0
            fees[enhanced_rows[anchor], slots] += 1
    return original, enveloped, fees


def make_graph():
    codes = np.array([0, 1, 2], dtype=np.uint64)
    for length in range(1, LENGTH):
        codes = extend(codes, length)
    n = len(codes)
    links = np.full((3, n), n, dtype=np.int32)
    features = np.zeros(n, dtype=np.int64)
    mid = LENGTH // 2
    for start in range(0, n, 32768):
        end = min(start + 32768, n)
        word = codes[start:end]
        d, p = geometry(word, LENGTH)
        ks = range(mid-3, mid+3)
        possible = [eligible(d, p, k) for k in ks]
        opposites = [p[:, k] + STEP[d[:, k+1]] for k in ks]
        merge = [possible[k] & possible[k+2] & (opposites[k] == opposites[k+2])
                 for k in range(4)]
        older, newer = possible[2:4]
        merge_in, merge_out = merge[1:3]
        def sharpen_turn(k, left, right, active):
            center = p[:, k] + STEP[d[:, k+1]]
            # Both edges of this turn use exactly the same absolute window.
            around = p[:, k+1-mid:k+2+mid]
            distance = np.abs(around - center[:, None])
            third = np.count_nonzero((distance == 1) | (distance == 64), axis=1) >= 3
            return (left ^ right) | (active & ~left & ~right & third)

        older_end = sharpen_turn(mid-1, merge[0], merge_out, older)
        newer_end = sharpen_turn(mid, merge_in, merge[3], newer)
        extra, scaled_rate, fees = extra_detours(p, mid)
        count = np.zeros(len(word), dtype=np.int16)
        for i in range(mid + 1):
            for j in range(mid + 1, LENGTH + 1):
                span = j - i
                if span < 3 or span % 2 == 0:
                    continue
                distance = np.abs(p[:, i] - p[:, j])
                direct = (distance == 1) | (distance == 64)
                if span > RADIUS:
                    if mid < i + 2:
                        direct &= (p[:, i] + STEP[d[:, i + 1]] != p[:, j])
                    if mid >= j - 2:
                        direct &= (p[:, j] - STEP[d[:, j - 2]] != p[:, i])
                count += direct
        assert count.max() <= 120
        dx = (d[:, mid] == 0).astype(np.int8) - (d[:, mid] == 1)
        penalty = count + older.astype(np.int16) + newer
        keys = (3 * penalty + dx + 1).astype(np.int64)
        assert np.all((0 <= scaled_rate) & (scaled_rate < 256))
        assert np.all((0 <= extra) & (extra < 32))
        keys = (keys << 8) + scaled_rate
        keys = (keys << 5) + extra
        for fee in fees.T:
            assert np.all((0 <= fee) & (fee < 16))
            keys = (keys << 4) + fee
        flags = older, newer, merge_in, merge_out, older_end, newer_end
        for flag in reversed(flags):
            keys = (keys << 1) + flag
        features[start:end] = keys
        suffix = word & ((1 << (2 * (LENGTH - 1))) - 1)
        # Flip the low bit of each vertical direction to reflect the suffix.
        flip = suffix ^ ((suffix >> 1) & 0x5555555555555555)
        slot = np.zeros(len(word), dtype=np.int8)
        for direction, step in enumerate(STEP):
            rows = np.flatnonzero(~np.any(p == (p[:, -1] + step)[:, None], axis=1))
            child = np.minimum((suffix[rows] << 2) + direction,
                               (flip[rows] << 2) + (direction ^ (direction >> 1)))
            ids = np.searchsorted(codes, child)
            assert np.array_equal(codes[ids], child)
            links[slot[rows], start + rows] = ids
            slot[rows] += 1
    assert n == 23_233_339
    for start in range(0, n, 262144):
        stop = min(n, start + 262144)
        for row in links[:, start:stop]:
            valid = row < n
            next_features = features[row[valid]]
            current = features[start:stop][valid]
            assert np.array_equal(next_features & 1, (current >> 1) & 1)
            assert np.array_equal(next_features & 4, (current >> 1) & 4)
            assert np.array_equal(next_features & 16, (current >> 1) & 16)
    return features, links

N_STATES = 6
ONE, TIME, ONE_MINUS_EXP, EXP = range(4)


@lru_cache(maxsize=None)
def moment(a, b, rate, extra):
    terms = (a, b)
    times = terms.count(TIME)
    shifted = terms.count(EXP)
    differences = terms.count(ONE_MINUS_EXP)
    # Each extra center contributes exp(-t) * (1+t) at this step.
    return sum((-1)**j * comb(differences, j) * comb(extra, k) * factorial(times+k)
               / (rate + extra + shifted + j)**(times+k+1)
               for j in range(differences+1) for k in range(extra+1))


def options(old, status, active, endpoint):
    if not active:
        return [(0, ONE)] if status == 0 else []
    if status == 2:
        return [(1, ONE_MINUS_EXP)] if old and endpoint else []
    if status == 1:
        return [(1, ONE)]
    if not endpoint:
        return [(0, ONE), (1, TIME)]
    if old:
        return [(0, ONE)]
    return [(0, ONE), (1, ONE_MINUS_EXP), (2, EXP)]


def fee_bound(slope, sharpened):
    r = 1 - Fraction(slope, RATE_SCALE)
    if not sharpened:
        # The degree-18 alternating Taylor sum bounds exp(r-1) above.
        upper = sum((r-1)**j / factorial(j) for j in range(19)) / r
        scaled = upper * ENVELOPE_SCALE
        return Fraction(-(-scaled.numerator // scaled.denominator), ENVELOPE_SCALE)
    # C = (2/(1+r)) * (2*r/(1+r))**r. Test C <= trial without roots.
    low, high = ENVELOPE_SCALE, 2 * ENVELOPE_SCALE
    target = (2*r / (1+r)) ** r.numerator
    while high - low > 1:
        trial = (low + high) // 2
        base = Fraction(trial, ENVELOPE_SCALE) * (1+r) / 2
        if base ** r.denominator >= target:
            high = trial
        else:
            low = trial
    return Fraction(high, ENVELOPE_SCALE)


FEES = [fee_bound(*pair) for pair in FEE_PAIRS]


def matrix(dx, penalty, old, new, merge_in, merge_out, old_end, new_end, extra, scaled_rate, fees):
    rate = 1 + THETA + penalty + Fraction(scaled_rate, RATE_SCALE)
    tilted = X ** dx
    for bound, count in zip(FEES, fees):
        tilted *= bound ** count
    moments = [[tilted*moment(a,b,rate,extra) for b in range(4)] for a in range(4)]
    table = [[Fraction(0) for _ in range(N_STATES)] for _ in range(N_STATES)]
    for row in range(N_STATES):
        previous, current = row % 3, row // 3
        if current and not merge_in:
            continue
        older = options(True, previous, old, old_end)
        newer = options(False, current, new, new_end)
        for (next_old, a), (next_new, b) in product(older, newer):
            col = next_new + (3*next_old if merge_out else 0)
            table[row][col] += moments[a][b]
    return table


def tables(packed):
    n = len(packed)
    types = np.unique(packed)
    assert len(types) < 2**16
    inverse = np.empty(n, dtype=np.uint16)
    for start in range(0, n, 200_000):
        inverse[start:start+200_000] = np.searchsorted(types, packed[start:start+200_000])
    coeff = []
    for item in map(int, types):
        flags = [(item >> j) & 1 for j in range(6)]
        item >>= 6
        counts = []
        for _ in FEE_PAIRS:
            counts.append(item & 15)
            item >>= 4
        extra = item & 31
        item >>= 5
        scaled_rate = item & 255
        item >>= 8
        coeff.append(matrix(item % 3 - 1, item // 3, *flags, extra, scaled_rate, counts[::-1]))
    return inverse, coeff


def propose(keys, coeff, links, max_iterations):
    weights = np.asarray(coeff, dtype=np.float32)
    n = len(keys)
    v = np.ones((n+1, N_STATES), dtype=np.float32)
    v[n] = 0
    out = np.empty_like(v)
    out[n] = 0
    ratio = float("inf")
    for it in range(1, max_iterations+1):
        assess = (it % 8 == 0 or it == max_iterations)
        if assess:
            ratio = 0.0
        for start in range(0, n, 65536):
            stop = min(start+65536, n)
            ids = links[:, start:stop]
            source = v[ids[0]] + v[ids[1]] + v[ids[2]]
            block = np.einsum("nrc,nc->nr", weights[keys[start:stop]], source)
            out[start:stop] = block
            if assess:
                ratio = max(ratio, np.max(block/v[start:stop]))
        if assess and (it % 16 == 0 or ratio < .99998 or it == max_iterations):
            print(f"iteration {it}, maximum ratio {ratio:.9f}", file=sys.stderr, flush=True)
        if assess and it >= 24 and ratio < .99998:
            break
        maximum = out.max()
        v, out = out, v
        v[:n] /= maximum
        v[:n] += 1e-8
    return v


def check(keys, coeff, links, proposed):
    scale = 1 << 31
    radix = 1 << 15

    def ceiling(q):
        return -((-q.numerator*scale)//q.denominator)

    upper = np.asarray([[[ceiling(q) for q in col] for col in row] for row in coeff],
                       dtype=np.int64)
    # Split the coefficient into two radix digits. Each partial dot product
    # fits in int64, even though the unsplit fixed-point dot product may not.
    upper_hi, upper_lo = np.divmod(upper, radix)

    # Float32 is only the transport for a trial on a dyadic grid.
    def integerize(values):
        return np.rint(values.astype(np.float64) * (1 << 40)).astype(np.int64)

    if not np.all(np.isfinite(proposed)) or proposed.min() < 0 or proposed.max() >= 4:
        raise ArithmeticError("invalid trial vector")
    assert np.all(upper >= 0)
    maximum = int(integerize(np.array(proposed.max())))
    assert 3*N_STATES * maximum * int(upper_hi.max()) < 2**62
    assert 3*N_STATES * maximum * int(upper_lo.max()) + radix < 2**62
    assert maximum * (scale // radix) < 2**62
    assert np.all(proposed[-1] == 0)
    margin = 2**63 - 1
    margin_with_headroom = 2**63 - 1
    for start in range(0, len(keys), 65536):
        stop = min(start+65536, len(keys))
        here = integerize(proposed[start:stop])
        assert here.min() > 0
        ids = links[:, start:stop]
        source = sum(integerize(proposed[row]) for row in ids)
        hi = np.einsum("nrc,nc->nr", upper_hi[keys[start:stop]], source)
        lo = np.einsum("nrc,nc->nr", upper_lo[keys[start:stop]], source)
        weighted = hi + (lo + radix - 1) // radix
        slack = (scale // radix) * here - weighted
        margin = min(margin, int(slack.min()))
        margin_with_headroom = min(margin_with_headroom, int((slack - here).min()))
    if margin <= 0:
        raise ArithmeticError(f"the proposed vector failed the integer certificate: slack {margin}")
    print(f"{N_STATES*len(keys)} strict inequalities, minimum integer slack {margin}",
          file=sys.stderr, flush=True)
    if margin_with_headroom >= 0:
        print("all rows have relative headroom at least 2^-16", file=sys.stderr, flush=True)





def verify_lower_bound():
    features, links = make_graph()
    keys, coeff = tables(features)
    del features
    potential = propose(keys, coeff, links, 56)
    check(keys, coeff, links, potential)
    t = (X-1)/(X+1)
    lower = sum(2*t**(2*j+1)/(2*j+1) for j in range(48)) / THETA
    lower_endpoint = str(lower.numerator * 10**8 // lower.denominator).zfill(9)
    lower_endpoint = lower_endpoint[:-8] + "." + lower_endpoint[-8:]
    assert Fraction(lower_endpoint) > Fraction("0.32840210")
    return lower_endpoint


WIDTHS = (8, 8, 10)
SHIFTS = (0, -1, 1, -2, 2, -3, 3, -4, 4)
SCALE = 10**9
UPPER = "0.45541"
SWEEPS = 64
CHUNK = 180_000


def prefix(counts):
    if np.sum(counts, dtype=np.int64) >= 1 << 31:
        raise ArithmeticError("32-bit offsets cannot cover the enumerated events")
    out = np.empty(len(counts) + 1, dtype=np.int32)
    out[0] = 0
    np.cumsum(counts, dtype=np.int32, out=out[1:])
    return out


class Strip:
    def __init__(self):
        self.widths = WIDTHS
        self.shifts = SHIFTS
        self.left = tuple((WIDTHS[-1] - w) // 2 for w in WIDTHS)
        self.offset = tuple(sum(WIDTHS[:c]) for c in range(len(WIDTHS)))
        self.mask = tuple((1 << w) - 1 for w in WIDTHS)
        self.footprint = tuple(m << ell for m, ell in zip(self.mask, self.left))
        self.reverse = tuple(
            np.array([int(format(m, f"0{w}b")[::-1], 2) for m in range(1 << w)], dtype=np.int32)
            for w in WIDTHS
        )

    def canonical(self, keys):
        reflected = np.zeros_like(keys)
        for table, b, m in zip(self.reverse, self.offset, self.mask):
            reflected |= table[(keys >> b) & m] << b
        return np.minimum(keys, reflected)

    def decode(self, keys):
        return [((keys >> b) & m) << ell for b, m, ell in zip(self.offset, self.mask, self.left)]

    def internal(self, keys, columns):
        for c, col in enumerate(columns):
            neighbors = [col << 1, col >> 1]
            if c > 0:
                neighbors.append(columns[c - 1])
            if c + 1 < len(columns):
                neighbors.append(columns[c + 1])
            empty_adjacent = np.bitwise_or.reduce(neighbors, axis=0) & ~col & self.footprint[c]
            yield c, empty_adjacent, neighbors

    def internal_targets(self, keys, columns):
        for c, adjacent, neighbors in self.internal(keys, columns):
            for y in range(self.left[c], self.left[c] + self.widths[c]):
                bit = 1 << y
                rows = np.flatnonzero(adjacent & bit).astype(np.int32)
                if len(rows):
                    rates = sum(((n[rows] & bit) != 0).astype(np.uint8) for n in neighbors)
                    added = (bit >> self.left[c]) << self.offset[c]
                    yield rows, self.canonical(keys[rows] | added), rates

    def advances(self, columns):
        front = len(columns) - 1
        bases = []
        for move in self.shifts:
            base = np.zeros_like(columns[front])
            for c in range(front):
                col = columns[c + 1]
                shifted = col >> move if move >= 0 else col << -move
                base |= ((shifted >> self.left[c]) & self.mask[c]) << self.offset[c]
            bases.append(base)
        for y in range(self.widths[front]):
            rows = np.flatnonzero(columns[front] & (1 << y)).astype(np.int32)
            if not len(rows):
                continue
            destinations = []
            for move, base in zip(self.shifts, bases):
                row = y - move
                if 0 <= row < self.widths[front]:
                    entry = 1 << (row + self.offset[front])
                    destinations.append(self.canonical(base[rows] | entry))
                else:
                    destinations.append(None)
            yield rows, destinations

    def reachable(self):
        occupancy = np.zeros(1 << (sum(self.widths) - 5), dtype=np.uint32)
        seed = 1 << (self.offset[-1] + self.widths[-1] // 2)
        wave = self.canonical(np.array([seed], dtype=np.int32))
        occupancy[wave >> 5] |= np.left_shift(np.uint32(1), (wave & 31).astype(np.uint32))
        blocks = [wave]
        count = 1
        while len(wave):
            following = []

            def add(candidates):
                words = candidates >> 5
                bits = (candidates & 31).astype(np.uint32)
                novel = np.unique(candidates[((occupancy[words] >> bits) & 1) == 0])
                if len(novel):
                    np.bitwise_or.at(
                        occupancy, novel >> 5, np.left_shift(np.uint32(1), (novel & 31).astype(np.uint32))
                    )
                    following.append(novel)

            for start in range(0, len(wave), CHUNK):
                keys = wave[start : start + CHUNK]
                cols = self.decode(keys)
                for _, to, _ in self.internal_targets(keys, cols):
                    add(to)
                # The oldest column cannot affect any advance destination.
                groups = np.unique(keys >> self.widths[0]) << self.widths[0]
                for _, choices in self.advances(self.decode(groups)):
                    for to in choices:
                        if to is not None:
                            add(to)
            count += sum(map(len, following))
            blocks.extend(following)
            wave = np.concatenate(following) if following else np.empty(0, dtype=np.int32)
        keys = np.concatenate(blocks)
        keys.sort()
        rank = prefix(np.bitwise_count(occupancy))
        if count != len(keys) or rank[-1] != count or count >= 1 << 28:
            raise ArithmeticError("state indexing does not cover the reachable set")
        return keys, occupancy, rank


class Generator:
    def __init__(self, strip):
        keys, occupied, rank = strip.reachable()
        n = len(keys)
        # Sort by population so every internal jump points to a later layer.
        layers = np.bitwise_count(keys)
        order = np.argsort(layers, kind="stable").astype(np.int32)
        layer = prefix(np.bincount(layers, minlength=sum(strip.widths) + 1))
        del layers
        label = np.empty(n, dtype=np.int32)
        label[order] = np.arange(n, dtype=np.int32)

        def lookup(encoded):
            block = encoded >> 5
            bit = np.left_shift(np.uint32(1), (encoded & 31).astype(np.uint32))
            bitmap = occupied[block]
            if np.any((bitmap & bit) == 0):
                raise ArithmeticError("transition left the reachable set")
            return label[rank[block] + np.bitwise_count(bitmap & (bit - 1))]

        groupkeys, groups = np.unique(keys >> strip.widths[0], return_inverse=True)
        self.groups = groups[order].astype(np.int32)
        del groups
        self.front_rate = np.bitwise_count(groupkeys >> (strip.offset[-1] - strip.widths[0]))
        self.advance_head = prefix(self.front_rate)
        self.advance_dest = np.empty((len(strip.shifts), int(self.advance_head[-1])), dtype=np.int32)
        cursor = self.advance_head[:-1].copy()
        for src, destinations in strip.advances(strip.decode(groupkeys << strip.widths[0])):
            pos = cursor[src]
            default = lookup(destinations[0])
            self.advance_dest[0, pos] = default
            for j, destination in enumerate(destinations[1:], 1):
                self.advance_dest[j, pos] = lookup(destination) if destination is not None else default
            cursor[src] += 1
        if not np.array_equal(cursor, self.advance_head[1:]):
            raise ArithmeticError("advance event counts disagree")

        self.rates = np.empty(n, dtype=np.uint8)
        counts = np.empty(n, dtype=np.uint8)
        keys = keys[order]
        del order
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            subkeys = keys[start:end]
            count = np.zeros(len(subkeys), dtype=np.uint8)
            for _, adjacent, _ in strip.internal(subkeys, strip.decode(subkeys)):
                count += np.bitwise_count(adjacent)
            counts[start:end] = count
        offsets = prefix(counts)
        del counts
        self.internal_dest = np.empty(int(offsets[-1]), dtype=np.int32)
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            subkeys = keys[start:end]
            cursor = offsets[start:end].copy()
            rates = self.front_rate[self.groups[start:end]].copy()
            for src, dest, weight in strip.internal_targets(subkeys, strip.decode(subkeys)):
                target = lookup(dest)
                if np.any(target <= src + start):
                    raise ArithmeticError("internal transition did not increase population")
                self.internal_dest[cursor[src]] = (target << 3) | weight
                cursor[src] += 1
                rates[src] += weight
            if not np.array_equal(cursor, offsets[start + 1 : end + 1]) or np.any(rates == 0):
                raise ArithmeticError("internal event counts disagree")
            self.rates[start:end] = rates

        self.regions = []
        for lo, hi in reversed(list(zip(layer[:-1], layer[1:]))):
            for start in range(int(lo), int(hi), CHUNK):
                end = min(start + CHUNK, hi)
                base = offsets[start]
                begin = offsets[start:end]
                nonempty = np.flatnonzero(offsets[start + 1 : end + 1] > begin)
                self.regions.append((slice(start, end), slice(base, offsets[end]),
                                     nonempty, begin[nonempty] - base))
        state_hash = hashlib.sha256(keys.astype("<i4", copy=False).tobytes()).hexdigest()
        print(f"{n} states ({state_hash}), {len(self.internal_dest)} internal jumps, "
              f"{len(groupkeys)} advance groups, {self.advance_dest.shape[1]} advance events",
              file=sys.stderr, flush=True)

    def forward(self, values, reward):
        best = values[self.advance_dest[0]]
        for choices in self.advance_dest[1:]:
            np.maximum(best, values[choices], out=best)
        summed = np.add.reduceat(best, self.advance_head[:-1], dtype=values.dtype)
        return summed + reward * self.front_rate.astype(values.dtype)

    def inside(self, values, edges, head):
        encoded = self.internal_dest[edges]
        weighted_values = values[encoded >> 3] * (encoded & 7).astype(values.dtype)
        return np.add.reduceat(weighted_values, head, dtype=values.dtype)

    def propose(self, values, scratch, gain):
        advance = self.forward(values, 1.0)
        for rows, edges, nonempty, head in self.regions:
            numerator = advance[self.groups[rows]] - gain
            if len(head):
                numerator[nonempty] += self.inside(scratch, edges, head)
            scratch[rows] = numerator / self.rates[rows]
        scratch -= scratch[0]

    def exact_drift(self, values):
        if not np.all(np.isfinite(values)) or np.max(np.abs(values)) >= 1024:
            raise ArithmeticError("potential outside arithmetic bounds")
        exact = np.rint(values * SCALE).astype(np.int64)
        magnitude = int(np.max(np.abs(exact)))
        if int(self.rates.max()) * (2 * magnitude + SCALE) >= 1 << 62:
            raise ArithmeticError("exact arithmetic might overflow")
        advance = self.forward(exact, SCALE)
        lo, hi = 1 << 62, -(1 << 62)
        for rows, edges, nonempty, head in self.regions:
            drift = advance[self.groups[rows]] - self.rates[rows] * exact[rows]
            if len(head):
                drift[nonempty] += self.inside(exact, edges, head)
            lo, hi = min(lo, int(drift.min())), max(hi, int(drift.max()))
        return lo, hi


def verify_upper_bound():
    start = time.monotonic()
    graph = Generator(Strip())
    values = np.zeros(len(graph.rates), dtype=np.float64)
    scratch = np.empty_like(values)
    gain = 2.196
    best = 0
    for step in range(1, SWEEPS + 1):
        graph.propose(values, scratch, gain)
        values, scratch = scratch, values
        if step % 8:
            continue
        low, high = graph.exact_drift(values)
        best = max(low, best)
        print(f"sweep {step}: [{low},{high}]/{SCALE}; {time.monotonic()-start:.1f} s",
              file=sys.stderr, flush=True)
        gain = (gain + low / SCALE) / 2
    if best <= 0 or Fraction(SCALE, best) > Fraction(UPPER):
        raise ArithmeticError(f"drift {best}/{SCALE} does not imply the claimed bound {UPPER}")
    print(f"certified upper bound {Fraction(SCALE, best)}", file=sys.stderr)
    return UPPER


if __name__ == "__main__":
    lower = verify_lower_bound()
    upper = verify_upper_bound()
    print(json.dumps({"interval": [lower, upper]}))
