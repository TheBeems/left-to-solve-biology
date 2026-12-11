"""Exact drift certificate for a recentering strip in exponential FPP on Z^2."""

from fractions import Fraction
import hashlib
import json
import sys
import time

import numpy as np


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


def main():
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
    print(json.dumps({"interval": ["0.30", UPPER]}))


if __name__ == "__main__":
    main()
