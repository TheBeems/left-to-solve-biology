"""Two exact bounds for the uniform four-symbol noncrossing matching constant."""

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from math import lcm

import numpy as np


PAIRS = ((0, 3), (3, 0), (1, 2), (2, 1), (2, 3), (3, 2))
WINDOW = 6
ITERATIONS = 192
PROPOSAL_P = 67_700
CERTIFICATE_P = 67_740
Q = 100_000
RESOLUTION = 32
SCALE = 2 * Q * RESOLUTION
INT32_MAX = (1 << 31) - 1


def scaled_bellman(v, p):
    """Return 16 * SCALE times T(v / SCALE) at lambda = p / Q."""
    size = v.shape[0]
    tails = size // 4
    skip_reward = -16 * p * RESOLUTION
    match_reward = 32 * (Q - p) * RESOLUTION
    abs_v = max(-int(v.min()), int(v.max()))
    reward_bound = max(abs(skip_reward), abs(match_reward))
    if 32 * abs_v + reward_bound > INT32_MAX:
        raise ArithmeticError("Bellman arithmetic would exceed int32")

    # The leading digit in each array index is the newest symbol.
    sum_x = v.reshape(4, tails, size).sum(axis=0, dtype=np.int32)
    sum_y = v.reshape(size, 4, tails).sum(axis=1, dtype=np.int32)
    sum_xy = sum_x.reshape(tails, 4, tails).sum(axis=1, dtype=np.int32)
    skip_x = 4 * sum_x + skip_reward
    skip_y = 4 * sum_y + skip_reward

    # Broadcasting indexes the sum by the tail of each consumed window.
    best = np.maximum(skip_x.reshape(tails, 1, tails, 4),
                      skip_y.reshape(tails, 4, tails, 1))
    match = sum_xy + match_reward
    for x, y in PAIRS:
        view = best[:, x, :, y]
        np.maximum(view, match, out=view)
    return best.reshape(size, size)


def check_indexing(v, p, bellman):
    """Check selected rows by literal successor enumeration in Python ints."""
    size = v.shape[0]
    tails = size // 4
    for x, y in [(0, 0), (0, 3), (3, 0), (1, 2), (3, 2), (size - 1, size - 2),
                 (tails - 1, tails), (size - 1, size - 1)]:
        tx = [x // 4 + a * tails for a in range(4)]
        ty = [y // 4 + b * tails for b in range(4)]
        skip_reward = -16 * p * RESOLUTION
        moves = [skip_reward + 4 * sum(int(v[a, y]) for a in tx),
                 skip_reward + 4 * sum(int(v[x, b]) for b in ty)]
        if (x % 4, y % 4) in PAIRS:
            moves.append(32 * (Q - p) * RESOLUTION
                         + sum(int(v[a, b]) for a in tx for b in ty))
        if max(moves) != int(bellman[x, y]):
            raise ArithmeticError(f"literal Bellman row disagrees at ({x}, {y})")


def loop_automaton():
    # Symbol order A, C, G, U. Bit i marks symbol i.
    partners = (0b1000, 0b0100, 0b1010, 0b0101)
    pair_types = [(a, b) for a in range(4) for b in range(4)
                  if partners[a] & (1 << b)]
    empty = (0, 0, ())
    states = [empty]
    indices = {empty: 0}
    rows = []

    def index(state):
        if state not in indices:
            indices[state] = len(states)
            states.append(state)
        return indices[state]

    # Forbid selected next single symbols and next child right endpoints.
    # The window holds the partner masks of the last at most three singles.
    for blocked_single, blocked_right, window in states:
        transitions = []
        for symbol, mask in enumerate(partners):
            if blocked_single & (1 << symbol):
                continue
            expired = window[0] if len(window) == 3 else 0
            target = index((blocked_single | expired, blocked_right | mask,
                            (*window[-2:], mask)))
            transitions.append((target, int(symbol >= 2)))
        for left, right in pair_types:
            if blocked_right & (1 << right):
                continue
            target = index((blocked_single | blocked_right | partners[left],
                            blocked_right, ()))
            transitions.append((target, 2 + int(left >= 2 and right >= 2)))
        rows.append(transitions)
    return rows


def upper_bound():
    """Return a certified rational upper endpoint for the limit."""
    u = 100
    r = Fraction(7, 4)
    z = Fraction(3_819, 25_000)
    p = Fraction(363, 25_000)
    upper = Fraction(51, 125)
    rows = loop_automaton()
    weights = (z * r / 4, z / (4 * r), p, p / (r * r))
    denominator = lcm(*(weight.denominator for weight in weights))
    scaled_weights = [int(weight * denominator) for weight in weights]
    scale = 10 ** 12
    values = [scale] * len(rows)

    def weighted_sum(row):
        return sum(scaled_weights[kind] * values[target] for target, kind in row)

    # Generate a candidate supersolution using integer ceilings on a fixed grid.
    for _ in range(256):
        for i in reversed(range(len(rows))):
            values[i] = scale + (weighted_sum(rows[i]) + denominator - 1) // denominator
    if any((value - scale) * denominator < weighted_sum(row)
           for value, row in zip(values, rows)):
        raise ArithmeticError("loop supersolution failed")
    short_step = 2 * (weights[0] + weights[1])
    short = 1 + short_step + short_step * short_step
    if p < u * z * z * (Fraction(values[0], scale) - short) / 16:
        raise ArithmeticError("child activity supersolution failed")
    if u ** upper.numerator * z.numerator ** upper.denominator < z.denominator ** upper.denominator:
        raise ArithmeticError("rational endpoint comparison failed")
    return upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", help="write the verified potential as raw little-endian int32")
    args = parser.parse_args()
    size = 4 ** WINDOW
    v = np.zeros((size, size), dtype=np.int32)
    for _ in range(ITERATIONS):
        proposal = scaled_bellman(v, PROPOSAL_P)
        np.floor_divide(proposal, 16, out=proposal)
        proposal -= proposal[0, 0]
        v = proposal

    exact = scaled_bellman(v, CERTIFICATE_P)
    check_indexing(v, CERTIFICATE_P, exact)
    exact -= 16 * v
    gap_index = int(exact.argmin())
    gap = int(exact.flat[gap_index])
    if gap <= 0:
        raise ArithmeticError("candidate has no strictly positive Bellman slack")
    raw = v.astype("<i4", copy=False)
    digest = hashlib.sha256(memoryview(raw)).hexdigest()
    print(f"window={WINDOW} p={CERTIFICATE_P} q={Q} scale={SCALE} iterations={ITERATIONS} "
          f"states={size**2} min_gap={gap} row={divmod(gap_index, size)} potential_sha256={digest}",
          file=sys.stderr)
    if args.export:
        raw.tofile(args.export)
    print(json.dumps({"interval": [str(Fraction(CERTIFICATE_P, 2 * Q)), str(upper_bound())]}))


if __name__ == "__main__":
    main()
