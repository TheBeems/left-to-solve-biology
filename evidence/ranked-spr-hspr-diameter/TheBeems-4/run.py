#!/usr/bin/env python3
"""Fibonacci-sized exact HSPR distance certificates."""

import argparse
from array import array
import hashlib
import json
import sys


def fib(index):
    a, b = 0, 1
    for _ in range(index):
        a, b = b, a + b
    return a


def integers(length, value=0):
    return array("i", [value]) * length


def construct(n):
    internal = n - 1
    source = integers(2 * internal + 1)
    target = integers(len(source))
    source[0] = target[0] = -1
    next_vertex = integers(internal)

    next_slot = integers(4 * internal)
    label_at = integers(4 * internal, -1)
    target_end = integers(n)
    source_end = integers(n)
    for slot in range(4):
        next_slot[slot] = (slot + 1) & 3
        label_at[slot] = slot & 1
    for label in range(2):
        target_end[label] = label + 2
        source_end[label] = label
    head = 0

    # Each inserted internal vertex stores labels A, C, D. C=-1 marks
    # a phase's first insertion. The newly created leaf label is v+1.
    history = integers(3 * internal)
    v = 1
    deficit = 2
    while v < internal:
        # Find a highest peak in the old cyclic word. The old maximum
        # absolute height is 2. Raising the budget by one makes every
        # highest peak eligible, and creates no other eligible peaks.
        height = 0
        highest = -1
        slot = head
        previous = -1
        while True:
            if slot & 2:
                height += 1
                if height > highest:
                    highest = height
                    peak = slot
                    before_peak = previous
            else:
                height -= 1
            previous = slot
            slot = next_slot[slot]
            if slot == head:
                break
        assert height == 0
        if before_peak < 0:
            before_peak = previous
        height = highest - 1
        previous = before_peak
        slot = peak
        old_remaining = 2 * (v + 1)
        old_v = v
        extra = -1
        deficit += 1
        while old_remaining and v < internal:
            following = next_slot[slot]
            if slot & 2:
                height += 1
            else:
                height -= 1
            if (slot & 2) and height == highest and not (following & 2):
                up, down = slot, following
                assert old_remaining >= 2
                after = next_slot[down]
                base = 4 * v
                next_slot[previous] = base
                next_slot[base] = base + 1
                next_slot[base + 1] = base + 2
                next_slot[base + 2] = base + 3
                next_slot[base + 3] = after
                source[v] = down >> 2
                target[v] = up >> 2
                next_vertex[v] = next_vertex[target[v]]
                next_vertex[target[v]] = v

                a = label_at[down]
                d = label_at[up]
                assert a >= 0 and d >= 0
                assert source_end[a] == down and target_end[d] == up
                # If both peak slots carry one leaf, exchange its slot with
                # a free twin of the same kind at that vertex. This preserves
                # the tree and exposes distinct wires for the local rewrite.
                if a == d:
                    if (up & 3) == 3 and previous == up - 1:
                        d = label_at[previous]
                        label_at[previous] = a
                        target_end[a] = previous
                    else:
                        assert (down & 3) == 0 and after == down + 1
                        a = label_at[after]
                        label_at[after] = d
                        source_end[d] = after
                assert a >= 0 and d >= 0 and a != d
                label_at[down] = label_at[up] = -1
                label_at[base + 1] = a
                source_end[a] = base + 1
                label_at[base + 2] = d
                target_end[d] = base + 2
                new_label = v + 1
                if extra < 0:
                    head = base
                    source_end[new_label] = base
                    label_at[base] = new_label
                else:
                    assert extra != a and extra != d
                    end = source_end[extra]
                    source_end[extra] = base
                    source_end[new_label] = end
                    label_at[end] = new_label
                    label_at[base] = extra
                target_end[new_label] = base + 3
                label_at[base + 3] = new_label
                offset = 3 * v
                history[offset] = a
                history[offset + 1] = extra
                history[offset + 2] = d
                extra = new_label

                previous = base + 3
                slot = after
                old_remaining -= 2
                height -= 1
                v += 1
            else:
                previous = slot
                slot = following
                old_remaining -= 1
        assert v > old_v

    positions = integers(len(source), -1)
    counter = 0
    v = 0
    while True:
        base = 4 * v
        for slot in (base, base + 1):
            label = label_at[slot]
            if label >= 0:
                child = internal + label
                assert positions[child] < 0 and source_end[label] == slot
                source[child] = v
                target[child] = target_end[label] >> 2
                positions[child] = counter
                counter += 1
        assert positions[v] < 0
        positions[v] = counter
        counter += 1
        v = next_vertex[v]
        if v == 0:
            break
    assert counter == len(positions) and all(pos >= 0 for pos in positions)
    return source, target, positions, history, deficit


def score(parents, positions):
    internal = len(parents) // 2
    assert len(parents) == 2 * internal + 1 and parents[0] == -1
    children = bytearray(internal)
    total = 0
    for child in range(1, len(parents)):
        parent = parents[child]
        assert 0 <= parent < internal and parent < child
        children[parent] += 1
        total += positions[child] < positions[parent]
    assert children.count(2) == internal
    return total


def publish(digest, values, witness):
    if sys.byteorder == "big":
        values = values[:]
        values.byteswap()
    view = memoryview(values).cast("B")
    digest.update(view)
    if witness is not None:
        witness.write(view)


def replay(source, target, positions, history, deficit, witness):
    internal = len(source) // 2
    source_score = score(source, positions)
    target_score = score(target, positions)
    gap = source_score - target_score
    assert gap == 2 * internal - deficit
    current = source[:]
    proxy = array("i", range(internal, len(source)))
    digest = hashlib.sha256()
    for values in (source, target, positions):
        publish(digest, values, witness)
    move_buffer = array("i")
    length = 0

    def move(v, x, y):
        assert 0 < v < internal and v < x < len(current) and v < y < len(current)
        h, k = current[v], current[y]
        assert current[x] == v and 0 <= h < v and 0 <= k < v
        vx, vy = positions[x], positions[y]
        vv, vh, vk = positions[v], positions[h], positions[k]
        assert (vx < vv) + (vv < vh) - (vx < vh) == 1
        assert (vy < vv) + (vv < vk) - (vy < vk) == 0
        current[x], current[v], current[y] = h, k, v
        move_buffer.extend((v, x, y))

    for v in range(internal - 1, 0, -1):
        offset = 3 * v
        a = history[offset]
        c = history[offset + 1]
        d = history[offset + 2]
        if c < 0:
            move(v, proxy[a], proxy[d])
            length += 1
        else:
            move(v, proxy[a], proxy[v + 1])
            move(v, proxy[c], proxy[d])
            length += 2
        proxy[d] = v
        if len(move_buffer) >= 49152:
            publish(digest, move_buffer, witness)
            del move_buffer[:]
    publish(digest, move_buffer, witness)
    assert current == target and length == gap
    return source_score, target_score, gap, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    settings = parser.add_mutually_exclusive_group()
    settings.add_argument("--leaves", type=int)
    settings.add_argument("--deficit", type=int)
    parser.add_argument("--witness")
    args = parser.parse_args()
    if args.leaves is None:
        requested = 34 if args.deficit is None else args.deficit
        assert 2 <= requested <= 36
        n = fib(requested + 1)
    else:
        n = args.leaves
    assert 2 <= n <= fib(37) and array("i").itemsize == 4
    source, target, positions, history, deficit = construct(n)
    if args.witness:
        with open(args.witness, "wb") as stream:
            stats = replay(source, target, positions, history, deficit, stream)
    else:
        stats = replay(source, target, positions, history, deficit, None)
    source_score, target_score, gap, digest = stats
    print(json.dumps({"leaves": n, "deficit": deficit, "scores": [source_score, target_score],
                      "moves": gap, "sha256": digest}))
    print(json.dumps({"interval": [str(gap), str(gap)]}))


if __name__ == "__main__":
    main()
