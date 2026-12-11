"""Exact two-ball counterexample for the abstract nine-leaf HSPR graph."""
import json
import math
import numpy as np

N = 9
RADIX = {k: k * (k - 1) // 2 for k in range(2, N + 1)}
SIZE = math.prod(RADIX.values())
A, B = 11453400, 19483528
PATH = [A,340200,0,396900,399600,432000,432180,432198,432324,432327,432328,B]
PAIRS = {k: np.array([(i,j) for i in range(k) for j in range(i+1,k)])
         for k in RADIX}


def decode(ids):
    ids = ids.copy()
    digits = {}
    for k in RADIX:
        ids, digits[k] = np.divmod(ids, RADIX[k])
    assert not ids.any()
    live = np.tile(np.array([1 << i for i in range(N)], dtype=np.uint16),
                   (len(ids), 1))
    rows = np.arange(len(ids))
    before, child_indices, clusters = [], [], []
    for k in range(N, 1, -1):
        indices = PAIRS[k][digits[k]]
        root = live[rows, indices[:, 0]] | live[rows, indices[:, 1]]
        before.append(live.copy())
        child_indices.append(indices)
        clusters.append(root)
        live[rows, indices[:, 0]] = root
        live[rows, indices[:, 1]] = 1023
        live.sort(axis=1)
        live = live[:, :-1]
    return before, child_indices, np.stack(clusters, axis=1)


def encode(clusters):
    live = np.tile(np.array([1 << i for i in range(N)], dtype=np.uint16),
                   (len(clusters), 1))
    rows = np.arange(len(clusters))
    ids = np.zeros(len(clusters), dtype=np.int32)
    for i, k in enumerate(range(N, 1, -1)):
        root = clusters[:, i]
        contained = (live & root[:, None]) == live
        rr, cc = np.nonzero(contained)
        assert len(cc) == 2 * len(rows)
        assert np.array_equal(rr[::2], rows) and np.array_equal(rr[1::2], rows)
        a, b = cc[::2], cc[1::2]
        assert np.array_equal(live[rows,a] | live[rows,b], root)
        ids = ids * RADIX[k] + a * (2 * k - a - 1) // 2 + b - a - 1
        live[rows, a] = root
        live[rows, b] = 1023
        live.sort(axis=1)
        live = live[:, :-1]
    return ids


def neighbors(ids):
    before, indices, old = decode(ids)
    rows = np.arange(len(ids))
    parts = []
    for i, live in enumerate(before[:-1]):
        a, b = indices[i].T
        C = old[:, i, None]
        allowed = np.ones_like(live, dtype=bool)
        allowed[rows, a] = allowed[rows, b] = False
        r, col = np.nonzero(allowed)
        target = live[r, col, None]
        original = old[r]
        for which in (a, b):
            cut = live[rows, which][r, None]
            new = original.copy()
            new[:, i] = (cut | target)[:, 0]
            tail = original[:, i+1:]
            toggle = ((tail & C[r]) == C[r]) ^ ((tail & target) == target)
            new[:, i+1:] = tail ^ np.where(toggle, cut, np.uint16(0))
            parts.append(new)
    return encode(np.concatenate(parts))


def ball(source, max_depth, forbidden=None):
    seen = np.zeros(SIZE, dtype=bool)
    seen[source] = True
    frontier = np.array([source], dtype=np.int32)
    if forbidden is not None:
        assert not forbidden[source]
    size = 1
    for _ in range(max_depth):
        next_level = []
        for start in range(0, len(frontier), 1200):
            nxt = np.unique(neighbors(frontier[start:start+1200]))
            nxt = nxt[~seen[nxt]]
            if forbidden is not None:
                assert not forbidden[nxt].any()
            seen[nxt] = True
            size += len(nxt)
            next_level.append(nxt)
        frontier = np.concatenate(next_level)
    return seen, size


def main():
    assert SIZE == 57_153_600
    for a,b in zip(PATH,PATH[1:]):
        na = neighbors(np.array([a], dtype=np.int32))
        nb = neighbors(np.array([b], dtype=np.int32))
        assert len(np.unique(na)) == 56 and b in na and a in nb
    left, nleft = ball(A, 5)
    _, nright = ball(B, 5, left)
    assert (nleft,nright)==(2_538_679,2_509_836)
    print(json.dumps({"interval":["11","11"],"pair_ids":[A,B],
                      "ranked_cluster_masks":[decode(np.array([i],dtype=np.int32))[2][0].tolist() for i in (A,B)],
                      "radius_five_sizes":[nleft,nright],"witness":PATH}))

if __name__ == "__main__":
    main()
