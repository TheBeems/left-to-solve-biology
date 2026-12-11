# An eleven-leaf ranked tree pair at HSPR distance 14

For `ranked-spr-hspr-diameter`, the following two ranked trees on leaves 1 through 11 have HSPR distance **14**. The proposed diameter formula gives 13 at this size. The exact interval in `claim.json` is the distance of this pair. It gives the diameter lower bound 14. The alignment recurrence and the ten-leaf result of 13 in the earlier contribution give the diameter upper bound 15. [Registered problem](https://lefttosolve.com/biology/p/ranked-spr-hspr-diameter) · [Earlier ten-leaf contribution](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/57)

The ordered hexadecimal leaf masks, from rank 1 to rank 10, use bit `j−1` for leaf `j`.

- `S = 410 300 003 00c 430 0c0 303 43c 3c3 7ff`
- `T = 0c0 4c0 300 003 00c 01c 4dc 4df 4ff 7ff`

## Search and completeness

The verifier uses the parent-array HSPR move from Theorem 2 of Collienne, Whidden and Gavryushkin. At rank `i`, choose one child `s` to promote to `i`'s old parent and a graft edge from `c` to `q` with `c < i < q`. Update the parents of `s`, `i` and `c` to the old parent of `i`, `q` and `i`, respectively. The other child of `i` moves with it. At the root, reinsertion can only restore the original tree. Theorem 8 gives a shortest HSPR path whose move ranks are nondecreasing. [Ranked Subtree Prune and Regraft, Theorems 2 and 8](https://doi.org/10.1007/s11538-023-01244-2)

Search forward from `S` with nondecreasing move ranks and backward from `T` with nonincreasing ranks. Before a forward move at rank `i`, require the clusters of ranks less than `i` to agree with `T`. They cannot change in the rest of a rank-ordered path. Before a backward move at rank `i`, require the parent pointers of internal ranks greater than `i` to agree with `S`. A move at rank `i` changes only the parent of the rank-`i` vertex and the parents of two vertices of lower rank. At each depth, revisiting a key is useful only if it improves the set of allowable next ranks. A shallower visit allowing a superset of next ranks can reproduce the entire continuation within the same depth limit.

The backward search identifies states under independent swaps of the five leaf-cherry pairs of `S`. These swaps fix `S`, preserve all move ranks and leave the backward pruning test unchanged. Canonicalization sorts the two parent ranks of each pair. The forward search retains the original labels for the `T`-cluster pruning test and canonicalizes only for the intersection query. If the two searches meet at an orbit, apply the swap putting the backward representative into the forward representative to the entire backward path. This lifts the meeting to a path from `S` to a relabelling of `T`. Undoing that global relabelling fixes `S` and puts the endpoint at `T`.

If `d_HSPR(S,T) ≤ 13`, take a shortest rank-ordered path and split it after `min(6,d_HSPR(S,T))` moves. Its two pieces pass the respective pruning tests and have lengths at most 6 and 7. Their split state must occur in the intersection. The searches find this intersection empty. At forward depth 7 with the same reverse depth 7 they find an intersection, giving a path of length at most 14. Thus the distance is 14.

## Reproduction

A shortest path can also be replayed directly on the labelled trees. Each triple gives the rank (decimal), the mask of the pruned child subtree (hexadecimal), and the mask at the lower end of the graft edge (hexadecimal), all in the tree immediately preceding that move. Cut the indicated subtree, suppress its old parent and subdivide the graft edge at the given rank to reattach the subtree. For example, the first move takes leaf 5 off the rank-1 cherry containing leaf 11 and pairs leaf 5 with leaf 8. Applying all fourteen triples to `S` ends at the literal `T`.

```text
(1,10,80) (1,80,40) (2,100,8) (2,8,400) (2,400,c0)
(3,1,4c0) (3,4c0,200) (3,200,100) (4,4,2) (4,2,1)
(5,8,4) (6,10,c) (8,20,4dc) (8,4dc,3)
```

An independent implementation processed move ranks in ascending order, retaining the least cost to reach each state with the prescribed target children at the current rank. It independently returned distance 14 and produced the path above.

Run `python3 -I run.py`. The script uses the Python standard library. The forward cumulative counts through depth 6 are `1, 19, 163, 1343, 9865, 58572, 274998`. The backward cumulative orbit counts through depth 7 are `1, 7, 44, 207, 757, 2675, 9145, 29279`. The first meeting occurs at forward depth 7. The measured replay took 1.05 seconds and 56,448 KiB peak resident memory.
