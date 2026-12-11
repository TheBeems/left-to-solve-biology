# The eleven-leaf RSPR diameter and two HSPR witnesses

For `ranked-spr-hspr-diameter`, the pair below is at **HSPR distance 14 and RSPR distance 14**. The proposed diameter formula gives 13 at eleven leaves, so this is a counterexample for each metric. The interval `[14,14]` in `claim.json` is the exact HSPR distance of the pair. The verifier also establishes its RSPR distance. [Registered problem](https://lefttosolve.com/biology/p/ranked-spr-hspr-diameter)

| Metric | Verified distance of the pair | Consequence for the eleven-leaf diameter |
|---|---:|---:|
| HSPR | 14 | Between 14 and 15, using the earlier ten-leaf diameter 13 |
| RSPR | 14 | Exactly 14, using the earlier ten-leaf diameter 12 |

The diameter upper bounds follow by aligning the two rank-1 cherries in at most two HSPR moves, then contracting the common cherry. Each HSPR or RSPR move on the contracted trees lifts to a move with the cherry intact. Hence for either metric the diameter grows by at most two when one leaf is added. The verifier for the pair runs independently of the ten-leaf diameter results. [Ten-leaf HSPR diameter](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/57) · [Ten-leaf RSPR diameter](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/131)

The full ten-leaf RSPR prerequisite from PR #131, commit `5795b0e64317b36083aec03f08aa2c56952d2a40`, was also replayed separately in the network-isolated project runner. It reproduced `[12,12]` in 29 seconds. This is a reproduction of the earlier contributor's result. The pair distances and bounds reported here concern the eleven-leaf extension.

## The trees

The hexadecimal masks give the leaf sets below internal nodes in increasing rank order. Bit `j−1` is leaf `j`.

- `S = 300 003 00c 40c 030 0c0 303 43c 3c3 7ff`
- `T = 0c0 420 300 003 00c 01c 0dc 0df 4ff 7ff`

## Exact HSPR reachability

Use the parent-array HSPR move from Theorem 2 of Collienne, Whidden and Gavryushkin. At rank `i`, choose one child `s` to promote to `i`'s old parent and a graft edge from `c` to `q` with `c < i < q`. Update the parents of `s`, `i` and `c` to the old parent of `i`, `q` and `i`, respectively. The other child of `i` moves with it. An above-root graft at the root rank can only restore the original tree. Theorem 8 gives a shortest HSPR path whose move ranks are nondecreasing. [Ranked Subtree Prune and Regraft, Theorems 2 and 8](https://doi.org/10.1007/s11538-023-01244-2)

For any chosen forward and backward depth limits, search forward from `S` with nondecreasing move ranks and backward from the specified target with nonincreasing ranks. Before a forward move at rank `i`, require the clusters of ranks less than `i` to agree with the target. Those clusters are unchanged by every move of rank at least `i`. Before a backward move at rank `i`, require the parent pointers of internal ranks greater than `i` to agree with `S`. A move at rank `i` changes only the parent of the rank-`i` vertex and the parents of two vertices of lower rank. From the same key, a visit at equal or smaller depth that permits a superset of next ranks can reproduce any continuation within the limit. The verifier expands another visit only when it permits a wider next-rank range than recorded so far.

The backward search identifies states under independent swaps of the five leaf-cherry pairs of `S`. These swaps fix `S`, preserve all move ranks and leave the backward pruning test unchanged. Canonicalization sorts the two parent ranks of each pair. The forward search retains the original labels for the target-cluster pruning test and canonicalizes for the intersection query. If the two searches meet at an orbit, apply the swap putting the backward representative into the forward representative to the entire backward path. This lifts the meeting to a path from `S` to a relabelling of the target. Undoing that global relabelling fixes `S` and puts the endpoint at the target.

For a shortest rank-ordered path within the sum of the depth limits, split after the forward limit or at the target if the path is shorter. Both pieces pass the respective pruning tests and fit within their depth limits. Their split state must occur in the intersection. For the displayed pair the intersection is empty at depths 6 and 7, and nonempty at depths 7 and 7, proving the HSPR distance is 14.

## Exact RSPR reachability

Theorem 10 gives a shortest RSPR path from `T` to `S` with every rank swap before every HSPR move. For rank swaps alone the clusters stay the same and only their order can change. Two consecutive ranked clusters are swappable exactly when they are disjoint. If they overlap, laminarity makes one an ancestor of the other, and rank consecutiveness forces them to be adjacent. If they are disjoint, neither can be an ancestor of the other and their consecutive ranks can be interchanged. The verifier enumerates the rank-only ball of radius 13 around `T`, using breadth-first search to obtain the minimum rank-swap cost of each resulting order `T'`. For each such order with cost `r` it checks that the HSPR distance from `S` to `T'` exceeds `13−r`. This excludes every RSPR path of length at most 13. The existing length-14 HSPR path also belongs to the RSPR graph. [Ranked Subtree Prune and Regraft, Theorem 10](https://doi.org/10.1007/s11538-023-01244-2)

## Reproduction

Run `python3 -I run.py`. Only the Python standard library is needed. The cumulative HSPR forward counts before the first intersection are `1, 19, 173, 1454, 10970, 67938, 338074`. The cumulative backward orbit counts are `1, 7, 44, 207, 742, 2515, 8812, 31286`. For the RSPR lower bound the counts of rank orders at distances 0 through 13 are `1, 4, 10, 20, 34, 52, 73, 94, 111, 121, 120, 108, 86, 59`, for a total of 893. The measured replay took 15.98 seconds and 87,500 KiB peak resident memory.

A separate enumeration as linear extensions of the ancestor order reproduced the 893 order-and-cost rows exactly. Sorting the rows lexically, with each row consisting of the decimal cost and the ten three-digit lowercase masks separated by single spaces and terminated by a newline, gives SHA-256 `e24b3de4a4fc5a9c58bee71e3434f4863dfdd16a1cc21571b3256ab0f2f437c2`.

### A labelled shortest path for this pair

Cut the child subtree in the middle column and reattach it at the indicated rank on the edge whose lower endpoint has the last mask. Ranks are decimal, both masks hexadecimal. Starting at the source above, these fourteen HSPR moves give the target above. Each is also a legal RSPR move.

```text
(8,030,0c0) (7,300,40c) (7,40c,0c0) (5,010,040) (5,040,40c)
(5,40c,080) (4,400,003) (4,003,020) (3,008,080) (3,080,300)
(2,002,020) (2,020,400) (1,200,080) (1,080,040)
```

A separate implementation enumerated all 945 topological orders of the target and computed each order's swap cost by its inversion count. Of these, 52 cost more than 13 swaps. For 563 others the parental differences alone excluded the remaining budget (one HSPR move changes at most three parent pointers). Independent ordered shortest-path searches excluded the other 330. This checks the 893 rankings in the primary verifier by a different method.

## Additional eleven-leaf HSPR witness from the original contribution

The ordered hexadecimal leaf masks, from rank 1 to rank 10, use bit `j−1` for leaf `j`.

- `S = 410 300 003 00c 430 0c0 303 43c 3c3 7ff`
- `T = 0c0 4c0 300 003 00c 01c 4dc 4df 4ff 7ff`

### Search and completeness

The verifier uses the parent-array HSPR move from Theorem 2 of Collienne, Whidden and Gavryushkin. At rank `i`, choose one child `s` to promote to `i`'s old parent and a graft edge from `c` to `q` with `c < i < q`. Update the parents of `s`, `i` and `c` to the old parent of `i`, `q` and `i`, respectively. The other child of `i` moves with it. At the root, reinsertion can only restore the original tree. Theorem 8 gives a shortest HSPR path whose move ranks are nondecreasing. [Ranked Subtree Prune and Regraft, Theorems 2 and 8](https://doi.org/10.1007/s11538-023-01244-2)

Search forward from `S` with nondecreasing move ranks and backward from `T` with nonincreasing ranks. Before a forward move at rank `i`, require the clusters of ranks less than `i` to agree with `T`. They cannot change in the rest of a rank-ordered path. Before a backward move at rank `i`, require the parent pointers of internal ranks greater than `i` to agree with `S`. A move at rank `i` changes only the parent of the rank-`i` vertex and the parents of two vertices of lower rank. At each depth, revisiting a key is useful only if it improves the set of allowable next ranks. A shallower visit allowing a superset of next ranks can reproduce the entire continuation within the same depth limit.

The backward search identifies states under independent swaps of the five leaf-cherry pairs of `S`. These swaps fix `S`, preserve all move ranks and leave the backward pruning test unchanged. Canonicalization sorts the two parent ranks of each pair. The forward search retains the original labels for the `T`-cluster pruning test and canonicalizes only for the intersection query. If the two searches meet at an orbit, apply the swap putting the backward representative into the forward representative to the entire backward path. This lifts the meeting to a path from `S` to a relabelling of `T`. Undoing that global relabelling fixes `S` and puts the endpoint at `T`.

If `d_HSPR(S,T) ≤ 13`, take a shortest rank-ordered path and split it after `min(6,d_HSPR(S,T))` moves. Its two pieces pass the respective pruning tests and have lengths at most 6 and 7. Their split state must occur in the intersection. The searches find this intersection empty. At forward depth 7 with the same reverse depth 7 they find an intersection, giving a path of length at most 14. Thus the distance is 14.

### Reproduction

A shortest path can also be replayed directly on the labelled trees. Each triple gives the rank (decimal), the mask of the pruned child subtree (hexadecimal), and the mask at the lower end of the graft edge (hexadecimal), all in the tree immediately preceding that move. Cut the indicated subtree, suppress its old parent and subdivide the graft edge at the given rank to reattach the subtree. For example, the first move takes leaf 5 off the rank-1 cherry containing leaf 11 and pairs leaf 5 with leaf 8. Applying all fourteen triples to `S` ends at the literal `T`.

```text
(1,10,80) (1,80,40) (2,100,8) (2,8,400) (2,400,c0)
(3,1,4c0) (3,4c0,200) (3,200,100) (4,4,2) (4,2,1)
(5,8,4) (6,10,c) (8,20,4dc) (8,4dc,3)
```

An independent implementation processed move ranks in ascending order, retaining the least cost to reach each state with the prescribed target children at the current rank. It independently returned distance 14 and produced the path above.

Run `python3 -I run.py`. The script uses the Python standard library. The forward cumulative counts through depth 6 are `1, 19, 163, 1343, 9865, 58572, 274998`. The backward cumulative orbit counts through depth 7 are `1, 7, 44, 207, 757, 2675, 9145, 29279`. The first meeting occurs at forward depth 7. The measured replay took 1.05 seconds and 56,448 KiB peak resident memory.
