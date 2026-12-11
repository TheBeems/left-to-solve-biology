# An HSPR distance of 11 on nine leaves

The certified quantity is the **exact distance of the specified pair**, not an
upper bound on the diameter. The predicted diameter is 10, so this pair refutes
the proposed formula for HSPR. This does not address the rank-swap RSPR formula.

A tree is represented by its increasing-rank sequence of mergers of live
clusters. At each rank the live sets, represented as nine-bit masks, are sorted.
The lexicographic index of the selected unordered pair is a mixed-radix digit
of base k(k−1)/2 for k live sets. The indices of the two trees are 11453400
and 19483528; the verifier prints both rank-ordered cluster-mask sequences.

For each merger except the last, choosing either child and any live cluster
other than the two children describes precisely the HSPR regrafts at that rank.
This is equivalent to cutting and suppressing the old merger and regrafting
to an edge spanning that rank. The last merger has no nontrivial move.
For later mergers the pruned mask is toggled precisely when exactly one of
the original merger and the receiving cluster formerly belonged to the mask.
All arithmetic uses exact bounded integers.

Two complete radius-five balls are disjoint, ruling out every length ≤10
(a midpoint of each such path would belong to both balls). Their sizes are
2,538,679 and 2,509,836. Each edge of the provided eleven-step path is checked
in both directions. The combination gives the exact distance, without
requiring a full eccentricity search. The same witness was also replayed
using explicit parent-pointer operations independently of the cluster update.

Run from this directory with Python 3.12 and NumPy: `python3 run.py`.
No network, floating point approximation or precomputed tables are used.
