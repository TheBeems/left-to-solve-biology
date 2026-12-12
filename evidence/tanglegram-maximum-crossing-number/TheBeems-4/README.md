# Seven prime-size tanglegrams with certified crossing numbers

At 61 leaves the explicit pair of trees has minimum crossing number **836**. Consequently γ(61) ≥ 836. The interval [836, 836] in `claim.json` measures this witness minimum. The same program verifies six other examples before printing that interval.

| Leaves | Grid | Empty cells | Exact minimum for this witness |
|---:|---:|---:|---:|
| 37 | 5 × 9 | 8 | 289 |
| 41 | 6 × 7 | 1 | 362 |
| 43 | 5 × 9 | 2 | 401 |
| 47 | 6 × 8 | 1 | 485 |
| 53 | 5 × 11 | 2 | 624 |
| 59 | 7 × 9 | 4 | 779 |
| 61 | 7 × 9 | 2 | 836 |

All seven numbers are lower bounds on the respective maxima over tanglegrams. Optimality among all trees and matchings remains open. These are combinatorial examples for the [LTS problem](https://lefttosolve.com/biology/p/tanglegram-maximum-crossing-number), with no assumptions about an observed phylogeny.

## Construction and comparison

The Cartesian product in [#184](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/184) and the 7 × 9 example in [#233](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/233) motivate using a tree on rows and another on columns. An incomplete grid allows a prime number of matching edges. Each occupied cell receives one integer label. On the left each row is replaced by its own binary tree of occupied cells. On the right each column is replaced in the same manner. The search varied the holes, the two top trees and the attached trees. Only the resulting witnesses are needed for verification.

For comparison, deleting two leaves with their partners from the 906-crossing example at 63 leaves in #233 gives the elementary guarantee 906 − 62 − 61 = 783. Any layout after deletion extends to a layout before deletion by reinstating the suppressed branches. The new pairs can contribute at most 62 + 61 crossings. The analogous guarantee from the 944-crossing example in [#211](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/211) is 944 − 63 − 62 − 61 = 758. These are guarantees by simple counting. We make no claim about the best deletion of either witness. See also the general constructions in [#291](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/291) and the layout formulation of [Czabarka, Liu and Székely](https://arxiv.org/abs/2307.04309).

## Why the enumeration is exhaustive

Run `python3 -I run.py` with assertions enabled. Both rooted binary trees are printed in Newick notation. Each contains the labels 0 through n−1 once, and equal labels are matched. The program finds a decomposition by contracting disjoint rooted subtrees on each side and checking that all ordered pairs of row and column identifiers are distinct. Any such decomposition works. Every child swap belongs either to a top tree or to one attached tree. Every combination of these swaps defines a valid layout.

Fix one order from each top tree. The following three cases partition unordered pairs of different labels.

* In one row, the right order is fixed by the column order because the two cells have different columns. On the left, the pair's relative order is determined by the flip at its unique lowest common ancestor within that row. If x of the d pairs at that node are reversed in the reference orientation, its best cost is min(x, d−x). Every node can attain its own minimum simultaneously.
* In one column the identical argument exchanges the two trees. All of these choices are independent of the preceding ones.
* With distinct rows and columns the top orders decide everything. Each pair belongs to exactly one rectangle on two rows and two columns. If both diagonals are present, exactly one crosses. For a single diagonal, the crossing bit is the exclusive-or of the row reversal, the column reversal and the indicator of the antidiagonal. With neither diagonal there is no pair to count.

The verifier sums the first two costs and the number of complete rectangles, then adds the population count of the exclusive-or bit mask. It minimizes over both sets of top orders, recursively enumerated by taking both concatenations at each branch. Every choice evaluated is attainable, and every layout has been covered. All arithmetic is integral. There is no sampling or numerical tolerance.
