# A uniform cutoff of 369/137 for adaptive Boolean group testing

Testing individual items is minimax whenever there are exactly d positives among n items, 0 < d < n, and 137n < 369d. In particular 486n ≤ 1309d suffices for every d, and M(114,307) = 306. For d ≥ 511 the same conclusion holds over the larger range 10n ≤ 27d. This improves the all-d cutoff of 269/100 reported in PR #92. The paper-and-code argument below is submitted as a research note for review. [Previous cutoff and obstruction tuples](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/92)

An adaptive test asks whether the unknown d-subset intersects a specified pool. Write M(d,n) for the least achievable worst-case number of such tests. Testing n−1 individual items always suffices. The lower bounds below establish equality in the stated ranges.

Each obstruction tuple (d,n,h,k) rules out a decision tree of height h by inspecting its first k levels. The Python appendix includes the 197 + 42 numeric tuples from the earlier note and the next 114 tuples, and six further tuples in dependency order. A bound enters the table only after the verifier has derived it. The SHA-256 of the earlier note at the linked revision is `07729114371c21ed448df81da28b5e4c1ecaf011e05430f2c19170c4afa4eb64`. [Source of the earlier tuples](https://github.com/lefttosolve-bio/left-to-solve-biology/blob/fd06cda41749648788b2648440aadfeddc161211/notes/group-testing-hu-hwang-wang-cutoff/NickPlaysCrypto-1.md)

## Extending the uniform cutoff

For each of the 1,008 integer pairs satisfying 1 ≤ d ≤ 510 and 35d/13 < n ≤ 27d/10, the verifier initializes a lower bound using the earlier results in this note. It replays six further prefix obstructions in dependency order. A tuple (d₀,n₀,h,t) excludes height h with a depth-t prefix. The third column gives the number of applications of the diagonal inequality.

| New obstruction $(d_0,n_0,h,t)$ | Closed $(d,n)$ | Diagonal steps $q$ | Exact $M(d,n)$ |
|---|---|---:|---:|
| $(68,261,213,7)$ | $(114,307)$ | 46 | 306 |
| $(61,232,190,8)$ | $(101,272)$ | 40 | 271 |
| $(53,202,165,8)$ | $(88,237)$ | 35 | 236 |
| $(100,376,311,8)$ | $(163,439)$ | 63 | 438 |
| $(45,172,140,8)$ | $(75,202)$ | 30 | 201 |
| $(89,343,280,7)$ | $(150,404)$ | 61 | 403 |

For each row, $d=d_0+q$ and $n=n_0+q$. Hu, Hwang and Wang's diagonal inequality gives $M(d,n)\ge\min(n-1,h+1+2q)=n-1$. The singleton strategy gives the matching upper bound. Repeating the integer propagation with these six verified lower bounds proves every additional pair with $137n<369d$.

Exactly 125 of the 1,008 pairs lie strictly below 369/137, and each attains n−1. For d ≥ 511 the 27/10 theorem below covers the entire new range. The first ratio at which this calculation leaves an endpoint unresolved is 369/137 itself, with 367 ≤ M(137,369) ≤ 368.

The identity 369 × 486 − 137 × 1309 = 1 shows that any rational strictly between 1309/486 and 369/137 has denominator at least 486 + 137 = 623. Hence 1309/486 is the largest ratio below the strict boundary realized with d ≤ 510.

## The finite certificate for 35/13

The table starts with the counting lower bound, strengthened by evaluating the first query of each possible size. A first query of size \(k\) has \(\binom{n-k}{d}\) candidates on its negative branch and the complement on its positive branch. The larger branch is minimized where the negative count first crosses half of \(\binom nd\), or at the preceding size. The initialized table also applies the finite Hu–Hwang–Wang binomial bound. After each verified tuple, the table propagates three monotonic bounds and the stronger diagonal recurrence \(M(d,n)\ge\min(n-1,2+M(d-1,n-1))\). Hu–Hwang–Wang's Lemma 4 proves this even when an optimal first query could be a singleton. The other propagation steps use monotonicity in \(d\) and \(n\), and the singleton strategy \(M(d,n+1)\le1+M(d,n)\) for \(0<d<n\). [Hu, Hwang and Wang, Lemma 4 and Theorem 2](https://doi.org/10.1137/0602011) · [Leu, Lemmas 2.2–2.7](https://doi.org/10.1017/S1446181108000175)

The verifier represents a history by its remaining items and its positive pools. A negative answer removes the tested items. A singleton positive pool fixes its item as positive and removes every positive constraint that item already satisfies. A positive pool containing another positive pool supplies a redundant constraint. The remaining items are grouped by their memberships in the active positive pools. All choices of the number of tested items from every group cover all possible next queries, because permuting items within a group preserves the candidate family. Inclusion–exclusion counts exactly the remaining candidate subsets. In any fixed choice of counts from the other groups, the candidate count on the negative branch falls as the last group contributes more items, so a binary search skips choices that exceed the leaf capacity. The verifier drops queries with only one possible answer and rejects a choice only if a branch has too many candidates for its remaining height or is proved impossible by the recursive prefix search. At the prefix limit, each branch that still fits the lower bounds remains unresolved.

For conditional pruning, a positive in the intersection of all active pools suffices to satisfy the history. Restricting to such a subfamily allows one to fix that item or apply the positive-pair bound when the intersection has at least two items. The verifier also recognizes two disjoint pairs when each active positive pool contains one of the pairs. Restricting to both pairs being positive gives a residual lower bound of \(2+M(d-2,n-2)\). Indeed, the argument for the original positive-pair lemma survives the presence of another disjoint required positive pair. On a longest path omitting both members of the first pair, any terminal state must have both members positive by swap symmetry. Its sibling has the same property. Before the final test, one may take either of the siblings' candidate sets, drop one positive from the first pair and add a positive from the other candidate set. This hybrid still contains a positive in both pairs, and its earlier tests give the same answers as both siblings. This contradicts there being just two candidates at their parent. Therefore the first pair is touched on every longest path. Rename its members in each subtree at the first touching query and add one known positive to obtain a strategy that skips at least one test on every longest path. The second pair remains required and disjoint, so repeat the argument. [Hu, Hwang and Wang, Lemma 3](https://doi.org/10.1137/0602011)

For example, excluding height 310 at \((d,n)=(97,386)\), with a search prefix of depth 3, gives \(M(97,386)\ge311\). Applying the diagonal recurrence 74 times gives \(M(171,460)=459\). Similarly depth 6 excludes height 131 at \((42,162)\), establishing \(M(71,191)=190\), and depth 7 excludes height 167 at \((53,207)\), establishing \(M(91,245)=244\) at the inclusive boundary. The replay covers all 63,168 pairs with \(1\le d\le273\) and \(d<n\le\lfloor35d/13\rfloor\). The SHA-256 of the endpoint rows is `9a3f09d0b8846ccde66b33342de4bc591c2458e0511656da8bcfc7f3bdb54059`. The rows use `d,n,M(d,n)` in increasing order of `d`, with an LF after each row.

## The tail

Write \(n(d)=\lfloor35d/13\rfloor\) and \(W(d,n,q)=4^q\binom{n-q}{d-q}\). The finite binomial bound proves the result at \(n(d)\) whenever \(4W(d,n,q)>2^n\). Choose \(q=\lceil(4d-n)/3\rceil\), maximizing \(W\) since \(W(q+1)/W(q)=4(d-q)/(n-q)\) decreases with \(q\). The replay verifies this strict inequality for \(274\le d\le1105\). It also verifies \(W(832,2240,363)\ge 2^{2240}\). The Vandermonde inequality multiplies the weight by at least \(W(832,2240,363)\) upon adding the block. The equality \(n(d+832)=n(d)+2240\) then extends the strict inequality along every residue class modulo 832. Individual optimality at the endpoint implies individual optimality at all smaller populations above \(d\). [Riccio and Colbourn, Theorem 1.1](https://doi.org/10.11650/twjm/1500407300) · [Leu, Lemma 2.3](https://doi.org/10.1017/S1446181108000175)

## The 27/10 range for large d

For integers \(511\le d<n\) and \(10n\le27d\), individual testing is minimax and \(M(d,n)=n-1\). The calculation uses 30 endpoint checks and polynomial inequalities of degree at most seven.

The applicable verification contract and definitions are in the [registered problem statement](https://github.com/lefttosolve-bio/left-to-solve-biology/blob/ade2dd79adaad9a683cc1908712c9833b7b4b682/problems/group-testing-hu-hwang-wang-cutoff.json).

## Diagonal reduction

For \(0<q\le d<n\), Lemma 4 of Hu, Hwang and Wang gives

\[
M(d,n)\ge \min\{n-1,\;2q+M(d-q,n-q)\}.
\]

Riccio and Colbourn apply the binary decision-tree counting bound to the residual term. We apply a stronger bound that uses its first two OR queries. Individual testing gives the upper bound \(n-1\). Once an endpoint attains equality, Leu's Lemma 2.3 gives equality for every smaller \(n>d\) at the same \(d\). [Hu, Hwang and Wang, Lemma 4](https://doi.org/10.1137/0602011) · [Riccio and Colbourn, Theorem 1.1](https://doi.org/10.11650/twjm/1500407300) · [Leu, Lemmas 2.3 and 2.6](https://doi.org/10.1017/S1446181108000175)

## Lower bound from two OR queries

For integers \(r\ge80\), \(e\in\{1,2,3\}\), and \(s=4r+4+e\), any adaptive two-query prefix has an outcome consistent with at least \(\binom{s-4}{r}\) hypotheses. A tree with early leaves can pad the prefix with empty queries. Binary leaf capacity now gives

\[
M(r,s)\ge 2+\left\lceil\log_2\binom{s-4}{r}\right\rceil.
\]

Write \(f_j=\binom{s-j}{r}/\binom{s}{r}\) for the fraction of hypotheses that avoid a fixed \(j\)-set. It is nonincreasing in \(j\). Let \(k\) be the size of the first pool.

- If \(k\le2\), choose the negative first answer. A second pool with at most two new items then leaves a fraction of at least \(f_4\) on its negative branch. With at least three new items, its positive branch retains at least \(f_k-f_{k+3}\).
- If \(k\ge4\), choose the positive first answer. Its larger child after the second query retains at least \((1-f_4)/2\).
- If \(k=3\), choose the positive first answer. A second pool of size at least five leaves a fraction of at least \(1-f_3-f_5\) on its positive branch. For second pools of size at most four, let \(i\) denote the overlap with the first pool and \(j\) the number of items outside it. The negative and positive fractions after both queries are \(f_{i+j}-f_{3+j}\) and \(1-f_3-f_{i+j}+f_{3+j}\).

The verifier compares each lower bound with \(f_4\). In the last case, for each \((e,i,j)\) it finds a child that meets the bound for all integer \(r\ge80\). Each inequality has the form \(\sum_j c_j f_j\ge0\). Let \(K\) be the largest index and let \((x)_j=x(x-1)\cdots(x-j+1)\). Clearing the positive denominator \((s)_K\) gives the polynomial \(P(r)=\sum_j c_j(s-r)_j(s-j)_{K-j}\) of degree at most \(K\). For any integer \(t\ge0\), Newton's formula gives \(P(80+t)=\sum_{m=0}^K\binom{t}{m}\Delta^mP(80)\). The verifier checks the \(K+1\) initial differences for nonnegativity. [Exact verifier](#reproduce-the-two-computations)

## Thirty endpoints

For \(n=\lfloor27d/10\rfloor\), choose

\[
q=\left\lfloor\frac{4d-n+4}{3}\right\rfloor+1,\qquad
r=d-q,\qquad e=n-q-4-4r.
\]

Then \(e\in\{1,2,3\}\). The two lower bounds give \(M(d,n)=n-1\) whenever

\[
2^{2q+4}\binom{4r+e}{r}>2^n.
\tag{1}
\]

The strict comparison is equivalent to \(2q+2+\lceil\log_2\binom{4r+e}{r}\rceil\ge n-1\).

Increasing \(d\) by 30 increases \(n,q,r\) by 81, 13, and 17 respectively, and preserves \(e\). For fixed \(e\in\{1,2,3\}\),

\[
\frac{\binom{4(r+1)+e}{r+1}}{\binom{4r+e}{r}}
=\frac{4r+e+1}{r+1}\prod_{i=1}^{3}\frac{4r+e+i+1}{3r+e+i}
\ge \frac{4r+2}{r+1}\left(\frac{4r+7}{3r+6}\right)^3=A(r).
\]

Both factors in \(A(r)\) are increasing in \(r\). Incrementing \(d\) increases \(n\) by two or three and \(q\) by at most one, so \(r\) is nondecreasing. At \(d=511\), \(r=287\). The script checks \(A(287)^{17}\ge2^{55}\) by integer arithmetic and checks (1) at \(d=511,\ldots,540\). Each increase of 30 multiplies the left side of (1) by at least \(2^{26+55}=2^{81}\), which is the growth factor on the right. Induction on each of the 30 residue classes establishes (1) for all \(d\ge511\).

Run `node verify-tail.mjs` to reproduce the exact checks. The same method proves the infinite tails for \(409/152\) from \(d=195\), \(673/250\) from \(d=212\), and \(35/13\) from \(d=222\). Run `node verify-tail.mjs` with the numerator, denominator and starting \(d\) as its three arguments to reproduce those checks.

## Reproduce the two computations

Save the Python block as `verify_cutoff.py` and run `python3 -I verify_cutoff.py`. It checks the numeric obstruction data, including the earlier tuples from PR #92, before using their bounds. Save the JavaScript block as `verify-tail.mjs` and run `node verify-tail.mjs` for the separate 27/10 result. Both files use their respective standard libraries.

```python
from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb
from hashlib import sha256

# Earlier tuples transcribed from LTS biology target note #92 (43/16 and 269/100).
OLD_ANCHORS = [

    (7, 27, 20, 2), (8, 33, 24, 2), (9, 36, 27, 4), (10, 40, 30, 2),
    (11, 43, 33, 3), (11, 44, 33, 2), (12, 47, 36, 2), (13, 50, 39, 3),
    (13, 53, 40, 2), (14, 56, 43, 4), (14, 57, 43, 2), (15, 60, 46, 2),
    (16, 63, 49, 4), (16, 64, 49, 2), (17, 67, 52, 2), (17, 69, 53, 4),
    (19, 73, 58, 5), (20, 74, 60, 2), (21, 75, 62, 3), (22, 76, 64, 3),
    (23, 77, 66, 3), (18, 71, 55, 2), (18, 73, 56, 2), (19, 76, 59, 2),
    (20, 79, 62, 5), (21, 80, 64, 2), (22, 81, 66, 2), (23, 82, 68, 2),
    (24, 83, 70, 3), (25, 84, 72, 3), (26, 85, 74, 3), (19, 77, 59, 2),
    (20, 80, 62, 2), (21, 83, 65, 2), (22, 86, 68, 5), (22, 87, 68, 2),
    (22, 89, 69, 3), (24, 93, 74, 5), (23, 93, 72, 2), (24, 96, 75, 2),
    (25, 99, 78, 5), (25, 100, 78, 2), (26, 103, 81, 2), (27, 106, 84, 5),
    (27, 107, 84, 2), (26, 106, 82, 2), (25, 105, 80, 3), (24, 104, 78, 5),
    (19, 97, 66, 2), (27, 109, 85, 2), (28, 112, 88, 5), (28, 113, 88, 2),
    (27, 112, 86, 2), (26, 111, 84, 3), (23, 107, 77, 2), (29, 116, 91, 2),
    (30, 119, 94, 4), (31, 122, 97, 5), (32, 123, 99, 2), (33, 124, 101, 2),
    (34, 125, 103, 3), (35, 126, 105, 3), (36, 127, 107, 3), (37, 128, 109, 3),
    (30, 120, 94, 2), (31, 123, 97, 2), (31, 125, 98, 3), (33, 129, 103, 5),
    (34, 130, 105, 2), (35, 131, 107, 2), (36, 132, 109, 2), (37, 133, 111, 3),
    (38, 134, 113, 3), (39, 135, 115, 3), (40, 136, 117, 3), (32, 127, 100, 2),
    (32, 129, 101, 2), (33, 132, 104, 2), (34, 135, 107, 5), (34, 136, 107, 2),
    (35, 139, 110, 2), (36, 142, 113, 5), (36, 143, 113, 2), (35, 142, 111, 2),
    (34, 141, 109, 2), (33, 140, 107, 3), (36, 145, 114, 2), (37, 148, 117, 5),
    (37, 149, 117, 2), (36, 148, 115, 2), (35, 147, 113, 2), (34, 146, 111, 3),
    (31, 142, 104, 3), (38, 152, 120, 2), (39, 155, 123, 4), (40, 158, 126, 5),
    (41, 159, 128, 2), (42, 160, 130, 2), (43, 161, 132, 2), (44, 162, 134, 3),
    (45, 163, 136, 3), (46, 164, 138, 3), (47, 165, 140, 3), (39, 156, 123, 2),
    (40, 159, 126, 2), (40, 161, 127, 3), (42, 165, 132, 5), (41, 165, 130, 2),
    (42, 168, 133, 2), (43, 171, 136, 5), (43, 172, 136, 2), (44, 175, 139, 2),
    (44, 177, 140, 5), (45, 179, 142, 2), (44, 178, 140, 2), (43, 177, 138, 2),
    (42, 176, 136, 2), (41, 175, 134, 3), (38, 171, 127, 2), (35, 167, 120, 3),
    (45, 181, 143, 2), (46, 184, 146, 4), (47, 187, 149, 5), (48, 188, 151, 2),
    (49, 189, 153, 2), (50, 190, 155, 2), (51, 191, 157, 2), (52, 192, 159, 3),
    (53, 193, 161, 3), (54, 194, 163, 3), (55, 195, 165, 3), (46, 185, 146, 2),
    (47, 188, 149, 2), (48, 191, 152, 2), (49, 194, 155, 5), (49, 195, 155, 2),
    (49, 197, 156, 2), (50, 200, 159, 5), (50, 201, 159, 2), (51, 204, 162, 2),
    (52, 207, 165, 4), (52, 208, 165, 2), (53, 211, 168, 2), (53, 213, 169, 4),
    (55, 217, 174, 5), (54, 217, 172, 2), (55, 220, 175, 2), (56, 223, 178, 5),
    (56, 224, 178, 2), (57, 227, 181, 2), (57, 229, 182, 5), (58, 231, 184, 2),
    (58, 233, 185, 2), (59, 236, 188, 3), (59, 237, 188, 2), (60, 240, 191, 2),
    (61, 243, 194, 3), (62, 247, 197, 2), (62, 249, 198, 4), (63, 252, 201, 5),
    (63, 253, 201, 2), (64, 256, 204, 2), (65, 259, 207, 4), (65, 260, 207, 2),
    (66, 263, 210, 2), (66, 265, 211, 4), (67, 269, 214, 2), (68, 272, 217, 3),
    (69, 276, 220, 2), (70, 279, 223, 3), (71, 283, 226, 2), (71, 285, 227, 2),
    (72, 288, 230, 3), (73, 292, 233, 2), (74, 295, 236, 3), (75, 299, 239, 2),
    (75, 301, 240, 4), (76, 305, 243, 2), (77, 308, 246, 2), (79, 315, 252, 2),
    (80, 321, 256, 2), (81, 324, 259, 3), (82, 328, 262, 2), (83, 331, 265, 2),
    (84, 337, 269, 2), (86, 344, 275, 2), (88, 351, 281, 2), (90, 360, 288, 2),
    (92, 367, 294, 2), (93, 373, 298, 2), (29, 115, 91, 6), (32, 139, 105, 6),
    (27, 132, 93, 6), (38, 151, 120, 6), (45, 180, 143, 6), (27, 108, 85, 7),
    (36, 144, 114, 7),

    (71, 282, 226, 4), (76, 304, 243, 4), (78, 311, 249, 3), (79, 317, 253, 4),
    (82, 327, 262, 4), (83, 333, 266, 4), (85, 340, 272, 3), (87, 347, 278, 3),
    (88, 353, 282, 3), (89, 356, 285, 3), (91, 363, 291, 3), (92, 369, 295, 3),
    (94, 376, 301, 3), (96, 383, 307, 3), (97, 389, 311, 3), (98, 392, 314, 3),
    (100, 399, 320, 3), (101, 405, 324, 3), (103, 412, 330, 3), (105, 421, 337, 3),
    (107, 428, 343, 3), (109, 435, 349, 3), (113, 451, 362, 3), (114, 457, 366, 3),
    (17, 66, 52, 5), (26, 102, 81, 7), (35, 138, 110, 7), (42, 167, 133, 7),
    (43, 173, 137, 7), (49, 196, 156, 7), (51, 203, 162, 7), (52, 209, 166, 6),
    (56, 225, 179, 7), (58, 232, 185, 6), (60, 239, 191, 5), (61, 245, 195, 6),
    (65, 261, 208, 6), (67, 268, 214, 6), (69, 275, 220, 5), (73, 291, 233, 5),
    (74, 297, 237, 5),
    (33, 131, 104, 8),
]

NEW_ANCHORS = [
    (97, 386, 310, 3),
    (81, 321, 258, 4),
    (104, 415, 333, 2),
    (89, 351, 283, 3),
    (111, 444, 356, 2),
    (73, 286, 231, 4),
    (95, 379, 304, 3),
    (118, 473, 379, 2),
    (102, 408, 327, 3),
    (80, 315, 254, 4),
    (109, 437, 350, 2),
    (87, 344, 277, 4),
    (116, 466, 373, 2),
    (93, 372, 298, 3),
    (124, 496, 398, 1),
    (101, 402, 323, 3),
    (108, 431, 346, 3),
    (78, 308, 248, 4),
    (115, 460, 369, 2),
    (122, 489, 392, 2),
    (85, 337, 271, 4),
    (129, 518, 415, 1),
    (93, 367, 296, 4),
    (99, 395, 317, 3),
    (106, 424, 340, 3),
    (114, 454, 365, 2),
    (120, 482, 386, 2),
    (128, 512, 411, 2),
    (84, 331, 267, 4),
    (91, 360, 290, 4),
    (99, 390, 315, 4),
    (105, 418, 336, 3),
    (112, 447, 359, 3),
    (119, 476, 382, 2),
    (126, 505, 405, 2),
    (133, 534, 428, 2),
    (8, 30, 23, 2),
    (16, 60, 48, 4),
    (91, 355, 288, 4),
    (97, 383, 309, 4),
    (104, 412, 332, 3),
    (110, 440, 353, 3),
    (117, 469, 376, 3),
    (124, 498, 399, 2),
    (132, 528, 424, 2),
    (130, 521, 418, 2),
    (123, 492, 395, 3),
    (116, 463, 372, 3),
    (110, 435, 351, 3),
    (103, 406, 328, 4),
    (95, 376, 303, 4),
    (129, 515, 414, 2),
    (121, 485, 389, 3),
    (115, 457, 368, 3),
    (108, 428, 345, 4),
    (101, 399, 322, 4),
    (134, 537, 431, 2),
    (127, 508, 408, 3),
    (120, 479, 385, 3),
    (114, 451, 364, 4),
    (107, 422, 341, 4),
    (133, 531, 427, 3),
    (125, 501, 402, 3),
    (119, 473, 381, 4),
    (112, 444, 358, 4),
    (131, 524, 421, 3),
    (125, 496, 400, 3),
    (118, 467, 377, 4),
    (112, 439, 356, 4),
    (130, 518, 417, 3),
    (123, 489, 394, 4),
    (135, 540, 434, 3),
    (117, 461, 373, 4),
    (129, 512, 413, 4),
    (122, 483, 390, 4),
    (135, 535, 432, 4),
    (127, 505, 407, 4),
    (133, 528, 426, 4),
    (127, 500, 405, 4),
    (15, 54, 44, 4),
    (132, 522, 422, 4),
    (137, 544, 439, 4),
    (6, 23, 17, 2),
    (13, 47, 38, 4),
    (42, 162, 131, 6),
    (65, 256, 206, 5),
    (26, 97, 79, 6),
    (49, 191, 154, 6),
    (57, 221, 179, 6),
    (33, 126, 102, 6),
    (63, 249, 200, 6),
    (70, 278, 223, 6),
    (40, 155, 125, 6),
    (47, 184, 148, 6),
    (55, 214, 173, 6),
    (62, 243, 196, 6),
    (69, 272, 219, 6),
    (76, 301, 242, 6),
    (24, 90, 73, 6),
    (31, 119, 96, 6),
    (38, 148, 119, 7),
    (45, 177, 142, 7),
    (53, 207, 167, 7),
    (60, 236, 190, 6),
    (68, 266, 215, 6),
    (75, 295, 238, 6),
    (81, 323, 259, 6),
    (139, 557, 447, 4),
    (137, 550, 441, 4),
    (86, 345, 276, 6),
    (82, 319, 259, 6),
    (75, 290, 236, 6),
    (143, 573, 460, 4),
    (139, 557, 447, 5),
]

def ceil_log2(value):
    return (value - 1).bit_length()


def optimal_q(d, n):
    # W(q+1) / W(q) = 4(d-q)/(n-q), which decreases with q.
    return max(0, (4 * d - n + 2) // 3)


def weight(d, n):
    q = optimal_q(d, n)
    return comb(n - q, d - q) << (2 * q)


def endpoint(d, cutoff, strict=False):
    return (d * cutoff.numerator - int(strict)) // cutoff.denominator


def tail(cutoff):
    # Each complete residue class is extended by the same Vandermonde block.
    stride = cutoff.denominator
    while weight(stride, endpoint(stride, cutoff)) < 1 << endpoint(stride, cutoff):
        stride *= 2
        if stride > 32768:
            raise ValueError(f"No block at {cutoff} within stride 32768")
    run = 0
    for d in range(1, 20000):
        n = endpoint(d, cutoff)
        if weight(d, n) << 2 > 1 << n:
            run += 1
            if run == stride:
                return d + 1 - stride, stride
        else:
            run = 0
    raise ValueError("No complete run before d=20000")


def first_information(d, n, total):
    # A binomial ratio updates the negative count without computing comb repeatedly.
    negative, population = total, n
    while negative * 2 > total:
        previous = negative
        negative = negative * (population - d) // population
        population -= 1
    return 1 + ceil_log2(min(previous, total - negative))


def initialize(max_d, max_n):
    table = {}
    diagonal_seed = [ceil_log2(comb(c + c // 3, c // 3)) for c in range(max_n)]
    for n in range(2, max_n + 1):
        total = 1
        for d in range(1, min(n - 1, max_d) + 1):
            total = total * (n + 1 - d) // d
            q = optimal_q(d, n)
            information = min(n - 1, 2 * q + diagonal_seed[n - d]) if q else 0
            table[d, n] = max(information, first_information(d, n, total))
    return table


def update(table, max_d, max_n, first=2):
    # Use Leu 2.2, 2.5, 2.7 and the singleton upper bound
    # M(d,n+1) <= 1 + M(d,n) when 0 < d < n, by Leu 2.5.
    # The backwards pass spends one query per deleted item and feeds the next pass.
    while True:
        for n in range(first, max_n + 1):
            for d in range(1, min(n - 1, max_d) + 1):
                left = table.get((d, n - 1), 0)
                diagonal = table.get((d - 1, n - 1), 0)
                # Hu–Hwang–Wang, Lemma 4 (1981), is stronger than splitting
                # the first query into its singleton and nonsingleton cases.
                lower = max(left, table.get((d - 1, n), 0), min(n - 1, 2 + diagonal))
                if lower > table[d, n]:
                    table[d, n] = lower
        first = max_n + 1
        for n in range(max_n - 1, 1, -1):
            for d in range(1, min(n - 1, max_d) + 1):
                lower = table[d, n + 1] - 1
                if lower > table[d, n]:
                    table[d, n] = lower
                    first = n
        if first > max_n:
            return


def missing(table, max_d, cutoff, strict=False):
    return [(Fraction(n, d), d, n, table[d, n])
            for d in range(1, max_d + 1)
            for n in range(d + 1, endpoint(d, cutoff, strict) + 1)
            if table[d, n] < n - 1]


def insert(table, d, n, lower):
    pending = deque([(d, n, lower)])
    while pending:
        d, n, lower = pending.popleft()
        if lower <= table.get((d, n), lower):
            continue
        table[d, n] = lower
        pending.extend(((d, n + 1, lower), (d + 1, n, lower),
                        (d + 1, n + 1, min(n, lower + 2)), (d, n - 1, lower - 1)))


def prefix_obstruction(table, d, n, height, depth):
    """Membership-count search as in #92, with normalization and pair pruning."""

    @lru_cache(maxsize=50000)
    def choose(s, r):
        return comb(s, r) if 0 <= r <= s else 0

    def normalize(cells, r):
        active = 0
        for mask, size in cells:
            if size:
                active |= mask
        required = 1 << (max(mask for mask, size in cells).bit_length())
        if active != required - 1:
            return (), r
        support = [sum(1 << i for i, (mask, size) in enumerate(cells) if size and mask & b)
                   for b in (1 << j for j in range(active.bit_length()))]
        forced = 0
        for s in support:
            if s.bit_count() == 1:
                i = s.bit_length() - 1
                if cells[i][1] == 1:
                    forced |= 1 << i
        keep = []
        for j, s in enumerate(support):
            if s & forced:
                continue
            if any(j != k and s & t == t and (t != s or k < j)
                   for k, t in enumerate(support)):
                continue
            keep.append(j)
        merged = {}
        for i, (mask, size) in enumerate(cells):
            if size and not (forced >> i & 1):
                new_mask = sum((mask >> j & 1) << k for k, j in enumerate(keep))
                merged[new_mask] = merged.get(new_mask, 0) + size
        if not merged:
            return ((0, 0),), r - forced.bit_count()
        return tuple(sorted(merged.items())), r - forced.bit_count()

    @lru_cache(maxsize=50000)
    def count(cells, r):
        bits = max(mask for mask, _ in cells).bit_length()
        return sum((-1 if missed.bit_count() & 1 else 1)
                   * choose(sum(size for mask, size in cells if not (mask & missed)), r)
                   for missed in range(1 << bits))

    def pair_cut(cells, r, h):
        full = (1 << max(mask for mask, _ in cells).bit_length()) - 1
        s = sum(size for _, size in cells)
        if not full:
            return table.get((r, s), 0) > h
        # Restrict to a positive in the intersection of all constraints.
        common = next((size for mask, size in cells if mask == full), 0)
        if common and int(common >= 2) + table.get((r - 1, s - 1), 0) > h:
            return True
        # Two disjoint positive pairs can cover constraints with no common item.
        if r < 2 or 2 + table.get((r - 2, s - 2), 0) <= h:
            return False
        pairs = [(ma & mb, i, j)
                 for i, (ma, sa) in enumerate(cells) if ma
                 for j in range(i, len(cells))
                 if ma & (mb := cells[j][0]) and (i != j or sa >= 2)]
        for index, (first, i, j) in enumerate(pairs):
            for second, k, l in pairs[index:]:
                if first | second != full:
                    continue
                usages = (i, j, k, l)
                if all(usages.count(x) <= cells[x][1] for x in usages):
                    return True
        return False

    @lru_cache(maxsize=50000)
    def blocked(cells, r, h, levels):
        total = count(cells, r)
        if total <= 1:
            return False
        if total > 1 << h or pair_cut(cells, r, h):
            return True
        if not levels or total <= 1 << max(0, h - levels):
            return False
        largest = max(range(len(cells)), key=lambda i: cells[i][1])
        rest = [i for i in range(len(cells)) if i != largest]
        masks = [mask for mask, _ in cells]
        sizes = [size for _, size in cells]
        extra_bit = 1 << max(masks).bit_length()
        capacity = 1 << (h - 1)
        left = sizes.copy()
        for counts in product(*(range(sizes[i] + 1) for i in rest)):
            for i, amount in zip(rest, counts):
                left[i] = sizes[i] - amount

            def avoiding(k):
                left[largest] = sizes[largest] - k
                return count(tuple(zip(masks, left)), r)

            lo, hi = 0, sizes[largest]
            while lo < hi:
                mid = (lo + hi) // 2
                if avoiding(mid) > capacity:
                    lo = mid + 1
                else:
                    hi = mid
            for k in range(lo, sizes[largest] + 1):
                no = avoiding(k)
                if total - no > capacity:
                    break
                if no > capacity or no in (0, total):
                    continue
                negative, r_no = normalize(tuple(zip(masks, left)), r)
                positive, r_yes = normalize(tuple(zip(masks, left)) + tuple(
                    (mask | extra_bit, size - remains)
                    for mask, size, remains in zip(masks, sizes, left)), r)
                if negative and blocked(negative, r_no, h - 1, levels - 1):
                    continue
                if positive and blocked(positive, r_yes, h - 1, levels - 1):
                    continue
                return False
        return True

    return blocked(((0, n),), d, height, depth)




def verify():
    cutoff = Fraction(35, 13)
    first, period = tail(cutoff)
    assert (first, period) == (274, 832)
    limit = first - 1
    last = max(endpoint(limit, cutoff), 457)
    table = initialize(limit, last)
    update(table, limit, last)
    for d, n, height, depth in OLD_ANCHORS + NEW_ANCHORS:
        if not (0 < d < n and 0 <= depth <= height <= n-2):
            raise ValueError('invalid tuple')
        if (d, n) in table and table[d, n] <= height:
            if not prefix_obstruction(table, d, n, height, depth):
                raise ValueError(('unverified obstruction', d, n, height, depth))
            insert(table, d, n, height+1)
    for d in range(1, first):
        for n in range(d+1, endpoint(d, cutoff)+1):
            if table[d, n] != n-1:
                raise ValueError(('unproved instance', d, n))
    rows = ''.join(f'{d},{endpoint(d,cutoff)},{table[d,endpoint(d,cutoff)]}\n' for d in range(1, first))
    digest = sha256(rows.encode()).hexdigest()
    if digest != '9a3f09d0b8846ccde66b33342de4bc591c2458e0511656da8bcfc7f3bdb54059':
        raise ValueError('endpoint digest differs')
    print('35/13 inclusive, 63168 finite pairs, periodic tail from d=274:', digest)
    return table


EXTENSION_BOUNDARY = Fraction(369, 137)
EXTENSION_ROWS = [(68, 261, 213, 7), (61, 232, 190, 8), (53, 202, 165, 8),
                  (100, 376, 311, 8), (45, 172, 140, 8), (89, 343, 280, 7)]


def verify_extension(verified):
    """Use only the original certificate and earlier rows in this replay."""
    limit = 510
    last = 27 * limit // 10
    table = initialize(limit, last)
    for a, b, height, _ in OLD_ANCHORS + NEW_ANCHORS:
        if verified.get((a, b), 0) <= height:
            raise ValueError(('source row not established by original replay', a, b, height))
        table[a, b] = max(table[a, b], height + 1)

    band = []
    for d in range(1, limit + 1):
        old = 35 * d // 13
        table[d, old] = old - 1
        for n in range(old + 1, 27 * d // 10 + 1):
            band.append((Fraction(n, d), d, n))
            q = (4 * d - n + 4) // 3 + 1
            r = d - q
            e = n - q - 4 - 4 * r
            if q >= 0 and r >= 80 and e in (1, 2, 3):
                lower = min(n - 1, 2 * q + 2 + ceil_log2(comb(4 * r + e, r)))
                table[d, n] = max(table[d, n], lower)
    update(table, limit, last)
    band.sort()
    if len(band) != 1008:
        raise ValueError('incorrect finite band')
    for a, b, height, depth in EXTENSION_ROWS:
        if not (0 < a < b and table[a, b] <= height < b - 1):
            raise ValueError(('unexpected input bound', a, b))
        if not prefix_obstruction(table, a, b, height, depth):
            raise ValueError(('height not ruled out', a, b, height, depth))
        insert(table, a, b, height + 1)
        if (a, b) == (68, 261) and table[114, 307] != 306:
            raise ValueError('diagonal lift did not establish M(114,307)=306')

    holes = [(ratio, d, n) for ratio, d, n in band if table[d, n] < n - 1]
    if not holes or holes[0][0] != EXTENSION_BOUNDARY:
        raise ValueError(('unexpected boundary', holes[:1]))
    boundary, d0, n0 = holes[0]
    predecessor = max(Fraction((boundary.numerator * d - 1) // boundary.denominator, d)
                      for d in range(1, limit + 1))
    closed = sum(ratio < boundary for ratio, _, _ in band)
    remaining = [(d, n) for _, d, n in holes if n == 27 * d // 10]
    print('M(114,307) =', table[114, 307])
    print('uniform strict cutoff', boundary, 'inclusive cutoff', predecessor)
    print('new pairs below boundary', closed, 'of', len(band), 'in the finite band')
    print('first unclosed endpoint and lower bound', (d0, n0, table[d0, n0]))
    print('unclosed endpoints for the inclusive 27/10 target', len(remaining))


if __name__ == '__main__':
    verify_extension(verify())
```

```javascript
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

export const minimumResidual = 80;

function falling(n, k) {
    let value = 1n;
    for (let i = 0; i < k; i++) {
        value *= BigInt(n - i);
    }
    return value;
}

function choose(n, k) {
    let value = 1n;
    for (let i = 1; i <= k; i++) {
        value = value * BigInt(n - k + i) / BigInt(i);
    }
    return value;
}

// Each [coefficient, j] represents coefficient times the fraction of
// samples that avoid a fixed j-set. Clear the common denominator (s)_K.
function nonnegative(terms, e) {
    const degree = Math.max(...terms.map(([, j]) => j));
    const polynomial = r => {
        const s = 4 * r + 4 + e;
        return terms.reduce((value, [coefficient, j]) =>
            value + BigInt(coefficient) * falling(s - r, j) * falling(s - j, degree - j), 0n);
    };
    let differences = Array.from({ length: degree + 1 }, (_, i) =>
        polynomial(minimumResidual + i));
    // Newton's formula in the binomial basis proves the sign for every
    // integer r >= minimumResidual once all initial differences are >= 0.
    while (differences.length > 0) {
        if (differences[0] < 0n) return false;
        differences = differences.slice(1).map((value, i) => value - differences[i]);
    }
    return true;
}

export function verifyTwoQueryBound() {
    for (let e = 1; e <= 3; e++) {
        // First test has k <= 2 items, second test takes >= 3 new items.
        for (let k = 0; k <= 2; k++) {
            assert(nonnegative([[1, k], [-1, k + 3], [-1, 4]], e), `small pool, e=${e}, k=${k}`);
        }
        // First test has >= 4 items and its positive child is large.
        assert(nonnegative([[1, 0], [-3, 4]], e), `large pool, e=${e}`);
        // The positive first-pool branch for k = 3 and a second pool of size >= 5.
        assert(nonnegative([[1, 0], [-1, 3], [-1, 5], [-1, 4]], e), `large second pool, e=${e}`);
        // Otherwise classify the second pool by intersection i and outside size j.
        for (let i = 0; i <= 3; i++) {
            for (let j = 0; j + i <= 4; j++) {
                const t = i + j;
                const no = [[1, t], [-1, 3 + j], [-1, 4]];
                const yes = [[1, 0], [-1, 3], [-1, t], [1, 3 + j], [-1, 4]];
                assert(nonnegative(no, e) || nonnegative(yes, e), `e=${e}, i=${i}, j=${j}`);
            }
        }
    }
}

function residual(d, n) {
    const q = Math.floor((4 * d - n + 4) / 3) + 1;
    const r = d - q;
    const e = n - q - 4 - 4 * r;
    return { q, r, e };
}

function tailComparison(d, n) {
    const { q, r, e } = residual(d, n);
    if (q < 0 || r < minimumResidual || e < 1 || e > 3) return false;
    const weight = choose(4 * r + e, r) << BigInt(2 * q + 4);
    return weight > (1n << BigInt(n));
}

export function verifyTail(numerator, denominator, first) {
    assert(denominator > 0 && numerator >= 2 * denominator && numerator < 3 * denominator);
    verifyTwoQueryBound();
    const period = 3 * denominator;
    const sampleIncrement = 3 * numerator;
    const qIncrement = 4 * denominator - numerator;
    const residualIncrement = numerator - denominator;
    const compareShift = sampleIncrement - 2 * qIncrement;
    const startSample = Math.floor(numerator * first / denominator);
    const { r } = residual(first, startSample);
    const baseNumerator = BigInt(4 * r + 2) * BigInt(4 * r + 7) ** 3n;
    const baseDenominator = BigInt(r + 1) * BigInt(3 * r + 6) ** 3n;
    assert(baseNumerator ** BigInt(residualIncrement) >=
        (baseDenominator ** BigInt(residualIncrement) << BigInt(compareShift)));
    for (let d = first; d < first + period; d++) {
        const n = Math.floor(numerator * d / denominator);
        assert(tailComparison(d, n), `base comparison failed for d=${d}, n=${n}`);
    }
    return { numerator, denominator, first, period, baseEnd: first + period - 1 };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const args = process.argv.slice(2);
    assert(args.length === 0 || args.length === 3);
    const [numerator, denominator, first] = args.length ? args.map(Number) : [27, 10, 511];
    console.log(JSON.stringify(verifyTail(numerator, denominator, first)));
}
```
