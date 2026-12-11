# The exact 14-leaf tanglegram maximum and bounds at 18 and 63 leaves

| Leaves | Certified conclusion | How it was checked |
|---:|---|---|
| 14 | **γ(14) = 34** | Universal upper bound over all pairs of rooted binary trees and all matchings, plus an attaining witness |
| 18 | **62 ≤ γ(18) ≤ 63** | Stronger universal upper bound with an independent check of the earlier 62-crossing witness |
| 63 | **γ(63) ≥ 906** | One explicit 7-by-9 construction with minimum crossing number exactly 906, improving the previous witness of 889 |

The quantity in `claim.json` is the maximum over **all** 14-leaf tanglegrams. The standard-library program checks all three results before printing its final interval `[34,34]`. Run `python3 -I run.py`. At 18 and 63 leaves the displayed bounds and the numerical value of each witness have the distinct meanings shown in the table. [Registered problem](https://lefttosolve.com/biology/p/tanglegram-maximum-crossing-number).

## Fourteen leaves

### Converting crossings to agreement

For each pair of matched leaf labels, enter its sign in a matrix at its left and right lowest common ancestors. The sign is positive if the fixed leaf orders agree and negative if they disagree. Swapping the children at either ancestor negates the contribution. Thus, with row and column signs (x,y), the agreement minus crossings is (x^\mathsf{T}Ay), and the crossing count is ((91-x^\mathsf{T}Ay)/2). For any row signs, the maximum over column signs is the sum of absolute column scores. A tanglegram of crossing number at least 35 would have maximum agreement at most (91-2\cdot35=21). [Signed-matrix formulation](https://arxiv.org/abs/2307.04309)

### Screening the shapes

The code generates all 2,179 unordered rooted full binary shapes with 14 leaves, starting with the one-leaf tree. For each desired size it joins pairs of smaller shapes whose leaf counts sum to that size. Equal-sized children are enumerated as an unordered pair with repetition.

Contract each cherry that is common to both trees under the matching to one leaf of weight two. Other leaves have weight one. Its internal pair crosses zero times in a minimizing layout and contributes one to maximum agreement. Any pair of distinct contracted leaves gives the product of their weights in signed contributions, because its original constituent leaf pairs share both ancestors and both relative orders. Light cherries are sibling pairs of weight-one leaves in the contracted trees. There is no common light cherry after all common cherries have been contracted.

Fix a right noncherry split. Colour the leaves in its two children red or blue and leave other leaves unmarked. At a left split, the column coefficient is the signed determinant of its two child colour-weight vectors. If their gcds are (g_1,g_2) and their parent's gcd is (g), then the absolute determinant is at least (g_1+g_2-g). For parallel child vectors, (g=g_1+g_2), including the zero vector with gcd zero. Otherwise the determinant is a nonzero multiple of (g_1g_2\geq g_1+g_2-1), and (g\geq1). Summing over the left tree gives a lower bound (r+b-\gcd(r,b)) on total absolute coefficient mass for red and blue weights (r,b).

Let (w(k)) be the expectation of the absolute sum of (k) independent fair signs. A signed coefficient of magnitude (jd) can be replaced by (j) independent signed coefficients of magnitude (d) when seeking a lower bound on expected absolute score. Conditional on the other signs, the convex absolute-value function lies below its chord between the two extremes, and the two distributions have the same mean. Also (w(k)) is nondecreasing. These facts give the unweighted initial shape screen, by taking independent fair signs at all opposite internal vertices. The screen leaves 1,597 shapes at agreement cutoff 21.

The weighted screen chooses each possible set of common cherries and deduplicates the resulting coloured shapes. An opposite light cherry has one unit entry and lies in exactly one noncherry column. Randomize all opposite noncherry signs first, then choose each opposite light cherry sign to align its unit entry with the rest of that column. Each right light cherry column contributes one independently after optimizing its right sign. Adding the contracted cherries gives one more each. For a noncherry split with weights (r,b) and (z) opposite light cherries assigned to it, a lower bound on its expected optimized score is

\[
 z+d\, w\!\left(\left\lceil\frac{r+b-\gcd(r,b)-z}{d}\right\rceil\right).
\]

Here (d) has a factor two for each child consisting entirely of heavy leaves. All coefficients are divisible by (d), and (z=0) when (d>1). Each assigned light cherry uses a light endpoint in each child, so (z) is at most the smaller child light count. The dynamic program adds split bounds under the constraint that the assigned counts sum to the total opposite light cherry count. It allows endpoint reuse across different columns, a relaxation. Apply this bound in both directions. [Weighted determinant screen](https://github.com/lefttosolve-bio/left-to-solve-biology/blob/898a83e1fbd342d8f3b2d0c008c4b3f2fdcc8362/notes/tanglegram-maximum-crossing-number/t-choudhury-2.md)

### Exact per-column expectation

For each remaining coloured shape pair, retain the red and blue counts of light and heavy leaves separately at each split. Recursively distribute those four counts between the opposite child subtrees. Each resulting profile records the multiset of absolute noncherry coefficients and the number (k) of opposite light cherries with one leaf of each colour. The base cases are an absent colour, which gives zero contributions, and a light cherry with both colours, which contributes one unit. At all other splits the recursion combines the child profiles and adds the determinant magnitude if nonzero.

The (k) in a profile is the actual number of optimizable light cherry rows in that column. All (k) can be optimized, so the exact expectation for the profile is (k+\mathbb E|\sum_i a_i\epsilon_i|), where (a_i) are the noncherry magnitudes and (epsilon_i) are independent fair signs. The code counts signed sums explicitly and minimizes separately for each (k). Then it adds the column minima with the same count constraint, permitting independent colour placements at each column. Every actual matching supplies one feasible set of profiles, so the resulting lower bound cannot exceed its maximum agreement. Testing both directions is valid because the crossing number is symmetric in the two trees. All expectations are scaled by (2^{14}), making the arithmetic exact. [Earlier column-profile sieve](https://github.com/lefttosolve-bio/left-to-solve-biology/blob/815c82f19ce6b6754524d95f2db80fed55488109/notes/tanglegram-maximum-crossing-number/t-choudhury-3.md)

| Common cherries | Ordinary shape pairs after weighted screen | Distinct coloured shape pairs after weighted screen | After exact column screen |
|---:|---:|---:|---:|
| 0 | 39,003 | 39,003 | 0 |
| 1 | 28,714 | 161,568 | 0 |
| 2 | 12,711 | 117,016 | 0 |
| 3 | 2,904 | 18,841 | 0 |
| 4 | 195 | 393 | 0 |
| 5, 6, 7 | 0 each | 0 each | 0 each |

The replay checks these counts and prints SHA-256 digests of the sorted coloured pairs for all eight common-cherry counts. No tanglegram can have maximum agreement at most 21, so every tanglegram with 14 leaves has crossing number at most 34.

### Attainment

The replay checks the witness from [theopavlove's PR #15 at commit `6231932`](https://github.com/lefttosolve-bio/left-to-solve-biology/blob/6231932faabf25a4b5b0867393c810590a76b6c4/evidence/tanglegram-maximum-crossing-number/theopavlove-3/run.py). It prints the two labelled trees, the identity matching and one minimizing order on each side. The program generates layouts literally and encodes the relative order of every leaf pair in a bit mask. The population count of the XOR of two masks is the number of crossing pairs. Simultaneously reversing both leaf orders preserves the cost, so the left root order can be fixed. The resulting 33,554,432 layout pairs have minimum 34. A four-leaf control gives one crossing.

Contributor [@TheBeems](https://github.com/TheBeems), with AI assistance in derivation, implementation and verification. The shape computation adapts t-choudhury's PRs #129 and #130, preserving attribution under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The separate layout enumeration checks the earlier witness from theopavlove.

## Eighteen leaves

The earlier interval was [62,64]. The 62-crossing witness is from [PR #95](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/95); the earlier upper bound and weighted-cherry method are from [PR #129](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/129). A crossing number of 64 would require a maximum agreement of at most 25, since there are 153 leaf pairs. As at 14 leaves, the exact number of independently optimizable exclusive cherry rows is determined by the colouring of each column. The earlier unweighted and weighted reductions provide the first screen. [PR #128](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/128) · [PR #130](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/130).

### Complete shape sieve

The first sieve uses the earlier determinant inequality. At a right split of red weight $r$ and blue weight $b$, the left determinant magnitudes sum to at least $r+b-\gcd(r,b)$. At a left split with child vector gcds $g_1,g_2$ and parent gcd $g$, the determinant magnitude is at least $g_1+g_2-g$. This follows by scaling the two nonzero child vectors by their gcds. If their determinant is zero, the primitive vectors agree and $g=g_1+g_2$. If the determinant is nonzero, its absolute value is at least $g_1g_2\ge g_1+g_2-1$. A child with both counts zero contributes zero and leaves the other child's gcd unchanged. The inequalities telescope to the right split bound.

If one right child has only heavy leaves its coefficients carry a factor of two. Use the product $d$ of these factors from the two children. If $z$ exclusive left cherry rows are removed from the column, the remaining magnitudes sum to at least $r+b-\gcd(r,b)-z$. `weak_scores` uses the lower bound

$$z+d\,w\bigl(\lceil(r+b-\gcd(r,b)-z)/d\rceil\bigr),\qquad w(t)=\mathbb E\left|\sum_{i=1}^t\varepsilon_i\right|.$$

Conditional on all other signs, replacing a signed coefficient of absolute value $jd$ by a sum of $j$ independent signs of magnitude $d$ cannot increase the convex absolute-value expectation. This follows by comparing with the chord between the two extremes. Also $w$ is nondecreasing. Allocating the opposite exclusive cherries among noncherry right columns, independently subject to the capacity of each split, gives a lower bound for each orientation of the two shapes. The first unweighted sieve uses the same inequality directly before contracting cherries and without optimizing left exclusive cherries. The verifier generates every unordered rooted binary shape by its two child sizes and then by its pair of child shapes. It tries every choice of common-cherry locations separately on each side and filters a pair only when at least one orientation certifies $G>25$.

The exact second sieve loops over the surviving pairs, including each placement of the single common cherry for the one-common cases. For a fixed column, `profiles` enumerates attainable pairs consisting of the multiset of nonzero noncherry determinant magnitudes and the **exact count** $k$ of bichromatic left light-light cherries. The recursion distributes the red and blue weights between the child subtrees and adds the parent's determinant. A heavy leaf can carry a single colour of total weight two or be uncoloured. At a light-light cherry with opposite colours, increment $k$ without inserting its unit coefficient in the multiset. The minimum score for each feasible $k$ is taken over these profiles.

Finally, the allocation recursion on the right tree enforces endpoint capacity across nested splits. If $i,j$ exclusive cherries have both endpoints in the respective children, and the children have $a,b$ light leaves, a further $k$ cherries spanning this split need $k\le\min(a-2i,b-2j)$. A light-light right cherry can span none, since that would produce an additional common cherry. The recursion adds the column minima with these capacities and requires the total number of exclusive cherries present in the left shape. Every real matching supplies a feasible assignment in the recursion. Taking independent minima across columns gives a lower bound. The computed lower bound exceeds 25 for at least one orientation of every candidate, proving the upper bound 63. No matchings need to be enumerated.

The lower-witness routine enumerates every left layout modulo simultaneous reversal while optimizing right signs column by column. It checks both orientations of the explicit pair. All arithmetic in both bounds is exact. Expectations are represented as integers scaled by $2^{18}$.

## Sixty-three leaves

Label a cell of a 7-by-9 rectangle by `9*i+j` with `0 <= i < 7` and `0 <= j < 9`. The left macro tree groups cells by row. Its seven leaves carry nine-leaf trees, one for each row. The right macro tree groups cells by column, with a different seven-leaf tree attached to each of its nine leaves. The matching is the identity on the 63 labels. Both macro trees and all sixteen local trees are given explicitly in `run.py`. This extends the product idea used in [PR #184](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/184) by choosing the local trees separately. The previous explicit 63-leaf example certifies 889. [PR #213](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/213).

Pairs in different rows and different columns give exactly 756 crossings in every layout. For each of the 21 row pairs and 36 column pairs, the two opposite diagonals of the resulting four cells have opposite crossing status. For pairs in one row, optimizing the seven local trees for each possible order of the column macro tree gives a minimum of 90. For pairs in one column, the corresponding minimum is 60. These two optimizations involve disjoint sets of flips and their minima can be attained simultaneously. Thus the crossing number is 756 + 90 + 60 = 906.

The standalone verifier checks this by a second method. It builds the signed ancestor matrix from all 1,953 labelled pairs. Each nonzero connected component is optimized by fixing signs on its smaller side, up to simultaneous negation, and maximizing the opposite signs individually. The exact maximum total agreement is 141. The verifier constructs the realizing leaf orders and independently recounts their 906 inversions. The result is a lower bound for the 63-leaf maximum.
