# Crossing numbers for tanglegrams with 21 and 23 leaves

We improve the bounds on the maximum of the minimum number of crossings over all rooted binary tanglegrams of the given size. All matchings in the examples pair equal labels. The following results address the [registered problem](https://lefttosolve.com/biology/p/tanglegram-maximum-crossing-number).

| Leaves | Earlier bounds | Bounds with this submission | New result |
| --- | --- | --- | --- |
| 21 | 85 to 89 | 85 to 87 | A universal upper bound |
| 23 | 100 to 109 | 102 to 109 | Two witnesses and a restricted maximum |

At 21 leaves the attaining example for the lower bound comes from [#256](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/256) and the earlier upper bound from [#130](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/130). At 23 leaves we improve the 100 of [#135](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/135). The upper bound of 109 comes from [#307](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/307), and is used here for comparison only. Both unrestricted maxima remain open.

Run `python3 -I run.py` with assertions enabled and NumPy installed. The last line and `claim.json` give **[102,102] for the minimum of the first 23-leaf example**. The second example has the same minimum. Before printing that line the program also checks the 21-leaf result and the restricted upper bound below. Every calculation uses integers.

## Two witnesses at 23 leaves

For an ordered pair of matched labels the relative order on a side is controlled by one sign, that of the lowest common ancestor. Add the product of the two reference order signs to the entry for that pair of ancestors, once per unordered pair of labels. Then for internal flip vectors $x,y$ the agreement minus disagreement score is $x^T M y$. All signs can be chosen independently. The best right signs for a fixed left vector give the sum of absolute column scores. Simultaneous reversal fixes the score, so we may fix one left sign. The verifier checks the labels, generates every one of the $2^{21}$ remaining choices in chunks and obtains a maximum score of 49 in each example. This gives $(253-49)/2=102$ crossings. These arguments use the signed formulation of [Czabarka, Liu and Székely](https://arxiv.org/abs/2307.04309). The program emits the Newick trees and matching for each example.

The first example realizes the optimum in the following family. Use four row groups on the left and six column groups on the right, with an arbitrary binary top tree on each side and independently chosen binary subtrees inside the groups. There is one matched label per cell except for one missing cell. This extends the rectangular constructions of [#256](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/256) and the incomplete grids in [#329](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/329). We obtained the first example by the profile search described below. An extension search from [#320](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/320) supplied another example scoring 102, omitted from the verifier.

The second displayed example starts from the 24-leaf witness in #256 by deleting label 9, renumbering and then modifying the trees by simulated annealing. Only the final labeled trees matter for the proof. Neither side has three six-leaf clades, as required on the row side of every grid in the stated class. This rules out membership even after exchanging the two trees or relabeling.

## Why this grid family cannot exceed 102

Fix the two top layouts. Each complete two-by-two rectangle has two diagonal pairs with opposite scores. These cancel. A rectangle containing the missing cell has just one such pair. The resulting signed sum factors into the two imbalances of the missing row and missing column, up to a global sign. Indeed the sign for a surviving diagonal is minus the product of the order signs comparing that row and column with the other row and column. An imbalance is the number of groups before a specified group minus the number after. Reversing a whole top order changes the sign of this sum while preserving all optimized within-group scores. Its maximum contribution is thus the product of the absolute imbalances.

Pairs in one row are handled by optimizing that row's own subtree against the top column order. Likewise optimize each column subtree against the top row order. For a fixed opposite order the score of a subtree with child label sets $B,C$ is the sum of both child scores plus the absolute difference between the counts of $B$-before-$C$ and $C$-before-$B$ pairs. This follows by choosing the flip of the root of that subtree. The resulting vector over all opposite orders is its profile.

The verifier generates all unlabeled top shapes by recursive splitting and labels leaves in reference order. All labelings are covered by choosing the missing positions and arbitrary labeled attachments. The generator of orders fixes the root flip since full reversal preserves all profiles and absolute imbalances. For an attachment with label set encoded by mask $a$, enumerate all proper submasks $b$ with $b>\lfloor a/2\rfloor$. This chooses the side containing the highest set bit once for every unordered split. Starting from a zero profile for a single leaf, the recurrence above therefore generates all profiles. Duplicates are immaterial. A profile greater than or equal to another in every coordinate can be discarded when minimizing the largest agreement. Replacing it by the smaller profile can only help.

For each row top shape and hole position there are five full column attachments and one incomplete one. Sum their profiles, considering multisets for the five interchangeable full columns. Group coordinates by absolute row imbalance 1 or 3 and keep the largest sum in each group. Use −1000 for an empty group, which keeps its value below every feasible score even after adding the imbalance product. Coordinatewise pruning leaves five pairs $(i,j)$, listed in the code.

If the minimum crossing number were at least 103, the maximum agreement score would be at most 47. For a fixed column order with absolute hole imbalance $q$, the sum of its four row profiles must then be at most
$$
47-\max(i+q,j+3q).
$$
For each of six column shapes, six missing positions and five retained pairs we test this vector constraint. Subtract the incomplete profile. If the remaining coordinate sum is less than three times the smallest full-profile sum, this case fails. Otherwise the excess is an upper bound on the amount by which any one full-profile sum can exceed the smallest. Try all unordered pairs of surviving full profiles with repetition and check the remaining capacity against every possible third. All cases fail. Thus the maximum over this family is exactly 102.

All array entries here are signed 64-bit integers. A layout score sums at most 253 unit pair contributions. There are at most 16 opposite orders in a profile, and even including the empty-group marker all intermediate profile and budget magnitudes are below 100,000. The separate 21-leaf proof uses Python integers.

## A universal crossing bound for tanglegrams on 21 leaves

**Every size-21 tanglegram has a layout with at most 87 crossings.** The interval [85, 87] encloses the unrestricted maximum γ(21) in the [problem](https://lefttosolve.com/biology/p/tanglegram-maximum-crossing-number). The upper endpoint improves 89 from [t-choudhury's #130](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/130). The lower endpoint comes from [Darby Bailey's #256](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/256). The exact value remains open.

The 21-leaf portion uses Python integer arithmetic. It prints the Newick trees, matching, intermediate counts and the bounds 85 and 87 before the 23-leaf calculation.

The key size-specific simplification concerns the intersection of the first children of the two roots. A counterexample must have a small determinant there. The code checks a strict bound that forces the intersection size to be the nearest integer to the product of the child sizes divided by 21. This enables a reciprocal test for every pair of shapes. Three pairs remain after the subsequent projection tests. All their matchings are excluded below.

### 1. Signs and the witness

Give each matched pair of leaves one common label. Start with any child orders. For the left vertex with child label sets A,B and the right vertex with child sets C,D define

    M[i,j] = |A∩C| |B∩D| − |A∩D| |B∩C|.

The two products count agreements and disagreements among pairs of labels with precisely these two lowest common ancestors. Flipping either vertex negates its term. Every pair of labels occurs once, so the maximum signed score S satisfies

    S = max_{x,y} xᵀ M y = max_x ∑_j |(xᵀ M)_j| = 210 − 2 crt(T).

Here x,y are arbitrary sign vectors on the internal vertices. For the middle equality, optimize each right sign separately. A counterexample to the upper bound would have crt(T) ≥ 88 and hence S ≤ 34.

For the example in `lower_witness`, the code checks that the two trees each contain labels 0 through 20 exactly once. It forms signed sums of the first ten rows of M and of the last ten separately, then adds all pairs of sums. Keeping the first 512 of the 1,024 first-half choices fixes one sign positive. Global negation preserves the absolute sum. All 2¹⁹ relevant layouts give maximum S = 40, proving crt(T) = 85.

### 2. A lower bound on S

A cherry is an internal vertex with two leaf children. A left cherry row consists of a single ±1 and zeros. Choose independent uniform signs on noncherry left rows, optimize the right signs, then choose each left cherry sign to contribute +1. The expected total is at most S. We also use the reversed test with left and right exchanged.

For a right column color the two child leaf sets red and blue. Ignore all other labels. Let z be the number of left cherries with one leaf of each color. Let A list the nonzero absolute entries at all other left vertices except cherries. The column contributes in expectation

    z + F_A(0),       F_A(t) = E|t + ∑_i A_i ε_i|,

where the ε_i are independent uniform signs. A right cherry contributes one in all cases, including a common cherry. Expectations add without assuming independence between columns. If a left vertex has R red and B blue descendants of which r,b respectively are in its first child, its magnitude is |rB−bR|. Removing uncolored leaves and suppressing vertices with only one remaining child preserves every nonzero determinant.

The routine `curve` counts signed sums by adding both signs of each entry. For a symmetric integer signed sum X, the first forward difference of E|t+X| at zero is Pr(X=0), and each next difference increases by twice the mass at −t−1. This follows by taking differences of the two linear pieces of the absolute value. Thus curves through the sum of the coefficients are calculated exactly, scaled by 2²¹. There are at most 20 signs. The routine `mean` conditions on the largest coefficient, which itself gives the expectation if it dominates the sum of all the others.

At a fixed state `retain` may replace a list B by A when F_A(t) ≤ F_B(t) for all integers t. Further entries contribute an independent integer shift. Conditioning on that shift preserves the inequality. The comparison only needs nonnegative t through the sum of A, by symmetry and because beyond that point F_A(t) = t ≤ F_B(t). Candidates are processed by increasing sum, so both stored curves cover the comparison. Cache limits only cause recomputation.

### 3. Generating all shapes and restricting the root overlap

For a subtree U on the column side let P_U(k) be the free lower bound on its total expected contribution when its leaves contain k whole opposite cherries. The leaf costs zero. A cherry costs one for k = 0 or 1. At a split into subtrees a,b of sizes n,m let i,j count whole opposite cherries in a,b. Let z further cherries cross this split. Necessarily

    k = i+j+z,       0 ≤ z ≤ min(n−2i,m−2j).

For this column, contract opposite cherries and project to the colored leaves. A partially present cherry contributes a single leaf. The resulting terminals have types red, red-red, blue, blue-blue and red-blue with multiplicities

    (n−2i−z, i, m−2j−z, j, z).

The routine `free` tries every binary tree on these types by splitting the multiset into every pair of nonempty parts up to exchange. At a split it merges the coefficient lists and inserts the absolute determinant. Singletons and monochromatic parts have no nonzero entries. Minimize z + F_A(0) over the resulting lists, add P_a(i)+P_b(j), and minimize for each k. Relaxing the agreement of the chosen trees between columns can only lower this value. Both `first` and `combine` use this recurrence. The latter caches by the child sizes and their cost arrays.

The routine `profiles` forms all unordered rooted binary shapes recursively by child sizes. For equal sizes it uses combinations with repetition. All planar orders are already covered by signs. It retains a shape with k cherries for each opposite count j at which P ≤ 34 and groups by k,j and smaller root size p. Only groups with reversed counts can pair. For equal counts and sizes the code uses one triangle including the diagonal.

Suppose the two smaller root children have sizes p,r and their intersection has x leaves. Their root-pair entry has magnitude d = |21x−pr|. In either direction, consider the column-side root children a,b. With h opposite cherries and i,j whole ones in a,b, the budget for the noncherry part of that root column is

    B(i,j) = 34 − P_a(i) − P_b(j) − (h−i−j).

Only nonnegative budgets with h−i−j ≥ 0 are needed. Allowing extra infeasible indices is safe. Since the opposite root is a noncherry, F_A(0) ≥ d by averaging its two signs conditional on all other signs. Therefore the smallest possible d over integer x must fit some budget. This is the `possible_group` test.

For every remaining pair of nonempty groups the program **checks that every retained budget on both sides is strictly less than 11**. Thus a counterexample needs d ≤ 10. Only one integer can satisfy this, since changing x by one changes 21x−pr by 21. It is

    x = floor((pr+10)/21).

The routine `roots` checks feasibility and uses this overlap. To price the rest of the root column, `root_profiles` distributes the required red count among child subtrees in every feasible way. A subtree of size s with R red leaves and first child size q receiving v red leaves contributes |sv−Rq|. Cherries omit the coefficient and record only the wholly red or wholly blue counts. Group the resulting lists by these two counts. At the top combine both child lists with d and minimize F_A(0) at each key. Some key must give a value at most its matching budget.

For each group, `tables` stores cumulative bit masks indexed by an exact cost threshold at each key. The routine `query` returns the union over keys with the sum of the two costs at most 34, using the unscaled description here. The cost on the budget side is 34−B. Intersect the masks for the two directions. Each actual matching supplies a feasible key in each direction.

### 4. Consistent projections

For a column-side subtree U retain the opposite shape T projected onto the labels of U. Mark the surviving original opposite cherries. A cherry newly formed by projection retains a random sign. IDs 0,1,2 encode an empty tree, a singleton and a marked cherry. The join of two singletons has a separate ID. Joining with the empty tree just returns the other tree, implementing suppression of unary vertices.

Let D(T,U) be the minimum directional expectation over all matchings between these trees. Its values for one and two leaves are zero and one. For children a,b of U, `colors` tries all colorings with |a| red leaves by distributing the red count recursively. It records both projected children I,J and the current noncherry coefficient list A together. A marked cherry reduces to a singleton on each side when split, or survives in one child. Write z for the marks of T minus those of I and J. Then

    D(T,U) = min (z + F_A(0) + D(I,a) + D(J,b)).

Each matching induces a coloring and two child matchings. Conversely these child matchings can be transported along marked-tree isomorphisms to the colored leaves and combined. Costs add by linearity of expectation. Within a pair of projections only the smallest current fee is needed. Grouping by mark counts allows `directional` and `possible` to skip sorted fees once the two free child bounds plus the fee cannot improve the minimum or meet the cutoff. Apply the necessary test D ≤ 34 in both directions.

### 5. Excluding all remaining matchings

Fix labels in left tree order. A frontier contains unresolved right subtrees and the sets of labels assigned to them, initially just the whole right tree. Split the largest unresolved subtree U into a,b and try every subset X of its assigned labels of size |a| for a, with the complement for b. The routine `options` enumerates subsets by distributing the cardinality recursively on the left. At a left subtree with identical child shapes it orders the two local masks only when the whole subtree lies in this frontier set. Swapping the children then preserves every earlier assignment and the optimum of the completed matching. Recursively ordering the two descendants before swapping gives a representative of every orbit. No list pruning in the expectation calculations removes subsets from this search.

Each step fixes a full right column, including signs and cherry rows. Reject the branch if either of the following lower bounds exceeds 34.

1. Add the actual directional contributions for all assigned columns to the D values on the frontier. The change in this sum is the actual column fee plus the two child minima minus the old subtree minimum. The routine `column` checks that this change is nonnegative. Subtracting it from the remaining slack implements the test.
2. For the assigned matrix Q compute H = max_y ∑_i |(Qy)_i|. The routine `extend` keeps every signed column sum up to global negation and stops as soon as one violates the bound. Fix left signs attaining H. Each unresolved right column with child sizes r,s is a sum of rs signs before cancellation. It contributes at least one whenever both sizes are odd, after optimizing its right sign. Inside a subtree V the number of such columns is floor(|V|/2), by telescoping floor((r+s)/2)−floor(r/2)−floor(s/2). Hence S ≥ H + ∑_V floor(|V|/2) over the new frontier.

If a frontier consisting only of leaves and cherries survives, `require(s > 2)` raises an error. None survives. The recursion therefore excludes S ≤ 34, which gives crt(T) ≤ floor((210−35)/2) = 87.

| Stage | Count |
|---|---:|
| Unordered pairs after reciprocal free bounds | 689,926 |
| Pairs after both root tests | 775 |
| Pairs after one consistent projection test | 96 |
| Pairs after both projection tests | 3 |
| Partial assignments visited | 150,339 |
| Split choices examined | 3,344,193 |
| Surviving terminal assignments | 0 |

## Sources and license

The program and proof adapt [woud420's #310](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/310) at `04b3c5c767fd312c8a6f32c8429e7222b6a80d09` (projection, masks and partial matching tests) and [#313](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/313) at `5c91239b5eb7deb06f29a03e4cbf91cfe348ac8f` (two-child projections and the split enumeration of witness layouts). The free-column recurrence and shifted comparison originate in [ajghergich's #305](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/305) at `1258368bf098e20ab1483082d62d6f12b4a76ad9`. Signed scores and cherry arguments also appear in [#128](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/128), [#129](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/129), [#130](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/130) and [#233](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/233). The 21-leaf witness data in [#256](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/256) at `ca03e1dc2361f21b54483ae4ceac210c7cca40db` retain the given labels and matching.

Changes for size 21 include sharing costs between shapes with equal child profiles, grouping reciprocal cherry counts by root size, the forced-overlap proof and test, and the complete exclusion at cutoff 34. Developed with OpenAI Codex. This adaptation is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
