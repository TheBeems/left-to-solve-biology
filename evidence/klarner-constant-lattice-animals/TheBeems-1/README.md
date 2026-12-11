# Finite-lattice transfer and rational upper bound for Klarner’s constant

The program establishes $\lambda \le 4.492119$ by recomputing the full prefix through area 20 and checking 17 rational inequalities. It uses Python’s standard library. Run `python -I run.py` from the evidence directory.

Let $A_n$ count edge-connected $n$-cell subsets of the square lattice up to translation. Rotations and reflections are counted separately whenever they give different translates. The certificate uses the 17 diagram series in [Bui, Section 4, Lemma 4 and Theorem 2](https://arxiv.org/html/2511.00461v2#S4). For each diagram we count every anchor at which the required cells are occupied and the forbidden cells are empty. In particular every animal has at least one valid F anchor. Its canonical leftmost cell of the lowest row has an empty row below it. A bound on the growth of the F series therefore also bounds the growth of $A_n$.

## Counting the prefix

Every fixed polyomino has a unique axis-aligned bounding rectangle after translation. Write its dimensions as $w,h$. A connected animal spanning the rectangle needs at least $w+h-1$ cells, since a spanning tree must cross every vertical and horizontal cut. We scan rectangles with $w\le h$. For a nonsquare rectangle we also evaluate transposed diagrams, accounting for the transposed rectangle. For a square we use the original diagrams once. This preserves orientation-specific anchor counts.

Scan successive nonempty rows of a rectangle. Record which frontier cells belong to each connected component formed so far and the set of horizontal-coordinate cuts crossed by occupied adjacent cells in any scanned row. Each old component must meet the next row. Overlap with the old components identifies which runs of occupied cells in the new row become connected. At the final row require one component and all $w-1$ cuts crossed. These conditions are equivalent to connectivity and horizontal span, including width one. Each accepted sequence of row masks determines a unique polyomino in that rectangle.

After $h'$ rows, let $v$ count occupied cells, $g$ count live components and $c$ count the distinct crossed horizontal-coordinate cuts. The degree stored by the transfer is $e=v-h'-g+1-c$. It starts at zero. Adding a row with $r$ cells in $k$ runs and $g'$ resulting components increases the degree by $r-1+g-g'-\Delta c\ge g-1\ge0$, since $g'\le k$ and $\Delta c\le r-k$. At completion $v=e+w+h-1$. Partial states can be discarded as soon as the minimum achievable final area exceeds the requested prefix length. Adding empty padding rows for diagram recognition accounts for anchors whose forbidden cells fall outside the bounding rectangle. The rectangle connectivity state uses only the actual occupied rows.

For each fixed horizontal placement and orientation of a diagram, a short sequence of tests reads its rows in order. A test accepts a row mask exactly when all required cells occur and all forbidden cells are absent. A match can begin on every row; completed matches accumulate. Thus histories which share the same connectivity state can be added while preserving their diagram totals. Five exact partitions of the anchors reduce the stored counts: $F=G+P$, $G=E+Q$, $H=D+S$, $T=V+X$, and $R=W+Y$. In each case the two diagrams classify the previously unconstrained neighboring cell by whether it is occupied. In the P branch of F the new anchor is the left cell of the occupied pair.

The implementation packs nonnegative integers into bit fields. At a fixed rectangle, height, connectivity state and degree, the area is fixed. The number of partial animals in the first, unweighted pass is bounded by the largest binomial coefficient for an allowed area in the rectangle. This pass also measures the maximum coefficient attained in a state or in a sum of completed states. For a fixed horizontal placement and orientation, each partial animal has at most the rectangle height plus six possible starting rows, including the padding used in the test. The weighted pass uses enough bits per coefficient to accommodate that product, so addition cannot carry across fields. It compares its unmarked counts to the first pass at every width.

## Certified tail

Let $S$ be Bui’s vector of series and $P(z,S)$ its vector of polynomials with nonnegative coefficients. Bui gives $S\le P(z,S)$ coefficient by coefficient. Let $B$ be a polynomial of degree at most $N$ bounding the first $N$ coefficients in each state, with zero constant terms, and write $T=[>N]S$. Then $T\le [>N]P(z,B+T)$. The degree-at-most-$N$ part of this last polynomial before truncation is exactly $[\le N]P(z,B)$, since every term involving $T$ has higher degree.

At a rational $z>0$, the program checks a rational vector $v\ge B(z)$ and all 17 inequalities

$$
0 \le P(z,v)-([\le N]P(z,B))(z) \le v-B(z).
$$

The numerical update in $u=v-B(z)$ has nonnegative coefficients, including its constant $([>N]P(z,B))(z)$. Iterations from zero are increasing and bounded by $u$. In the formal iteration each true tail coefficient is dominated after finitely many steps. Induct on degree and, within each degree, apply the five unshifted linear relations after their inputs. All the other terms depend only on smaller degrees because their shift is positive or they multiply series with positive minimum degree. Nonnegative partial sums now give $S_F(z)\le v_F$. Convergence and the root formula for the growth constant give $\lambda\le 1/z$.

## Earlier results

The interval uses the established lower endpoint 4.00253 from [Barequet, Rote and Shalah, Section 6](https://geometry.stanford.edu/lgl_2024/papers/brs-lg4-15/brs-lg4-15.pdf). The generating-function system is from [Bui](https://arxiv.org/abs/2511.00461v2). The LTS finite-prefix tail method and reproducible degree-17 bound 4.50091 are due to [woud420, desk candidate 1366](https://github.com/woud420/left-to-solve-biology/tree/86aef945c48b5fb56368827bed7b1b8fa9f19b23/evidence/klarner-constant-lattice-animals/woud420-5). The same contributor separately reported a six-shard degree-18 calculation giving 4.49797 in desk note 1359. Earlier public LTS certificates include [PR 70](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/70) and [PR 165](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/165). Finite-lattice enumeration of fixed polyominoes is an established method. See [Jensen, Enumerations of lattice animals and trees](https://arxiv.org/abs/cond-mat/0007239).
