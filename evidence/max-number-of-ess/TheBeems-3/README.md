# Restricted tree catalogs improve the ESS growth bound

For the partnership game problem, I obtain

$$
\gamma \ge N^{1/49392} > 1.497478929825.
$$

Here $N$ is an explicit integer count of distinct supports of strict local maxima for one symmetric integer payoff matrix. The checker encloses this construction's rate $N^{1/49392}$ with upper endpoint $1.497478929826$. The direct sum argument below gives the bound on $\gamma$. [Problem source](https://lefttosolve.com/biology/p/max-number-of-ess)

The earlier construction in woud420's desk candidate 2420 has a rate below $1.497463824200$. Its local grid, quadratic form, alternating cycles, multiplier test and uniform penalty argument are used here. The grid comes from jaykobdetar, with the transportation interpretation in notes 1177 and 1268 and the shared constraint of candidate 2347. PR 272 and desk candidate 2593 concern individual dimensions. [Candidate 2420](https://github.com/woud420/left-to-solve-biology/tree/929e7abf9369c30654d80e0c55f222e38e0baea8/evidence/max-number-of-ess/woud420-4), [PR 53](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/53), [PR 272](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/272).

This calculation counts more supports on the integer matrix from TheBeems #350 and #380. The earlier contributions certify rates below $1.497478717573$ and $1.497478918421$ respectively for their listed support families. Six additional multipliers admit extra choices for the exceptional grid in each ordinary group. At each multiplier the remaining grids in that group belong to its own strictly feasible tree catalog. The special group comes from #380. [PR 350 at b4c1f3b](https://github.com/TheBeems/left-to-solve-biology/commit/b4c1f3b0b18ef9b4f7e59c6a96660d77ec45c6c5), [PR 380 at 41b79ad](https://github.com/TheBeems/left-to-solve-biology/commit/41b79ad890f86e7b89ec99a35d731edc6256633b)

## The matrix

Use 28 ordered groups of 63 ordered grids of 28 cells each. Cell $4j+i$ is row $i$ and column $j$, with $0\le i<4$ and $0\le j<7$. Write $z$ for the sum in rows 0 and 1 of columns 0,1,2. Write $z'$ for the sum in those same rows of columns 0,3,4.

Let $Mx=b$ consist of these rows, in the indicated order.

1. In each grid, seven column sums 16 and the first three row sums 28. Denote the local matrix by $C$. The fourth row then also sums to 28.
2. In each group, the sum of its 63 charges $z$ is $1510=4\cdot377+2$.
3. Over all grids, the sum of $z'$ is $42346=2\cdot21173$.

There are $r=17669$ constraints and the total mass is $L=112\cdot63\cdot28$. Define the block diagonal reward $Q$ by the following quadratic form within each grid,

$$
\sum_j ((7+d_j)\sum_i x_{ij}^2-d_j(x_{0j}+x_{1j})^2),
\qquad d_j=4\ (j<3),\quad d_j=5\ (j\ge3).
$$

Its absolute row sums are at most $q=12$, hence so is its operator norm. Set $h=100r$ and

$$
T=1+h^2q+2(2h+1)h^2q^2 L,\qquad
A=L^2 Q-T(LM-b\mathbf1^T)^T(LM-b\mathbf1^T).
$$

The function game(i,j) gives any entry. With $x=Lp$ on the simplex the payoff is $x^TQx-T\|Mx-b\|^2$. The support tests below are simultaneous proofs for entire families of faces. Neither a dense matrix of this size nor the full expanded list is needed.

## Local face data

An ordinary array $v$ uses four singleton columns, one placing 16 in each row, and three double columns from a tree on the four rows. For an edge $\{i,l\}$ let $a$ be the component size at $i$ after deleting that edge. Put $4(4-a)$ at $i$ and $4a$ at $l$. Use all assignments of the seven columns. The checker generates the 16 trees, chooses which three columns go first and restores all permutations inside the two column classes. In particular it re-evaluates $z'$ after permutation.

The ten occupied cells $I$ give a tree on the four row and seven column nodes. The matrix $C_I$ is invertible, since potentials adding to zero along all edges and vanishing at the omitted row must vanish everywhere. Every minor of $C$ has magnitude at most one. After negating row-node equations, expand along a column with at most one entry, or use the zero column sums if all columns have two entries. Thus $C_I^{-1}$ has entries bounded by one.

For an absent cell $e$, put one on it and alternating signs starting with $-1$ on the unique tree path between its endpoints. This gives a direction $D_e$ satisfying $CD_e=0$. Define

$$
s_e=zD_e,\qquad a_e(x)=-D_e^T Qx.
$$

For a group multiplier $\mu/2$, solve $C_I^T\pi=(Qx)_I-(\mu/2)z_I^T$. The inactive gap at $e$ is exactly $a_e(x)+s_e\mu/2$. Use zero multiplier on the global row. Put $B_0=\{4,12,20,28\}$ for the special group and $B_1=B_0\cup\{44,52,86,-12,-20,-54\}$ for the ordinary groups.

* $V_\mu$ consists of the ordinary grids whose doubled gaps $2a_e(v)+s_e\mu$ are at least one for every absent cell. All $80,640$ ordinary grids pass at each $\mu\in B_0$. Write $V$ for this full catalog.
* $E_\mu$ uses $s_e=1$, or $s_e=2$ at $\mu=86$ and $\mu=-54$ in ordinary groups. Set $x=v+tD_e$ with $t>0$ strictly below the first vanishing mass. The exceptional grid must supply the remainder two modulo four in the group charge, because the other grids contribute multiples of four. We therefore take $t=2,6,10,\ldots$ at slope one and $t=1,3,5,\ldots$ at slope two. The added cell fixes $\mu=-2a_e(x)/s_e$ by stationarity. Retain the grid when this multiplier is an allowed integer and the permuted grid has even $z'$, so $z'/2$ is integral. Slope one gives even masses and meets the parity test in every ordering. Slope two can produce odd masses, so the code tests the parity directly after labeling.
* $F_\mu$ chooses an edge with $s_e=0$ and $z'D_e>0$ in the actual column ordering. Take $x=v+tD_e$ for any positive even $t$ strictly below the first vanishing mass. The charge is $4i$. This grid occurs in the special group with $\mu\in B_0$.

Both exceptional types require the gap at the new positive coordinate to be exactly zero and all remaining gaps strictly positive. All tests are in doubled integers. In particular the active equations hold on all eleven cells, the inactive gaps are at least $1/2$, and the positive masses are at least one. Permuting within the two column classes respects $Q,C$ up to column reindexing, and preserves $z$. The global multiplier being zero makes this permutation test sufficient.

| Type | 4 | 12 | 20 | 28 |
|---|---:|---:|---:|---:|
| V | 80,640 | 80,640 | 80,640 | 80,640 |
| E | 28,800 | 23,040 | 23,040 | 28,800 |
| F | 39,168 | 38,976 | 38,976 | 39,168 |

| Type | 44 | 52 | 86 | −12 | −20 | −54 |
|---|---:|---:|---:|---:|---:|---:|
| V | 69,120 | 69,120 | 69,120 | 69,120 | 69,120 | 69,120 |
| E | 8,064 | 2,304 | 960 | 8,064 | 2,304 | 960 |

The checker verifies tree by tree that the three multipliers on each side share the same $V_\mu$ catalog. The two sides have distinct catalogs. Each slope-two multiplier has 1,728 labeled choices before the parity test, of which 960 have even $z'$ and 768 have odd $z'$. For example, mask 21341848 has $(\mu,z,z')=(86,22,18)$ and mask 19244692 has $(\mu,z,z')=(-54,10,14)$. Both examples have minimum doubled inactive gap 14. The table counts the retained labeled choices with their charge data. The program checks uniqueness on the keys described below.

## A two-dimensional local face

The two-direction G catalog from #380 uses twelve cells in one grid. In a tree array $v$, take distinct absent cells $e,f$ with $zD_e=1$ and $zD_f=0$. Consider

$$x=v+tD_e+uD_f.$$

The new cells carry masses $t,u$ because each fundamental cycle avoids the other absent cell. We use $t\in\{2,6,10,14\}$. Set $x_1=v+tD_e$. Stationarity on the neutral cycle forces

$$u=\frac{-D_f^T Qx_1}{D_f^T QD_f}.$$

The denominator is checked positive. Retain even integral $0<u<16$ and twelve positive masses with no negative entries. Set $\mu=-2a_e(x)$ and check $\mu\in B_0$, $a_f(x)=0$, and $2a_g(x)+s_g\mu\ge1$ for every other absent cell $g$ of the original tree. Thus the active equations hold on both added cells and the inactive estimates hold throughout. The tree plus the two extra edges has exactly two independent cycle directions. The original tree cells all remain positive, as only the two new cells could have been added.

After permuting within the two column classes, require $z'D_f\ne0$ and $z'x$ even, where $z'$ now acts on the permuted grid. The matrix of the two charges on these directions is triangular with diagonal $1,z'D_f$. This permits the same successive corrections as before, now on one grid. The verifier retains one representative for each triple consisting of the 28-bit support mask and the degrees $\lfloor z/4\rfloor,z'/2$. There are **20,736** such triples. For example, mask 19092889 has $z=6,z'=20$ and $\mu=28$. The program includes a digest of the complete sorted list.

## Distinct supports and their exact number

Exactly one group is special. It has either E and F on different grids with a shared $\mu\in B_0$, or one G. Its other grids come from $V$. Each of the 27 ordinary groups has one $E_\mu$ with $\mu\in B_1$ and the remaining 62 grids from $V_\mu$. The enumerator visits G once via the first multiplier slot, and each G carries its own actual multiplier in $B_0$.

A 12-cell grid identifies the G case and its position. For 11-cell grids the restriction of $z$ to the one-dimensional local kernel distinguishes E from F. Ordinary supports fix their masses. In each group the first equation therefore determines $z$ on E or G, since $z$ is constant along the local feasible line of F. On E this fixes the masses and hence the group multiplier. For E the checker also rejects repeated pairs of support mask and first degree across all multiplier catalogs. The global equation then fixes $z'$ on the unique remaining F or G. This determines all masses by the nonzero neutral slope. The local uniqueness checks for V, E and F and the deduplication for G now give distinct global supports.

Use degrees $i=\lfloor z/4\rfloor$ and $j=z'/2$ and let $V_\mu,E_\mu,F_\mu,G$ denote the corresponding local enumerators in $X,Y$. The ordinary and special group polynomials are

$$
U=63[X^{377}]\sum_{\mu\in B_1}V_\mu^{62}E_\mu,\qquad
W=63[X^{377}]V^{61}\left(62\sum_{\mu\in B_0}E_\mu F_\mu+VG\right).
$$

The G term has 63 possible positions. Every group contributes exactly one extra two units to its first charge, from E or G. Compute both sums before coefficient truncation. In each degree retain the first $D\lfloor c/D\rfloor$ choices out of $c$ in the enumerator order, with $D=10^{290}$. The lazy functions `block_list` and `supports` specify this exact subset, selecting each ordinary grid from the catalog of the chosen exceptional grid's multiplier. Writing $u,w$ for the coefficientwise floors after dividing $U,W$ by $D$, the count is

$$
N=28 D^{28}[Y^{21173}]w u^{27}.
$$

The inner calculation forms the 61st power for each distinct tree catalog and multiplies it by the remaining two factors. It packs coefficients in base $2^{1072}$ using half the second degree for V. At the final multiplication the two parities are separated. A bound evaluating all factors at one precludes carries in each packed polynomial, including the intermediate powers. The three ordinary-group rows are summed as separate integer coefficients. First degrees are discarded only if even the largest possible remaining contribution could not reach 377, or the target has already been exceeded. For the outer product we use radix $10^{600}$. The check at one again rules out carries. `Decimal` performs exact integer multiplication, with both rounding and inexactness trapped and at most 30 million digits of precision. The maximum outer degree is $28\cdot1512$. The final strict interval follows by integer powering.

Run `python3.12 -I -B -u run.py` to print the local catalog digests, the exact count, and the interval. The SHA-256 digest of the count as 4,000 unsigned big-endian bytes is `4593919452f290636f7cf9ff6684d504dc459ea7e6fe0ff42dedadd8955333da`.

## Uniform verification on each listed face

Concatenate the reference arrays into $u_0$ and let $S$ be its support. Then $Mu_0=b$, $|S|=r$, and the local equations give a dual vector $\lambda$ with

$$
M_S^T\lambda=(Qu_0)_S,\qquad
M_e^T\lambda-(Qu_0)_e\ge1/2\quad(e\notin S).
$$

To solve on the support, first solve all local tree systems with the extra cells set to zero. Then adjust the E direction (or the first direction of G) in each group to correct its first charge. The adjustment divides the first-charge discrepancy by $s_e$, equal to one or two for E and one for G. Finally adjust F (or the neutral direction of G) to correct the global charge, leaving all earlier rows fixed. This proves invertibility. For a unit right side the initial solution is nonzero in at most one grid, with entries bounded by one. The first-charge discrepancy is at most six, since $z$ has six entries and an initial unit lands either in the group row or a grid row. Division by $s_e$ gives a correction of magnitude at most six in at most one grid. The global discrepancy is at most $1+6+6\cdot6=43$. The neutral correction divides by a nonzero integer. Even on a G grid a cell changes by at most the sum of the two correction magnitudes, giving an entry bound of $1+6+43=50$. Thus every entry of $H=M_S^{-1}$ is bounded by 100 and $\|H\|\le h$ by the Frobenius norm. Each column of $M$ has norm at most two.

Let $c$ select the column-sum rows, so $c^TM=\mathbf1^T$ and $c^Tb=L$. On the face use $x_S=(u_0)_S+Hy$, with $c^Ty=0$. Let $P$ project orthogonally to this hyperplane. The exact rational solution is

$$
y=(TI-PH^TQ_{SS}HP)^{-1}P\lambda,\qquad p_S=x_S/L.
$$

Indeed the objective apart from a constant is $2\lambda^Ty+y^TH^TQ_{SS}Hy-T\|y\|^2$. The positive matrix in the inverse has eigenvalues at least $\beta=T-h^2q>0$ and the solution lies in the hyperplane. This proves existence and uniqueness for the bordered stationarity system $A_{SS}p_S=v\mathbf1$, $\mathbf1^Tp_S=1$, where $v=p_S^TA_{SS}p_S$. It also verifies the principal-minor criterion simultaneously. For any independent tangent columns in $p$ coordinates, let $G$ be their images under $LM_S$. The determinant of the negative payoff form on these columns is at least $\beta^{\#\mathrm{columns}}\det(G^TG)>0$ by orthonormalizing $G$. This applies to every initial set of tangent basis columns.

Since $\lambda=H^T(Qu_0)_S$ and $\|u_0\|\le L$, the displacement is at most $D_0=h^2 q L/\beta<1$. Every active mass stays positive. For inactive $e$ put one unit there and subtract $HM_e$ on the support. This preserves $Mx$ and total mass. The negative half derivative along this direction is

$$
 M_e^T H^T(Qx)_S-(Qx)_e.
$$

Its change from the reference value is at most $(2h+1)qD_0<1/2$ by the checked strict penalty inequality. Thus every inactive payoff is strictly smaller than $v$, since the active payoffs agree and the subtracted entries sum to one. This completes the three face tests uniformly on the compressed list. The argument uses the explicit inverse and bounds for all its instances in place of expanding exponentially many linear systems.

For clarity, these tests imply strict local maximality even for combined displacements. If mass $t$ goes to inactive cells, separate a displacement taking it from one fixed active cell, of norm at most $2t$. Its strictly negative linear term dominates the quadratic and mixed terms involving it for small displacements. The rest is tangent to the face and has strictly negative quadratic form unless zero.

Finally subtract a common integer greater than every entry of $A$ from all its entries. This preserves the local maxima on the simplex and makes their values negative. In a block diagonal sum of any number $k$ of copies, for each tuple of listed maxima with values $v_i<0$, choose block masses proportional to $-1/v_i$. They uniquely maximize $\sum_i v_i m_i^2$ on the mass simplex by strict concavity and stationarity. Every block has positive mass. Varying the within-block proportions locally only decreases the corresponding normalized payoff. Therefore there are at least $N^k$ strict maxima in dimension $49392k$, proving the claimed lower bound on $\gamma$.
