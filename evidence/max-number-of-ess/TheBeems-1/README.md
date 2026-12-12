# Two layers of shared constraints for stable strategies

For the [partnership game problem](https://lefttosolve.com/biology/p/max-number-of-ess) I obtain

$$
\gamma \ge N^{1/49392} > 1.497478717572.
$$

Here $N$ is an explicit integer count of distinct supports of strict local maxima for one symmetric integer payoff matrix. The last line encloses this construction's rate $N^{1/49392}$, with upper endpoint $1.497478717573$. The optimum remains unknown. The usual direct sum argument giving the bound on $\gamma$ is included below.

The previous rate in [woud420's desk candidate 2420](https://github.com/woud420/left-to-solve-biology/tree/929e7abf9369c30654d80e0c55f222e38e0baea8/evidence/max-number-of-ess/woud420-4) is below $1.497463824200$. I use that construction's local grid, quadratic form, alternating cycles, multiplier test and uniform penalty argument. The grid comes from [jaykobdetar's PR 53](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/53), with the transportation interpretation in notes 1177 and 1268 and the shared constraint of candidate 2347. Other improvements in [PR 272](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/272) and desk candidate 2593 concern individual dimensions.

The new step is to use **a second shared constraint crossing all the groups**. Its coefficients distinguish columns inside each of the two old column classes. We exploit directions that leave the first charge unchanged but move the second charge. One grid on such an edge can be placed in any group, separately from the first exceptional grid there. Its second multiplier is zero. This adds many choices without eliminating the ordinary grids. Two coefficient extractions quantify the gain.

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

For a group multiplier $\mu/2$, solve $C_I^T\pi=(Qx)_I-(\mu/2)z_I^T$. The inactive gap at $e$ is exactly $a_e(x)+s_e\mu/2$. We use $\mu\in\{4,12,20,28\}$ and zero multiplier on the global row.

* V is the ordinary grid, verified strictly for every one of the four multipliers.
* E chooses an edge with $s_e=1$. Take $x=v+tD_e$ with $t=2,6,10,\ldots$ strictly below the first vanishing mass. The charge is $4i+2$.
* F chooses an edge with $s_e=0$ and $z'D_e>0$ in the actual column ordering. Take $x=v+tD_e$ for any positive even $t$ strictly below the first vanishing mass. The charge is $4i$.

Both exceptional types require the gap at the new positive coordinate to be exactly zero and all remaining gaps strictly positive. All tests are in doubled integers. In particular the active equations hold on all eleven cells, the inactive gaps are at least $1/2$, and the positive masses are at least one. Permuting within the two column classes respects $Q,C$ up to column reindexing, and preserves $z$. The global multiplier being zero makes this permutation test sufficient.

| Type | 4 | 12 | 20 | 28 |
|---|---:|---:|---:|---:|
| V | 80,640 | 80,640 | 80,640 | 80,640 |
| E | 28,800 | 23,040 | 23,040 | 28,800 |
| F | 39,168 | 38,976 | 38,976 | 39,168 |

These are labeled local choices including the relevant charge data. The program checks uniqueness on the keys described next.

## Distinct supports and their exact number

Every group has one E. Exactly one group also has one F at a different position. Every other grid is V. All choices within a group use the same $\mu$. The 11-cell supports identify exceptional positions, and E and F are distinguished by whether $z$ is nonzero on the one-dimensional local kernel. On a V grid the support determines all masses. On F the value of $z$ is constant along the local feasible line. Hence the group constraint fixes $z$ on E, whose support and $z$ determine its masses and multiplier. Now the global equation fixes $z'$ on F, determining its masses since $z'D_e>0$. The catalog checks uniqueness for V and E at fixed mask and first degree, and for F at fixed mask, first degree, multiplier and second degree. Thus distinct list entries give distinct global supports.

Use degrees $i=\lfloor z/4\rfloor$ and $j=z'/2$, the latter integral for all choices. Denote the local enumerators by $V(X,Y),E_\mu(X,Y),F_\mu(X,Y)$. The group polynomials are

$$
U=63[X^{377}]V^{62}\sum_\mu E_\mu,\qquad
W=63\cdot62[X^{377}]V^{61}\sum_\mu E_\mu F_\mu.
$$

Here $U$ is ordinary and $W$ contains F. The first coefficient enforces the group sum because only E contributes the extra two units. In each degree retain the first $D\lfloor c/D\rfloor$ choices out of $c$ in the enumerator order, with $D=10^{290}$. The lazy functions block_list and supports specify this exact subset. Writing $u,w$ for the coefficientwise floors after dividing $U,W$ by $D$, our count is

$$
N=28 D^{28}[Y^{21173}]w u^{27}.
$$

The inner calculation packs coefficients in base $2^{1072}$ using half the second degree for V. At the final multiplication the two parities are separated. A bound by evaluating all factors at one precludes carries, including at the intermediate steps since each has at most $80640^{61}$ terms counted with multiplicity. First degrees are discarded only if even the largest possible remaining contribution could not reach 377, or the target has already been exceeded. For the outer product we use radix $10^{600}$. The check at one again rules out carries. Decimal is used solely for exact integer multiplication, with both rounding and inexactness trapped and at most 30 million digits of precision. The maximum outer degree is $28\cdot1512$. No floating-point estimates enter the certificate. The final strict interval follows by integer powering.

## Uniform verification on each listed face

Concatenate the reference arrays into $u_0$ and let $S$ be its support. Then $Mu_0=b$, $|S|=r$, and the local equations give a dual vector $\lambda$ with

$$
M_S^T\lambda=(Qu_0)_S,\qquad
M_e^T\lambda-(Qu_0)_e\ge1/2\quad(e\notin S).
$$

To solve on the support, first solve all local tree systems with the extra cells set to zero. Then adjust the E direction in each group to correct its first charge. Finally adjust F to correct the global charge, leaving all earlier rows fixed. This proves invertibility. For a unit right side the initial solution is nonzero in at most one grid, with entries bounded by one. The first correction affects at most one E, with magnitude at most six since $z$ has six entries. The global discrepancy is at most $1+6+6\cdot6=43$. The F correction divides by a positive integer. Thus every entry of $H=M_S^{-1}$ is bounded by 100 and $\|H\|\le h$ by the Frobenius norm. Each column of $M$ has norm at most two.

Let $c$ select the column-sum rows, so $c^TM=\mathbf1^T$ and $c^Tb=L$. On the face use $x_S=(u_0)_S+Hy$, with $c^Ty=0$. Let $P$ project orthogonally to this hyperplane. The exact rational solution is

$$
 y=(TI-PH^TQ_{SS}HP)^{-1}P\lambda,\qquad p_S=x_S/L.
$$

Indeed the objective apart from a constant is $2\lambda^Ty+y^TH^TQ_{SS}Hy-T\|y\|^2$. The positive matrix in the inverse has eigenvalues at least $B_0=T-h^2q>0$ and the solution lies in the hyperplane. This proves existence and uniqueness for the bordered stationarity system $A_{SS}p_S=v\mathbf1$, $\mathbf1^Tp_S=1$, where $v=p_S^TA_{SS}p_S$. It also verifies the principal-minor criterion simultaneously. For any independent tangent columns in $p$ coordinates, let $G$ be their images under $LM_S$. The determinant of the negative payoff form on these columns is at least $B_0^{\#\mathrm{columns}}\det(G^TG)>0$ by orthonormalizing $G$. This applies to every initial set of tangent basis columns.

Since $\lambda=H^T(Qu_0)_S$ and $\|u_0\|\le L$, the displacement is at most $D_0=h^2 q L/B_0<1$. Every active mass stays positive. For inactive $e$ put one unit there and subtract $HM_e$ on the support. This preserves $Mx$ and total mass. The negative half derivative along this direction is

$$
 M_e^T H^T(Qx)_S-(Qx)_e.
$$

Its change from the reference value is at most $(2h+1)qD_0<1/2$ by the checked strict penalty inequality. Thus every inactive payoff is strictly smaller than $v$, since the active payoffs agree and the subtracted entries sum to one. This completes the three face tests uniformly on the compressed list. The argument uses the explicit inverse and bounds for all its instances in place of expanding exponentially many linear systems.

For clarity, these tests imply strict local maximality even for combined displacements. If mass $t$ goes to inactive cells, separate a displacement taking it from one fixed active cell, of norm at most $2t$. Its strictly negative linear term dominates the quadratic and mixed terms involving it for small displacements. The rest is tangent to the face and has strictly negative quadratic form unless zero.

Finally subtract a common integer greater than every entry of $A$ from all its entries. This preserves the local maxima on the simplex and makes their values negative. In a block diagonal sum of any number $k$ of copies, for each tuple of listed maxima with values $v_i<0$, choose block masses proportional to $-1/v_i$. They uniquely maximize $\sum_i v_i m_i^2$ on the mass simplex by strict concavity and stationarity. Every block has positive mass. Varying the within-block proportions locally only decreases the corresponding normalized payoff. Therefore there are at least $N^k$ strict maxima in dimension $49392k$, proving the claimed lower bound on $\gamma$.
