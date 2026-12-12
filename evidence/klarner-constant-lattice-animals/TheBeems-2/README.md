# A perimeter split for Klarner's constant

The submitted interval is **[4.00253, 4.1729893]**. We count edge-connected nonempty sets of square cells up to translation, retaining reflections and rotations as distinct when they are not translates. The lower endpoint is due to [Barequet, Rote and Shalah](https://geometry.stanford.edu/lgl_2024/papers/brs-lg4-15/brs-lg4-15.pdf). The upper endpoint uses a 15-row computation. The exact constant is unknown.

The new ingredients are a prioritized prediction rule for animals with small perimeter and a separate choice of seam price after the reflected transfers. We certify every length, including the infinite tail. This is a new implementation of the method credited below. It stores expanded integer transitions, treats odd and even widths alike and keeps all final prefix and suffix bounds in integers. With Python 3.12 and NumPy 2.2.6 run `python3 -I run.py`.

This improves the motif bounds in [#206](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/206) and [#238](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/238). It also improves 4.177 from the 14-row certificate in desk #3383. The 16-row computation of @woud420 in desk #3485 already gives 4.169, a stronger bound at greater width. We discuss a further 16-row estimate separately below.

## Animals with small perimeter

Let $A$ be a nonempty finite edge-connected set of $n$ square lattice
cells up to translation. Let $B$ be the empty edge-neighbours of $A$,
$v=|B|$, $k(x)$ the number of neighbours of $x$ in $A$, and $P$ the
number of exposed edges, including edges around holes. Put
$D=P-v=\sum_{x\in B}(k(x)-1)$.

**Lemma.** For any $1/2\le s<1$ with $1-s\ge s^2$,

$$
\sum_A 2^{-(6n+5P)/16} s^{(10n+11P)/16}<\infty.
$$

**Exploration.** Put the lexicographically least occupied cell at the
origin, label it occupied, and insert it in a priority queue. Always take
a cell having the most previously processed neighbours, breaking ties
lexicographically. Update priorities after each cell. Process each
queued cell $u$ by querying each still unlabelled neighbour once, in fixed
compass order, labelling it by the answer and enqueuing it if occupied.
Upon termination the occupied labels recover the entire animal by
connectivity. All $N=n+v-1=n+P-D-1$ queries concern distinct cells.

Use the following probability distribution on answers. For a query at
$u+e$, if $u+f$ is a previously processed occupied cell for some unit
compass direction $f$ perpendicular to $e$, choose the first such $f$ in
fixed compass order. The label of $u+e+f$ is known from processing $u+f$.
Predict that label for $u+e$, with probability $s$ of following the
prediction and $1-s$ of reversing it. In all other cases use a fair bit.
The algorithm uses only labels already obtained. The terminating answer
strings for different animals are distinct and prefix-free, so their
probabilities sum to at most one.

**Error count.** Every erroneous prediction identifies a square of four
cells with exactly one empty cell $x$, either the queried cell or the
cell whose label was copied. Charge this error to $x$. If the query
reveals $x$ itself, two distinct occupied neighbours of $x$ are already
known, namely $u$ and $u+e+f$. If the copied cell is $x$, the query
reveals a new occupied neighbour of $x$ while $u+f$ is another known
occupied neighbour of $x$. The latter errors can occur only after
$x$ has been labelled. Thus if $x$ is revealed by an error, there are
at most $1+(k(x)-2)$ charges to it. Otherwise there are at most
$k(x)-1$ charges, since the first charged discovery requires another
known occupied neighbour. The total number of errors $M$ is at most $D$.

**Fair bits.** Each nonroot cell has $m$ previously processed occupied
neighbours, where $1\le m\le4$. When $m=1$ only the forward query can
be fair. When $m\ge2$ every unlabelled neighbour has a perpendicular
previously processed neighbour of $u$, since the queried direction is
itself unprocessed and only one direction is opposite to it. Hence there
are no fair queries at cells with $m\ge2$.

Consider a maximal consecutive block of $b>0$ cells processed with
$m\ge2$. The immediately preceding cell $w$ has $m=1$, since immediately
after the root all queued cells have just one processed neighbour.
Before processing $w$ every cell of the block had at most one processed
neighbour, by the priority rule (any occupied cell with a processed
neighbour is already labelled). Let $k\le3$ count block cells adjacent
to $w$ that already had one processed neighbour before processing $w$.
Let $e$ count edges within the block, and $Z=\sum_{\rm block}(m-1)$.
Then $Z\le k+e$, since immediately after processing $w$ only these
$k$ cells have two processed neighbours and all the others have at most
one. Also $e\le\sum_{\rm block}(4-m)=3b-Z$ by counting
later neighbours. Thus $Z\le(3b+k)/2$.

If $k\le2$, this proves $Z\le8b/5$ for $b\ge10$. For $1\le b\le9$,
the $b+1$ cells including $w$ span at most
$2(b+1)-\lceil2\sqrt{b+1}\rceil$ edges. Indeed subtract at least one
horizontal edge per nonempty row and one vertical edge per nonempty
column from $2(b+1)$, and use that the row and column counts have
product at least $b+1$. The resulting bounds on $k+e$ are
$1,2,4,5,7,8,10,12,13$, each at most $8b/5$.
If $k=3$, then $Z\le(3b+3)/2\le8(b+1)/5$, and $w$ itself had no
fair query. In fact all three cells counted by $k$ were already
labelled before processing $w$, and the fourth neighbour was processed.

Each internal occupied edge is counted once in $\sum m=2n-P/2$.
The blocks therefore account for $\sum Z=n+1-P/2$. Counting the
extra lost fair query at $w$ only when $k=3$, and allowing four fair
queries at the origin, gives

$$
F\le4+n-1-\frac{5(n+1-P/2)}8\le3+\frac{6n+5P}{16}.
$$

**Summation.** The probability of this particular transcript is

$$
2^{-F}s^{N-F-M}(1-s)^M
\ge (2s)^{-F}s^{N+M}
\ge (2s)^{-3} 2^{-(6n+5P)/16}s^{(10n+11P)/16}.
$$

Summation proves the lemma. For $P\le \rho n$ the upper exponential
growth rate is at most $2^{(6+5\rho)/16}s^{-(10+11\rho)/16}$. In particular
$\rho=3957/2500$ gives growth strictly below $4167/1000$.

## A strip certificate with a price per run

The strip construction, end codes, reflection argument, transfer method
and starting parameters are due to [@woud420, desk #3485, revision
8858c704f57949766fb3a4952b67b0a9677c143f](https://github.com/woud420/left-to-solve-biology/tree/8858c704f57949766fb3a4952b67b0a9677c143f/evidence/klarner-constant-lattice-animals/woud420-10).
We use the perimeter strategy of [@lucasfreund2-cmd, desk #4164](https://github.com/lucasfreund2-cmd/left-to-solve-biology/blob/b815ff551c878620640f03a6931fc94e15cd2ea9/notes/klarner-constant-lattice-animals/lucasfreund2-cmd-1.md)
and @darbybailey, desk #4355. Here we separate the scale $b$ used in
the transfer from the price $\beta$ paid for each occupied seam site.

Let $W\ge4$ be an integer of either parity and put $D=W-1$. Use positive
interior weights $z[i]=z[D-i]$ for $1\le i<D$, with $z[0]=z[D]=1$
as placeholders. Choose $0<\beta\le b$ and $0<Q<1$. Write

$$
J=\beta\prod_{i=1}^{D-1}z[i].
$$

For each fixed animal $A$ (a finite nonempty edge-connected cell set
modulo translation), let $n$ count cells and $P$ count exposed unit
edges, including those bounding holes. We give finite sufficient
conditions for

$$
\sum_A J^{n/D} Q^{-P/(4D)} < \infty. \tag{S}
$$

### From a placement to a tree

Use the strips $kD\le y\le(k+1)D$ for all integers $k$. Their common
rows are seams. A run is a maximal interval of occupied cells in one
seam. Give each interior site on row $i$ relative to its strip the
weight $z[i]$. A whole seam run of length $\ell$ receives the single
payment $\beta^\ell/Q$. The weight of a placement is the product of
these factors.

Put the lowest occupied row at a prescribed height in
$\{0,\ldots,D-1\}$. In the strip $0\le y\le D$, find the component
of the leftmost occupied cell in that row, using only occupied cells
of the strip. This is the root piece $K$. At every piece, visit all
its cells before making any calls. Each newly visited seam run $R$
calls the strip on the other side. The piece in that call is the
component of $R$ formed from $R$ and all occupied cells of the new
strip still unvisited at the time of the call. Mark $R$ in this piece.
The marked run can be the whole piece and never generates another
call in this piece.

Finish each call before starting its next sibling. Take the lower seam
before the upper seam. On a seam without a mark, process runs in
increasing horizontal order. On the marked seam count the mark as
already processed, then handle the runs to its left from nearest to
farthest, followed by those to its right from nearest to farthest.

Horizontal adjacency ensures that a run is taken in full when first
reached. Inductively the visited set on any seam is a union of original
runs. Thus every call except the root corresponds to a distinct newly
reached run in its parent, so the procedure terminates. Within a strip
all unvisited neighbours available to a component join it. At a visited
seam run the call across the seam also covers all remaining neighbours
on that side. Consequently after the recursion no edge can lead from
a visited cell to an unvisited occupied cell. Connectivity gives full
coverage. In particular every run produces exactly one call.

Record each piece in strip coordinates modulo horizontal displacement,
retaining its mark and the ordered children. Starting at the root,
the shared run determines the strip and horizontal displacement of
each child. Taking the union reconstructs the placement modulo
horizontal translation. This gives an injection. Pay for interior sites
in their unique piece and for a run only in the piece where it is
marked. These payments recover the placement weight exactly.

### Information passed across a seam

All tests below use only the cells of the piece being inspected.
Look outwards along the seam from an endpoint of a run. With exactly
$i\in\{1,2\}$ vacancies before the next run, assign code $i$. In every
other case call the end wide. Read the adjacent interior row at outward
distances two and three from the endpoint. If the respective occupation
bits are $x,y$, set $m=x+2y$. The wide code is zero for $m=0$ and
$2+m$ otherwise. Thus masks $1,2,3$ indicate the first bit, the second
bit or both.

For a run generating a call, the first end points towards the mark
on a marked seam and to the left on an unmarked seam. The other end
is second. The neighbouring run indicated by a short gap at a first
end has already been processed. Denote the two parent codes by $c,r$
in this order. Reflect the child as needed to put its mark on the
bottom with the first end at the left. Write $u,v$ for its own codes
there. The symmetry of $z$ permits vertical reflection. We justify
invariance of the ordinary run product under reversal below.

Define $\operatorname{allows}(i,d)$ by excluding the following pairs.

* Both codes indicate short gaps.
* The first code has a nonzero mask and $d$ is a short gap whose bit
  occurs in that mask.
* The first code is a short gap and the mask of $d$ contains its bit.

For a short gap of size $t$ the relevant bit has value $t$.
Set $j=5$ if $r\in\{1,2\}$ and $j=r$ otherwise. Every actual child
satisfies

$$
\operatorname{allows}(c,u)\quad\text{and}\quad
\operatorname{allows}(j,v). \tag{A}
$$

Indeed, two short gaps at the same physical end put the indicated
neighbouring seam cells at equal or consecutive positions. They cannot
belong to two different runs, one visited and the other new. A parent
mask forbids a new seam cell directly beside the indicated interior
site, since that cell would have joined the parent. Conversely at the
first end a previous short-gap neighbour has already had its neighbours
in the child's strip visited. This happened during the earlier call
or, if the neighbour was the parent's mark, in the preceding piece
that supplied that mark. Hence the child cannot add an interior cell
there. At the second end this last argument need not apply. Replacing
a short parent code by mask code $5$ forbids precisely the two short
child codes in this case.

### The extension inequality

Use positive parameters $a,g,e,p_1,p_2,u_1,u_2,b_1,b_2,bb$. Define

$$
\begin{aligned}
\mathrm{pr}&=(1,p_1,p_2,b_1,b_2,bb),\\
\mathrm{un}&=(1,u_1,u_2,b_1,b_2,bb),\\
A(1)&=a,\qquad A(\ell)=ag e^{\ell-2}\quad(\ell\ge2),\\
X(\ell,c,r)&=A(\ell)\,\mathrm{pr}[c]\,\mathrm{un}[r].
\end{aligned}
$$

Indices start at zero. Require $\mathrm{un}[1]=\mathrm{un}[2]=\mathrm{un}[5]$
so that $\mathrm{un}[r]=\mathrm{un}[j]$. In a piece multiply the
interior weights by $X$ for every run other than its mark, using the
piece's own codes. Call the result its ordinary weight. The unmarked
sum ranges over all nonempty connected strip sets modulo horizontal
translation. For $H(\ell,c,r)$ sum ordinary weights over connected strip
sets with a marked bottom run of length $\ell$ starting at column zero
and satisfying (A). We require a finite unmarked sum and

$$
b^\ell(\beta/b)^\ell H(\ell,c,r)\ \le\ Q X(\ell,c,r)
\qquad(\ell\ge1,\ 0\le c,r\le5). \tag{E}
$$

For a prescribed parent run, bound the weight of all possible
descendant trees beginning at its call by $X(\ell,c,r)$. Induct first
with a depth limit. At a leaf the allowed pieces have no outgoing
runs and their total payment is at most $\beta^\ell H/Q$. At a
larger depth, allow child choices independently, even when they could
overlap or violate global visit constraints. Applying the previous
depth bound to each outgoing run again gives at most $\beta^\ell H/Q$.
Inequality (E) proves the induction. All weights are nonnegative, so
letting the depth increase covers every finite tree. At the root the
unmarked sum now bounds the total placement weight for this phase.

Repeat for all $D$ lowest-row heights and also for the transposed
animal. Over the $D$ phases in one orientation each cell receives
each interior weight once and $\beta$ once. Each horizontal run
in that orientation is on a seam exactly once. Horizontal and vertical
maximal runs together number $P/2$, since each contributes two exposed
end edges and every exposed edge occurs this way. The product of the
$2D$ placement weights is therefore $J^{2n}Q^{-P/2}$. Its geometric
mean is bounded by the arithmetic mean. Summing over animals proves
(S), since transposition permutes the translation classes.

### Reducing the strip sums by reflection

At a gap of $t=1$ or $2$ vacancies between ordinary runs, the two
facing factors multiply to $p_t u_t$. Exactly one end points towards
an earlier run. If one run is marked, only $p_t$ occurs. At wide ends
the two price arrays agree. This proves that reversing the order on
an unmarked seam leaves the ordinary product unchanged and that
horizontal reflection preserves it when the end tests are exchanged.

Separate the wide left and right factors of all ordinary runs into
products $L$ and $R$. Write the ordinary weight as $C L R$ with $C$
invariant under reflection. The transfer will sum the modified weight
$C R^2$. The reflected set contributes $C L^2$ under this convention,
and their average dominates $C L R$. Denote by $H^*(\ell,i,j)$ the
modified sum with left and right tests $\operatorname{allows}(i,u)$
and $\operatorname{allows}(j,v)$. Reflection, followed by horizontal
translation to restore the mark's starting column, gives

$$
H(\ell,c,r)\le
\tfrac12\bigl(H^*(\ell,c,j)+H^*(\ell,j,c)\bigr). \tag{R}
$$

The modified unmarked sum likewise bounds the ordinary unmarked sum.

### A finite transfer for the modified weights

Read columns in increasing order and rows upwards. Treat each seam
and its adjacent interior row as a pair, with the remaining rows read
one at a time between these pairs. A state retains the last cell read
in each row and the partition of the occupied retained cells by
connectivity through the region already read. Initially all rows are
empty. An occupied cell joins the blocks of its occupied neighbours
to the left and below, creating a block if necessary. A vacancy clears
the old entry. Pair updates have the same effect as reading their two
cells in order. When the last representative of a block disappears,
no future cell can reach that component. Accept only if no other block
survives and any unread part of the current pair is vacant. Stop at
that point. Reject any other loss of a block and forbid an empty
initial column.

Every finite connected set has a unique such scan, beginning at its
leftmost column and padding by vacancies until acceptance. Conversely
accepted scans describe precisely connected sets up to horizontal
translation. A proposed finite state list suffices if it contains the
initial state and all legal nonterminal images from its layers.

Multiply by the appropriate interior prices as cells are read. For
each seam retain whether an active ordinary run has length one or
greater. Charge $a,g,e$ respectively at its first, second and each
subsequent cell. When inactive, distinguish one vacancy, two vacancies,
and all longer gaps including the initial state. A restart after
$t=1,2$ vacancies also pays $p_tu_t$. At the third vacancy the previous
and current adjacent interior bits give the right mask, so charge
the square of its wide price then. If the scan stops before reaching
this pair, any nonzero distance-two bit would still be on the frontier
and the distance-three bit is absent. Thus the missing price is one.
No wide left price is needed.

Two nonnegative finite vectors certify ordinary path sums. Use $F$
at the start of a column and $G$ just after a bottom pair. Require $F$
to dominate the forward image of $F$ through one full column of
nonterminating edges plus a unit mass at the initial state. Require
$G$ to dominate the backward sum for one cycle from its layer back to
itself, using $G$ on surviving paths, value one on acceptance and
zero on rejection. Edge weights multiply along each path. Iterating
these increasing affine maps from zero counts successively longer
finite prefixes and terminating suffixes. Hence $F,G$ bound the full
corresponding sums. From the initial state one bottom step followed by
$G$ bounds the modified unmarked sum, proving finiteness.

### Inserting the mark and checking all lengths

During the marked run preserve the geometric updates and interior
weights, suppress its ordinary length and end charges, and use one
fixed active bottom flag. Work on the layer immediately after a marked
bottom pair. Prefix and suffix vectors below are upper bounds, so all
transfer inequalities are componentwise.

* $S[i]$ includes the first pair of the mark. Starting from $F$, force
  a bottom start after a vacancy or at the initial position. A short
  gap of size $t$ contributes only $p_t$ from the preceding ordinary
  run. For a wide gap any preceding squared price has already been
  included. Index $0$ admits every gap, $3$ excludes gap one, $4$
  excludes gap two, and $5$ admits only wide gaps. For $i=1,2$ demand
  a wide gap and a vacant interior bit $i+1$ columns earlier. To impose
  the bit, begin with $F$ and pass through $i+1$ full columns with
  vacant bottom and the adjacent interior cell vacant in the first
  column. Add the initial unit mass after each column to cover shorter
  prefixes, where the inspected bit lies outside the set. Apply the
  wide-gap start filter to the result. These are exactly the left
  tests in (A).
* $T[j,1]$ starts after the last marked pair and enforces the right
  test. The next bottom cell must be vacant. A restart after $t=1,2$
  vacancies requires $\operatorname{allows}(j,t)$ and pays $a p_t$
  for the ordinary start and its facing end. Continue with $G$.
  At a third vacancy test the wide code against $j$ and continue with
  $G$ without charging the marked end. Earlier acceptance has code
  zero, allowed for every $j$. Throughout these steps include the
  usual interior and opposite seam weights.

Let $M$ be the backward operator for completing the current column
and reading the next bottom pair with another forced marked cell,
multiplied by $b/e$. A continuing mark keeps a frontier representative,
so no accepting edge is needed on this segment. Require
$T[j,\ell+1]\ge M T[j,\ell]$. Splitting each scan at the first marked
pair gives

$$
(b/e)^{\ell-1}H^*(\ell,i,j)
\le \langle S[i],T[j,\ell]\rangle .
$$

Define $C_1=a$ and $C_\ell=ag/e$ for $\ell\ge2$, so
$A(\ell)=C_\ell e^{\ell-1}$. By (R), condition (E) follows from

$$
\frac{b(\beta/b)^\ell}{2}
\left(\langle S[i],T[j,\ell]\rangle+
      \langle S[j],T[i,\ell]\rangle\right)
\le Q\,C_\ell\,\mathrm{pr}[i]\,\mathrm{un}[j] \tag{C}
$$

for $i=0,\ldots,5$ and $j\in\{0,3,4,5\}$.

For each index $j$ find $L_j\ge2$ with
$M T[j,L_j]\le T[j,L_j]$. It suffices to check this via an upper
bound $T[j,L_j+1]\le T[j,L_j]$. Positivity of $M$ allows the same
vector $T[j,L_j]$ at every greater length for this index. Check (C)
up to $\max_j L_j$, freezing each vector at its own cutoff. Beyond
that maximum both dot products and $C_\ell$ are constant and
$(\beta/b)^\ell$ cannot increase. This proves (C) for every length
using the tail tests at the original scale $b$.

Finally (S) bounds the upper exponential growth of the class
$P>\rho n$ by $J^{-1/D}Q^{\rho/(4D)}$. For $\rho=p/q$ with positive
integers $p,q$, the comparison with a proposed strict upper bound $U$
is exactly $U^{4Dq}J^{4q}>Q^p$. Combining this with an upper growth
bound below $U$ on $P\le\rho n$ proves $\lambda<U$.

## How to audit the finite checks

The two estimates use the same perimeter and threshold $\rho=3957/2500$. In the notation above the width is 15, $D=14$, $b=0.26705$, $\beta=0.26635228$, $Q=0.969717$. The middle row appears once. The program checks the low-perimeter exponential bound against $U=4.1729893$ by raising it to the power $16q$, then checks the high-perimeter comparison with that same $U$. In each class, convergence of the indicated positive weighted sum bounds the limsup of the nth roots of its counts. Adding the counts gives at most the larger of the two rates. All displayed decimals used as inputs are rational numbers.

### Geometry and expanded transitions

A 64-bit unsigned word stores each component label in four bits per row, low rows first. A block has label equal to its smallest row number, replacing 0 by 1. This merges no distinct blocks because the bottom pair is always aligned. The two largest words are reserved, as the low field of a frontier never exceeds one.

* `_same` compares each field, collecting flags at multiples of four. In `_forget` the least flag, isolated by unsigned subtraction modulo $2^{64}$, gives the new smallest row by its residue modulo 67. The residues are checked to be distinct. XOR with a multiple of the flag mask changes exactly the indicated labels. Loss of the last flag gives the closure test.
* The bottom pair is updated simultaneously. Every nonempty old pair is in a single block, as is every nonempty new pair. They touch exactly when their bit patterns overlap. Otherwise forget the old pair before adding the new one. Higher rows join the smaller of the two labels when occupied neighbours come from two components. The final pair processes the interior site first and tests premature closure. A blank top pair from the zero frontier cannot finish a blank initial column.
* The initial layer is proposed by partitioning occupied vertical runs. The proof uses the checked images of every transition, including closure into this same list at the last layer. The order and uniqueness follow from sorting and the different run partitions. Every later layer is the sorted list of distinct nonsentinel images. `_indices` checks each successful lookup against the full word.
* `expand` turns each word into a block of at most nine states, with the top history varying fastest. Histories 0,1,2 describe inactivity and 3,4 describe active runs. The initial state has zero word and two history zeros. The seam table uses the previous adjacent bit, history and new adjacent bit. The last two vector slots mean acceptance and rejection. Ordinary transitions store the exact destination index. At a continuing marked step, the ordinary bottom label would change from 3 to 4. Subtract the number of top histories to restore 3. That number is unchanged at a bottom step and equals the size of the contiguous group of active source ranks for this geometry. The omitted bottom label 4 separates successive groups. Every destination is checked to be in the marked slice or rejected.

### Rounding and integer ranges

* Floating point is used only to propose the two ordinary vectors. The program checks positivity in the weak sense and the supersolution inequalities again with integer vectors in units of $2^{-43}$. A poor proposal can cause rejection. It cannot certify a false inequality.
* For every rational multiplier $r$ the program uses $w=\lceil 2^{25}r\rceil$ with $0\le w\le 2^{26}$. Writing a nonnegative vector entry as $2^{25}h+t$ with $0\le t<2^{25}$, the upward-rounded result is $hw+\lfloor(tw+2^{25}-1)/2^{25}\rfloor$. Inputs are checked below $2^{58}$. The first term is below $2^{59}$, the numerator in the second is below $2^{51}$, and the result is at most twice the input. A backward sum has at most four contributions.
* Before scattering forward, the sum of all inputs is bounded by $2^{23}$ times the sum of their right shifts by 23 plus the length times $2^{23}$. The shifts sum in chunks of at most 250,000 entries with each below $2^{35}$. The bound on total input is strictly below $2^{60}$, so even all four outgoing options with cost at most two fit below $2^{63}$. This also covers grouping the starts by gap. Adding the empty prefix has its own check.
* Each ordinary layer is checked below $2^{26}$ states. Signed 32-bit block starts, destinations and ranks including the two extra slots fit. The small history keys are below 20. Dot products split nonnegative inputs below $2^{59}$ into three digits in base $2^{20}$. Each digit sum has fewer than $2^{23}$ terms below $2^{40}$ and fits in signed 64 bits. Reconstruction and all subsequent comparisons use unbounded integers and rational arithmetic.

The 15-row trial had prefix and suffix slacks 12,299 and 2,016 in integer units, 1,634,106 states just after a marked pair and tail cutoffs 10, 12, 12, 11, 11, 12 in class order. The program checks all six inequalities for extending these cutoffs and prints the maximum ratio before the factor $(\beta/b)^\ell$ at each length.

## Larger verification outside the submission budget

The second set of parameters, for width 16, is included to make a separate calculation reproducible. It requires more memory and time than the official limits. To check it separately, change only `W = 15` to `W = 16` in a working copy. This adds the second middle row. With the same low-perimeter proof, the required parameters are $\beta=0.26641922$ and $Q=0.9919385$, giving $U=4.1678993$ if all tests pass. This strengthens the conditional 4.16813 calculation in desk #4355 by changing both the low-perimeter enumeration and the run payments. The interval in claim.json uses only the default 15-row calculation.
