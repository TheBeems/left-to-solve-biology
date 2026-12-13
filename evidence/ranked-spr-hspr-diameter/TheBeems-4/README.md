# Fibonacci capacity and sharp paths for the unrestricted HSPR ascent score

The certified quantity here is the **HSPR distance of a labelled pair**.
The pair has **9,227,465 leaves** and distance **18,454,894**.
The source and target scores are 18,454,896 and 2. The proposed
diameter formula gives 13,841,194. The interval in the claim is for this
pair. Its lower endpoint also bounds the diameter from below.

I prove that the greatest gap obtainable with a single ascent score on
two arbitrary ranked trees of size $n\ge2$ is
$$
 2n-2-\min\{t\ge2:F_{t+1}\ge n\}.
$$
For each $n$ I construct a pair with a legal HSPR path of that same
length. In particular this gives an HSPR diameter lower bound of
$2n-\log_\phi n-O(1)$, where $\phi=(1+\sqrt5)/2$. The full diameter
can be larger. Rank swaps are a separate issue illustrated below.

At equal deficit 34, the largest caterpillar example in
[my previous PR #384](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/384)
has 4,687,314 leaves. Allowing both trees to branch almost doubles this
count. For the background, see the ascent-score construction of
[woud420, PR #298](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/298),
[the log-log diameter estimate, desk 2607](https://github.com/woud420/left-to-solve-biology/tree/7d6731b1f928317c9c6e0129135820e3b3dba014/evidence/ranked-spr-hspr-diameter/woud420-10)
and [lucasfreund2-cmd's caterpillar capacity, desk 4346](https://github.com/lucasfreund2-cmd/left-to-solve-biology/tree/5136455d2dd10d1a3679279eb22069771c74a564/evidence/ranked-spr-hspr-diameter/lucasfreund2-cmd-2).
The proof for unrestricted HSPR scores below does not depend on the
diameter estimate in desk 2607.

## Move certificate

Use the HSPR move characterization in
[Collienne, Whidden and Gavryushkin, Theorem 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10830682/).
All leaves have rank zero. Internal ranks are distinct, increasing to
the root. A nontrivial move at $v$ promotes a child $x$ to the old
parent $h$ of $v$. The other child stays below $v$. The move places
$v$ on the edge from $k$ to $y$ with $\mathrm{rank}(y)<\mathrm{rank}(v)
<\mathrm{rank}(k)$. This edge is outside the subtree at $v$.
A root reattachment above the root makes no change.

For a fixed auxiliary order $z$ let $C(i,j)$ indicate that $i$ precedes
$j$. The total score sums $C(\text{child},\text{parent})$ over the tree.
The score drop of this move is
$$
 [C(x,v)+C(v,h)-C(x,h)]-[C(y,v)+C(v,k)-C(y,k)].
$$
Both brackets are zero or one by transitivity. Hence any HSPR path
needs at least as many moves as the initial score minus the final score.
A matching path certifies the exact distance. This avoids exhaustive
BFS at the size of the witness.

## Exact capacity of the unrestricted ascent score

Let $S,T$ be rooted binary trees on the same $n\ge2$ labelled leaves,
with internal identifiers given by their distinct ranks. Fix any linear
order $z$ of the common identifiers, including the leaves. Write
$A_z(U)=\sum_{x\ne\mathrm{root}}[x<_z p_U(x)]$ for the ascent score
of a tree $U$, and define its pair deficit by
$$
 D=2n-2-A_z(S)+A_z(T).
$$
Both trees and the order may vary. Write $F_0=0,F_1=1$ and
$F_{i+2}=F_{i+1}+F_i$. Then for every integer $t\ge2$,
$$
 \boxed{\quad \exists S,T,z\ \text{on }n\text{ leaves with }D\le t
 \quad\Longleftrightarrow\quad n\le F_{t+1}.\quad}
$$
No pair has $D<2$. Thus the best score gap at each $n$ is exactly
$2n-2-\min\{t\ge2:F_{t+1}\ge n\}$.

### A circle and the criterion for completing the leaves

Place the identifiers around a circle in order $z$. Each nonroot $x$
gives the two clockwise arcs
$p_T(x)\longrightarrow x\longrightarrow p_S(x)$.
Their total number of crossings of the cut just before the start of $z$
is $[x<_z p_T(x)]+1-[x<_z p_S(x)]$. Every point has equal indegree
and outdegree in this collection of arcs. Consequently every gap of
the circle has the same total crossing count $D$, with multiplicity.

Keep the root and a prefix of the other internal identifiers in
decreasing rank, retaining just the arcs of those nonroot identifiers.
All their parents are already present. At each retained point $v$ let
$s_v,q_v$ count its remaining child slots in $S,T$, respectively.
For each gap $g$ let $L(g)$ count the retained arcs crossing it and
put $c(g)=t-L(g)$. Write $c_-,c_+$ for the heights immediately before
and after a point $v$. Since $2-q_v$ arcs start there as parent and
$2-s_v$ end there as parent, while its own two arcs balance,
$$
 c_+-c_-=q_v-s_v,\qquad d_v=c_--s_v=c_+-q_v.
$$
In any completion with $D\le t$ we must have $d_v\ge0$. Every unused
$S$ slot still requires a distinct arc coming into $v$, and every unused
$T$ slot one going out. For example, in the final gap just before $v$,
the retained arcs already contribute the old load and the incoming
arcs for those $s_v$ slots contribute at least $s_v$ more. At the root
alone this forces $t\ge2$.

Conversely, if every $d_v\ge0$, we may complete all unused slots with
leaves. Cut the circle at any gap of height $c_0$ and list both sets
of slots in increasing order of their parents, with multiplicities.
The lists have equal length $N$, one more than the number of retained
points. For each $v$ the suffix excess is
$$
 \#T_{\ge v}-\#S_{>v}
 =\#S_{\le v}-\#T_{<v}=c_0-d_v.
$$
Hence at most $c_0$ matches need fail the strict inequality
$T\text{ parent}< S\text{ parent}$. Explicitly take
$b=\min(c_0,N)$ and pair the $i$-th $T$ slot with the $(i+b)$-th
$S$ slot for $1\le i\le N-b$. A failure at the $i$-th $T$ parent
would give suffix excess at least $b+1$, impossible. Match the rest
arbitrarily. Give each match its own leaf, immediately before its $S$
parent, placing the cut before any initial block of leaves. Its two
arcs cross the cut once if the strict inequality fails, zero times
otherwise. Thus $D\le L(\mathrm{cut})+c_0=t$. Renumbering the retained
internal ranks consecutively preserves all rank inequalities.

### A Fibonacci potential for arbitrary parent choices

Draw a cyclic walk with the gap heights $c(g)$. At $v$ take $s_v$ unit
steps down, then $q_v$ unit steps up. Its minimum there is $d_v\ge0$.
Give each up-step ending at height $h$ weight $F_h$ and add all weights.
Initially the root contributes $F_{t-1}+F_t=F_{t+1}$. After all internal
ranks have been inserted there are $n$ up-steps, each of weight at least
one.

Insert a new internal rank $x$ in a gap of old height $c$. Let $a$ be
the chosen $T$ parent and $b$ the chosen $S$ parent. The two new arcs
are $a\to x$ and $x\to b$. They can overlap. At $x$ itself the two
new gap heights are both at most $c-1$, so $c\ge3$ by feasibility
and the new up-steps contribute at most $F_{c-2}+F_{c-1}=F_c$.

We lose at least $F_c$ among the old up-steps. At $a$ the number of
up-steps drops by one and the height just after $a$ decreases by at
least one. This costs at least $F_h$ for $h=c_+(a)$, by deleting the
last up-step and possibly lowering the remaining ones. At each old
point strictly between $a$ and $x$ clockwise, the height just after it
decreases by at least one, so each old up-step ending at height $j$
costs at least $F_j-F_{j-1}$. All other old up-steps can only lose
weight. These comparisons use the heights *after* the old points and
their up-step counts, so they also apply when $b=a$ or the arcs overlap.
The old walk from just after $a$ to the insertion gap goes from $h$
to $c$. Its increases of Fibonacci weight sum to at least $F_c-F_h$,
since its down-steps cannot increase that weight. Adding the loss at
$a$ proves the assertion. This argument allows arbitrary parents
and needs no greedy assumption.

The potential therefore never increases, giving $n\le F_{t+1}$.

### Attainment

While the largest gap height $c$ is at least three, insert the next
internal rank at a peak of this height. In the walk, the last up-step
at that peak is immediately followed by a down-step. They belong to
a $T$ slot and an $S$ slot at the two ends of a possibly empty run of
points with no slots. Indeed a point always takes its down-steps first.
Use these two slots as parents and put the new rank anywhere in that
run of gaps. With the root alone, the two parents are the same and
the new arcs together go once around the circle.

This replaces the up-down pair by down-down-up-up, starting and ending
at height $c-1$. The new minimum is $c-3\ge0$. Any intervening points
without slots drop to height $c-1$, and all other minima stay unchanged.
Exactly one up-step of weight $F_c$ is replaced by two of weights
$F_{c-2},F_{c-1}$, so the potential is constant. Each insertion adds one
up-step. The process must terminate because their number is bounded by
that constant potential. At termination all up-steps have weight one,
so there are exactly $F_{t+1}$ of them. Stopping at any earlier desired
count $n\ge2$ and using the leaf completion above proves the converse.

### Consequences

The capacities for $t=2,3,4,5,6,7,8$ are $2,3,5,8,13,21,34$.
The caterpillar capacities from [PR 384](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/384)
are $2,3,5,8,12,19,30$ at those budgets. At $t=6$, 13 leaves therefore
give the first strict separation. Reversing the order and exchanging
the trees preserves the gap, so either endpoint being a caterpillar
would impose the same restriction.

For $\phi=(1+\sqrt5)/2$, Binet's formula gives unrestricted capacity
$F_{t+1}\sim \phi^{t+1}/\sqrt5$. The caterpillar capacity is
$K(t)\sim C\phi^t/\sqrt t$ with $C$ as in PR 384, so the ratio is
asymptotic to $\phi\sqrt t/(\sqrt5 C)$. In particular the optimal
unrestricted ascent gap gives
$$
 \Delta_{\rm HSPR}(n)\ge 2n-2-\min\{t\ge2:F_{t+1}\ge n\}
 =2n-\log_\phi n+O(1).
$$
The implication uses that one HSPR move decreases the score by at most
one. The upper bound on this score method alone supplies no upper bound
on the diameter. For RSPR the rank-swap moves require a separate argument
when neither endpoint is a caterpillar.

## Exact paths for every intermediate size

The capacity proof gives a lower bound. We now construct pairs realizing
that bound **as a distance** for every $n\ge2$. The leaf count can stop
between consecutive Fibonacci numbers. This construction allows branching
in both trees.

Use the same circular order of internal points. Regard a leaf as a wire
from its parent in $T$ clockwise to its parent in $S$. A wire goes once
around the circle if its endpoints coincide. Otherwise it takes the
single clockwise arc without an extra turn. The leaf identifier can be
placed strictly inside that arc, with distinct positions for all leaves.
We specify these positions only at the end. Internal arcs and wires
together have constant load equal to the deficit.

Start at $t=2$ with just the root and two loop wires, with distance zero.
After completing a level, increase $t$ by one. The new peaks have height
at most three. At least one has height three. Indeed, the same history
of insertions is valid with the higher budget from the start, because
all heights in each prefix increase by one. The potential is therefore
already $F_{t+1}$, greater than the previous leaf count $F_t$. If all
peaks were at most two the two counts would agree.
Split height-three peaks until none
remain or the desired size is reached. Each new peak has height at most
two during that level. In particular there is exactly one split of the
first kind below per new level.

Consider a peak at a rising step followed by a falling step. Write $a$ for
the point of the rising step, $b$ for that of the falling step. Between
them there may be points with no free slots. The height is constant in
all these gaps. Insert the new youngest internal point $x$ in one of them
with parents $a$ in $T$ and $b$ in $S$. The remaining internal ranks
increase by one. Cyclically, this is the peak replacement in the proof
above. If $a=b$, the arc from $a$ to $b$ through $x$ makes a full turn.

The two slots at the peak can be chosen on **different** wires. Indeed,
each peak has a full double slot on at least one side. This holds at the
root. Every newly created peak has that property at $x$, and another peak
cannot consume either of those two same-direction slots while this peak
persists. Within a double slot either of the two wires may be selected.
The two selected wires pass through the insertion gap since no intervening
point has a free slot.

* **First split at a new level.** The gap has two crossing wires because
  the new budget is one more than the old load. Call them $a\to D$ and
  $A\to b$. Replace them by $A\to x$, $x\to D$ and a loop $x\to x$.
  The new internal arcs $a\to x$ and $x\to b$ complete the two old
  wires as directed paths, and the loop adds exactly one unit of load
  everywhere. In the source promote the leaf $A\to x$ to $b$ and graft
  at the leaf $x\to D$. The cherry at $x$ now agrees with the target.
  Contract it into a leaf. It recovers $a\to D$, and the promoted leaf
  recovers $A\to b$.

* **Subsequent splits at the same level.** There are now three crossing
  wires because the budget equals the load. Denote the additional wire
  by $C\to B$. Replace the three by $A\to x$, $C\to x$, $x\to B$ and
  $x\to D$. The two internal arcs again complete the first two old
  wires. The two parts of the third meet at $x$, so the load is unchanged.
  Promote the leaf $A\to x$ to $b$ while grafting at $x\to B$.
  Then promote $C\to x$ to $B$ while grafting at $x\to D$.
  The promoted leaves recover $A\to b$ and $C\to B$. Contract the common
  cherry to recover $a\to D$.

The letters denote parents and may coincide. The wires in a step are
distinct leaves, and each graft uses a leaf outside the current cherry
with parent older than $x$. These are legal HSPR moves. A path after
contraction lifts by treating the cherry as the contracted leaf, shifting
internal ranks back up by one. The lengths therefore increase by one on
the first split of a level and two on the others, exactly the changes of
$2n-2-t$. The score proves that no shorter path exists.

Thus for every $n\ge2$ there is a labelled pair at distance
$$
 2n-2-\min\{t\ge2:F_{t+1}\ge n\}.
$$
This is an exact pair distance and a lower bound on the diameter.
The theorem neither asserts an upper bound on the diameter nor extends
this construction to moves that can swap internal ranks.

### Why the same construction need not work for RSPR

Already at $t=4$ the peak construction gives an example. Use internal
identifiers $0,1,2,3$ of ranks $4,3,2,1$ respectively and leaf identifiers
$4,\ldots,8$ of labels $1,\ldots,5$. The parent arrays and order are

    S = (-1,0,1,0,1,3,3,2,2)
    T = (-1,0,0,1,2,2,1,3,3)
    z = (0,7,8,2,4,1,5,6,3).

Indeed insert $1$ at the root, then $2$ between $0,1$ and $3$ between
$1,0$, and apply the cyclic slot matching with the cut before $0$.
The scores are 6 and 2. A move $(v,x,y)$ promotes $x$ and grafts at
$y$, replacing the parents of $x,v,y$ by the old parents of $v,y$
and by $v$, respectively. Four HSPR moves attain the gap:

    (3,5,7), (3,6,8), (2,3,4), (2,6,5).

In RSPR swap identifiers $2,3$ at the source, then use
$(2,6,4),(1,2,6)$, reaching $T$ in three moves. Two moves cannot suffice.
By [Collienne, Whidden and Gavryushkin, Theorem 10](https://pmc.ncbi.nlm.nih.gov/articles/PMC10830682/),
a shortest path can put all swaps first. Swaps alone preserve the
cherry $\{5,6\}$ and the only initial swap is $2,3$. After that swap
the internal parents agree and leaves $4,6$ must exchange parents
$1,2$. A single HSPR move changing both leaf parents would have to
promote one of those leaves to the other parent. This is impossible
because $1,2$ are siblings. Thus the two distances are 4 and 3.

## Reproduction

Run `python3 -I run.py` with assertions enabled to reproduce the interval. The program uses standard-library integer arrays and exact comparisons, accompanied by a SHA-256 digest of both ranked trees, the auxiliary order and every move. It runs without a network or input data. `--deficit 34` selects the same pair explicitly. To check a smaller complete phase, use `python3 -I run.py --deficit 6`. The latter gives 13 leaves and exact distance 18. `--leaves N` stops the construction at the selected leaf count, including within a phase.

The program keeps the remaining source and target child slots in a single circular list. Each internal vertex has two source slot identifiers followed by two target slot identifiers. It begins with the two leaf slots per tree of a one-vertex internal tree. At each phase it finds the highest target-to-source peaks in the old word and processes them clockwise, consuming the two peak slots to assign the parents of a new lowest-rank internal vertex. Leaf labels follow the slot matching as the code replaces each consumed peak with the new vertex's four slots. The phase's first insertion introduces an extra wire whose end stays fixed while its start advances clockwise. Exchanging a label between two free slots at the same vertex resolves a peak whose two slots carry the same leaf. The result uses one exact replay step for the first split in a phase and two for each remaining split.

The replay checks that each endpoint is a full binary tree and each parent has higher rank than its child. It computes the ascent-score gap directly from the endpoints and the auxiliary order. At each proposed HSPR move the code checks the promoted child and the rank-spanning edge in the current tree. It also checks the two ascent-score brackets and requires exact equality with the target at the end. Consequently the endpoint score gap gives the lower bound and the path of that same length gives the upper bound. The ascent-score method is from [woud420 PR #298](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/298) and uses the HSPR move characterization of [Collienne, Whidden and Gavryushkin](https://doi.org/10.1007/s11538-023-01244-2).

For independent binary replay run `python3 -I run.py --witness witness.bin`. Let `N = n - 1`. The file contains three consecutive arrays of length `2*N+1` in the order source parents, target parents and auxiliary positions. The rest of the file consists of move triples `(v,x,y)`, where `x` is the promoted child of `v` and `y` is the lower endpoint of the receiving edge. Each field is a little-endian signed 32-bit integer. Internal identifiers `0..N-1` have ranks `N-i`. Leaf identifiers `N..2*N` have rank zero and labels `1..N+1`. The root parent is `-1`. All positions are zero-based. The main witness has 442,917,876 bytes and SHA-256 `45e4637dbc57cf2d5b30d3e40e2b0e623adccd0fd71c364523bdc2acd45fd3c6`. The 13-leaf reference digest is `1aec64b611250808a178c1e2a0871f6d85870db3ec8e960e7b1602be13f9e1e6`.

Prepared by TheBeems with OpenAI Codex (GPT-6.3 Astra), including independent specialist checks of the proof, both endpoints and the move sequence.
