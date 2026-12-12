# How many interior guards can share the same exterior targets?

**Partial result for independent review.** In a hypothetical minimum containment of the [one-firefighter game](https://lefttosolve.com/biology/p/hexagonal-grid-firefighter-one-per-turn), take any nonempty set S of interior guards. Write M for the number of exterior guards reachable by strict early walks from S, m=M−1 and δ for the spread of the deadlines in S.

* Even when one source can reach another, |S| ≤ m(1+⌊√(18δ)⌋). The proof packs pieces of old shortest paths in a honeycomb ball.
* For incomparable sources the logarithm in the earlier interval estimates can be taken on the ratio of the time horizon to the number of labels. For instance, for sources having no interior predecessors, |S| ≤ 2m + m/ln 2 + m log₂(1+δ/m). This also holds under the grid height hypothesis of #4654. The proof transfers unused calendar capacity backwards and then integrates a one-sided count.
* A legal escaping play on the honeycomb realizes the logarithmic leading term for the indicated local tests. A second escaping play requires square-root order even with two designated terminals. A separate example realizes heavy reuse in a genuine minimum on another graph. **None is a containment of the honeycomb.**

The normalization is due to thatoneguy006 [#1722 and #1732](https://lefttosolve.com/api/desk/board?problem=hexagonal-grid-firefighter-one-per-turn&since=1721). We use [PR #376](https://github.com/TheBeems/left-to-solve-biology/blob/b4cacf72cb3f6a3285f3abc876ae2462e6c434c6/notes/hexagonal-grid-firefighter-one-per-turn/TheBeems-2.md) and npnelson's [interval argument #4513](https://github.com/npnelson/left-to-solve-biology/blob/f13b26176f10bd2cbbd8e3f052a3e203e0d70119/notes/hexagonal-grid-firefighter-one-per-turn/npnelson-3.md), [singleton holes #4562](https://github.com/npnelson/left-to-solve-biology/blob/5770037e2166476b5289b3812b3bdbbaabe29a8a/notes/hexagonal-grid-firefighter-one-per-turn/npnelson-4.md), [wall #4625](https://github.com/npnelson/left-to-solve-biology/blob/07996a2fd09dd27cecdce079157f14d5288b73a8/notes/hexagonal-grid-firefighter-one-per-turn/npnelson-5.md), [deadline balance #4653](https://github.com/npnelson/left-to-solve-biology/blob/69899b3088517e5462a40b5fa3e16fc046faa5c8/notes/hexagonal-grid-firefighter-one-per-turn/npnelson-6.md) and [labels #4654](https://lefttosolve.com/api/desk/board?problem=hexagonal-grid-firefighter-one-per-turn&since=4653).

## 1. The overload used below

Minimize the size K of the external vertex boundary of the finite connected final burn C, then lexicographically minimize F(t), the number of boundary guards due through turn t. The clocks are the intrinsic distances T from the origin in C and the deadlines d(g)=1+min T(v) over burned neighbors v of each guard g. Feasibility is F(t) ≤ t by earliest-deadline scheduling. Guards are independent. Every finite component outside C is a singleton guard. Let I be these guards, H=C∪I and E the remaining boundary guards.

An early walk starts at an interior guard at its deadline, takes one turn per edge, strictly beats every subsequent clock and stops on entering E. For any nonempty subset of I, let R include that subset and every interior guard it reaches. Upon opening R the burn becomes C∪R. Retained interior deadlines stay unchanged and each exterior deadline drops to the earlier of its old value and the first early arrival from the subset. Indeed the walks give paths through the opened guards. Conversely on a new path restart at any opened guard encountered at or after its clock. A step from a burned vertex reached at or after its old clock cannot beat the next clock. This gives the deadline formula of #4653.

Thus for some integer t between the first source deadline plus two and K−|R|−1 inclusive, at least

    1 + t − F(t) + #{g ∈ R : d(g) ≤ t}

distinct h in E are reached by t with t < d(h). Otherwise the smaller boundary is feasible. In particular M ≥ 2. In the two escaping plays below we test just this numerical inequality and horizon with designated terminals in place of E, for every nonempty subset of the specified sources.

## 2. Packing for arbitrary sources

Write Δ=δ in this section.

**Claim.** Even if the walks reach other members of $S$,

$$
|S|\le (M-1)\left(1+\lfloor\sqrt{18\Delta}\rfloor\right).
$$

The proof uses the deadline overload of #4653 and the interval idea of #4513. Set one reached target permanently aside. For every nonempty suffix of sources with minimum deadline $D$, overload gives a time $t\ge D$ with strictly more targets reachable from the suffix by $t$ than sources of the suffix due by $t$. If there are $b$ such sources, choose $b$ different reachable targets other than the one set aside. For each chosen $h$ record one witness interval $[d(g),a(g,h)]\subseteq[D,t]$ with $g$ in the suffix and $a$ a successful arrival by $t$. Several targets can use the same source. Discard all sources due by $t$ and repeat. The resulting intervals at any one target are disjoint, and the total number recorded is $|S|$.

### A per-target packing lemma

Fix a target $h$. Order its $n$ disjoint intervals with endpoints $d_i,d_i+r_i$ by their left endpoints, put $s_i=r_i+1$, and write $g_i$ for the sources. The case $n=0$ is trivial. Otherwise

$$
d_{i+1}\ge d_i+s_i,\qquad d(h)\ge d_n+s_n,\qquad
\operatorname{dist}(g_i,h)\le s_i-1.
$$

Only these inequalities and the old geodesics to the guards are used from here on.

Given real $x\ge1$, put $m=\lfloor x\rfloor$. Read the subsequence of indices with $s_i\le m$, appending $h$ as a final successor. For each such $i$ with successor $j$, take the last $s_i$ vertices in $C$ of an old shortest approach to $g_j$ (or $h$ for the sentinel). Their $T$-values are exactly $d_j-s_i,\ldots,d_j-1$. These ranges are pairwise disjoint since $d_j-s_i\ge d_i$. Each selected vertex is within $s_i$ of the successor, which is within $m-1$ of $h$. The union $U$ thus has one vertex per selected time and lies in the full honeycomb ball of radius $2m-1$ at $h$.

Every vertex in $U$ has at most two neighbors in $U$. On a burned edge $T$ changes by exactly one by bipartiteness, and no label repeats in $U$. Thus each selected vertex has an edge out of $U$. In the honeycomb the sphere of radius $k\ge1$ has $3k$ vertices. For example in triples of sum zero or one centered at a sum-zero origin, the distance is the $\ell^1$ norm by alternating positive and negative steps. At radius $2q>0$ the positive and negative parts both sum to $q$. There are six possibilities with two nonzero coordinates and $6(q-1)$ with three. At radius $2q+1$ the sums are $q+1$ and $q$, giving $6+3q+3(q-1)$ for $q\ge1$, and three for $q=0$. Vertex transitivity handles the other color. If $e_k$ counts edges from sphere $k-1$ to sphere $k$, then $e_1=3$ and $e_k+e_{k+1}=9k$, so $e_{2m}=9m-3$. Counting the edges leaving $U$ gives

$$
|U|\le 3(6m^2-3m+1-|U|)+9m-3,\qquad
|U|\le \tfrac92 m^2 .
$$

For $A(x)=\sum_{i<n,\ s_i\le x}s_i$ this proves $A(x)\le(9/2)x^2$, also when $0<x<1$. Moreover $A(x)\le d_n-d_1\le\Delta$. Integrating the finite sum term by term,

$$
n-1=\int_0^\infty \frac{A(x)}{x^2}\,dx
\le\int_0^\infty\min(9/2,\Delta/x^2)\,dx
=\sqrt{18\Delta}.
$$

The case $\Delta=0$ gives $n=1$ immediately. Summing proves the claim without any factor for the number of last neighbors.

## 3. A matching upper bound to first order

The following argument is for the original minimum-containment hypotheses, with incomparable selected interior guards and the labels of #4654. Use either one label per reached exterior guard under its height hypothesis or up to two labels per reached exterior guard using last neighbors. The only property needed is that an arrival by turn t from a selected source due at d supplies a label w at that destination with 2d−t−2 ≤ w ≤ t. The height in #4654 gives the stronger left endpoint 2d−t. For clarity, the last-neighbor label is the earliest arrival via that contact from any selected source. If w+u < 2d+2 for another such arrival u, reach the contact at w−1 and reverse the second walk from there. This would beat the source deadline d and every intervening clock, contradicting incomparability. A return strictly early to the same start is impossible as well. The two extra turns allow the intrinsic-height construction in Section 4.

Delete the labels of any one reached exterior guard permanently. Denote the number of remaining labels, counted with multiplicity, by L. We can take L=M−1 in the height case, or L ≤ 2(M−1) in general. For a nonempty selected set S we have M ≥ 2. Then

    |S| ≤ L + (L/ln 2)(1 + ln(K/L))      if L ≤ K.

For L > K use |S| ≤ K. In particular with one label per target the leading term (M−1) log₂(K/(M−1)) agrees with Section 6 up to O(M). Only the slack-aware overload inequalities on subsets of the indicated sources, the original feasible calendar and the label property enter the proof.

### Transfer the slack backwards

Set t₀ = 0. For i starting at 1 take the entire remaining suffix of S, with minimum deadline Aᵢ > tᵢ₋₁. Choose any overload witness tᵢ for this suffix from #4653. Remove from consideration its bᵢ selected guards due through tᵢ and repeat until exhausted. Put Δᵢ=tᵢ−tᵢ₋₁ and pᵢ=tᵢ−F(tᵢ), so p₀=0. We have

    bᵢ + pᵢ ≤ Δᵢ + pᵢ₋₁

since F(tᵢ)−F(tᵢ₋₁) ≥ bᵢ. The overload supplied at least bᵢ+pᵢ+1 distinct targets, so even after deletion there are at least bᵢ+pᵢ labels in [2Aᵢ−tᵢ−2,tᵢ].

Traverse the intervals in reverse order. Start with carry cₙ=0 at the last interval, and put

    mᵢ = min(Δᵢ,bᵢ+cᵢ),     cᵢ₋₁=bᵢ+cᵢ−mᵢ.

By backward induction 0 ≤ cᵢ ≤ pᵢ, using the last inequality. Thus c₀=0, Σmᵢ = Σbᵢ = |S|, and we may choose mᵢ labels in the indicated band for each interval. Reuse between different intervals is allowed. Crucially mᵢ ≤ Δᵢ even when many sources share a deadline.

### Count all old labels by a one-sided average

In interval i call a chosen label new if w > tᵢ₋₁. All such uses together cost at most L since the intervals (tᵢ₋₁,tᵢ] are disjoint. Let oᵢ count the remaining chosen labels. Each lies between tᵢ₋₁−Δᵢ and tᵢ₋₁ since Aᵢ ≥ tᵢ₋₁+1. For a real x=tᵢ₋₁+y, 0 < y ≤ Δᵢ, define

    f(x) = oᵢ/(Δᵢ+y).

Set f to zero elsewhere. We have f ≤ 1 and its integral is (ln 2) Σoᵢ. For each λ > 0 the set where f ≥ λ has length at most L/λ. Indeed if f(x) ≥ λ then at least λ(x−a) labels lie in [a,x] for a=tᵢ₋₁−Δᵢ. Give each label a job of duration 1/λ, released at its value w. Process the L jobs in order of release, starting each as early as its release and the preceding completion allow. Their closed service intervals have total length L/λ. A point x outside their union must have all jobs released through x finished strictly before x. The jobs released in [a,x] would then need at least x−a units of service in strictly less time, a contradiction. This works also for negative label values.

Integrating the length bound over 0 < λ ≤ 1 gives

    (ln 2) Σoᵢ = ∫ f(x) dx ≤ ∫₀¹ min(K,L/λ) dλ = L(1+ln(K/L)).

Adding the at most L new uses proves the claim.

### A horizon depending only on the source dates

Put D=min d(S), U=max d(S), δ=U−D and m=M−1. Every group satisfies bᵢ+pᵢ ≤ m by the number of targets. The simple bound

    |S| ≤ m + max(0,δ−2)

already follows from the first witness. If t₁ ≥ U the result is immediate. Otherwise at most U−t₁+p₁ sources remain since F(U) ≤ U, and t₁ ≥ D+2.

To keep logarithmic growth in δ, set aside the last group, of size at most m. If other groups remain, set the left endpoint of the first averaging interval to D−m instead of zero. Its length is at least m, so it accommodates b₁+c₁ ≤ b₁+p₁ ≤ m charges regardless of the initial slack. Every retained witness is strictly earlier than U. The same calculation, with total interval length bounded by δ+m, gives

    |S| ≤ m + L + (L/ln 2)(1 + ln((δ+m)/L))    when δ+m ≥ L.

For L=m this has leading term m log₂(1+δ/m). In the wall obstruction δ=2(mᵣ₋₁−b), which gives the same order and leading coefficient for arbitrarily large r.

## 4. Fewer labels using strict predecessors

This part uses genuine honeycomb geometry. Let A consist of all interior guards that can reach a different member of S (a strict predecessor of at least one member). The relation is transitive by concatenation, since a strict early arrival can start the next walk even earlier. As S is incomparable, it misses A, and no early walk from S can pass through A. Otherwise concatenation reaches another member of S or returns strictly early to its own start.

Put H* = C ∪ (I ∖ A), and let φ be distance from the origin in H*. For each g in S we have φ(g)=d(g). The old shortest contact path gives ≤. If a shorter H* path existed, take its last site whose old clock is at most the arrival time, at least the origin. That site cannot be in C since a step from C respects the old clock inequality. It is an interior guard in H* from which the remaining suffix, started at its deadline, reaches g strictly early. This contradicts the omission of A.

For each reached exterior h let v range over its contacts in C. If their φ-values differ by at most four, use the single label w=1+min φ(v). An arrival at time u from a source due d via v stays in H* up to v, so

    2d−u+2 ≤ 1+φ(v) ≤ u.

Thus 2d−u−2 ≤ w ≤ u as needed. If the range exceeds four use the two separate labels 1+φ(v).

The number D of such double-label targets is at most |A|. Indeed let h have contacts v,w. The four-edge arc opposite v,h,w in their elementary hexagon lies entirely in H = C ∪ I. To see this, close v,h,w by a simple v-to-w path in C. The third edge at h leads to infinity outside H, so it points outside the Jordan curve. The open elementary hexagon in the other sector lies inside that curve. Its other vertices are inside or on the curve. Any of them outside H would have a path to infinity in the complement of H, unable to cross the curve except possibly through h. Such a path would have to enter h through v or w from inside, which is impossible. Thus all other vertices of the hexagon lie in H. If the whole arc lay in H* the φ-values at its ends would differ by at most four. Each double-label target therefore has a guard in A on the arc.

Different double-label targets charge distinct guards. The hexagon charged to a guard a has only h outside H and its open interior lies in the unbounded face of H, via h. The three sectors at a belong to three distinct faces of H. In fact for each pair of edges at a, a simple path in C between their other endpoints closes a cycle separating their common sector from the other two. Thus at most one sector at a lies in the unbounded face, and it determines one elementary hexagon with just one possible h.

After deleting one double-label target if available, Section 3 applies with L=M−1+max(0,D−1). In particular all minimal interior sources together, when nonempty, require just M−1 labels, regardless of whether their dates extend to a 1-Lipschitz height on the full grid.

## 5. A single label with a penalty for shortcuts

For arbitrary S let φ be distance in the filled graph H and put B=max over g in S of d(g)−φ(g). This is nonnegative by the old approaches. The four-edge arc argument in Section 4 with no deleted vertices gives one label w=1+min φ(v) at every reached exterior guard, with

    2d−u−2 ≤ w+B,    w ≤ u.

Indeed the walk to the last contact v gives φ(v) ≤ u−1 and φ(g) ≤ φ(v)+u−d−1. This argument requires no incomparability.

Apply Section 3 with L=m, calling a label old when z=w+B ≤ tᵢ₋₁. Count old uses by the very same service intervals released at z. At a fixed target at most one other use has tᵢ₋₁ < z ≤ tᵢ. For the uses with tᵢ < z we have w ≤ u ≤ tᵢ < w+B. There are none for B=0. Apart from the first of them, the source dates satisfy

    w+1 ≤ d ≤ w+B−3,

because all later sources start strictly after the first cut and the last edge of a walk is at least its second. The intervals [d,u] are disjoint by construction even for charges transferred backwards, since each charge uses an actual walk from the current suffix. Apply the per-target lemma of Section 2 to these later uses. Thus both logarithmic bounds with L=m hold on adding m times the following penalty:

    0                         if B=0,
    1                         if 1 ≤ B ≤ 3,
    2 + ⌊√(18(B−4))⌋          if B ≥ 4.

This interpolates between the height bound and packing when shortcuts are small. The bound of Section 2 remains available regardless of B.

## 6. Sparse incomparable dates on the honeycomb

Use the legal uncontained wall of #4625. Here A(i,j) is adjacent to B(i,j), B(i−1,j), B(i,j−1) and the start is B(0,−1). Fix b,r ≥ 1. Set k₀=b, mⱼ=kⱼ+b−1 and kⱼ₊₁=2mⱼ+4. Put n=2mᵣ₋₁+3. Keep all wall guards gₖ=A(k,0) for −n ≤ k ≤ n and use exactly the b+1 additional targets hᵢ=A(i,3) for 0 ≤ i ≤ b. As in that note, protect g₀ at 1 and g₋ₖ,gₖ at 2k,2k+1 for positive k. Pay all hᵢ on the subsequent b+1 turns. Their old deadlines are at least 4n+5−2b by the wall-crossing argument, sufficient since n ≥ 4b+1.

Select the b positive sources with kⱼ ≤ k ≤ mⱼ in each block. Their dates are 2k+1. No source reaches any other wall guard early by the coordinate speed bound. Every hᵢ is reachable from every source in its block by tⱼ=4mⱼ+7, using the unobstructed row-one route of length at most 2(k−i)+6. After leaving gₖ all these vertices are on the far side of the wall and their old clocks exceed 2n+1 ≥ tⱼ. The next block starts at tⱼ+2. Thus for every nonempty selection of sources the time tⱼ for its first occupied block has F(tⱼ)=tⱼ, all b+1 designated targets accelerated and at most b selected sources due. The upper time limit holds as well, since later selected sources have distinct dates between tⱼ+1 and 2n+1. For each individual target, intervals from different blocks are disjoint, and the b+1 targets can support b sources per block plus a spare. The grid height in #4654 applies unchanged.

Here M=b+1 and |S|=br. Since mⱼ=(3b+2)2ʲ−b−3, K=2n+b+2=(6b+4)2ʳ−3b−4. Consequently |S|=(M−1)(log₂(K/M)+O(1)). Only the designated list and the selected subsets are tested. In this uncontained play the targets are not an actual finite exterior boundary. Other wall guards would need their own overloads in any finite minimum example.

## 7. A chain on the honeycomb

The square-root exponent cannot be reduced using the overload inequalities for arbitrary source subsets, legality and the honeycomb metric alone. As in the escaping examples of #4625, drop the assumption of a minimum finite containment. In an infinite burn we simply designate three terminal guards. They are the only guards apart from the selected sources that early walks from these sources can reach. All clocks are ordinary old burn times and deadlines. We do not claim these three guards lie in an infinite component of the complement of the final burn.

For each integer $n\ge2$ there is a legal finite protection list with $2n$ selected guards, just three such targets, and

$$
\Delta=4(4n+5)(n-1).
$$

Every nonempty subset of selected sources, with all further selected guards reached early also opened, passes the numerical inequality (1) of #4653 with the designated targets substituted for the exterior. The time bound there holds with $K$ the length of the list. The infection escapes.

#### Coordinates and walls

Use the $A,B$ coordinates of #4653 §2. Only $A$ vertices are protected. Consecutive $A$ sites sharing a $B$ are at the triangular steps

$$
\pm(1,0),\quad\pm(0,1),\quad\pm(1,-1).
$$

Thus we can compute ordinary distances to unprotected $A$ vertices, and deadlines to protected $A$ vertices, in units of two turns by using those six steps and stopping on any protected $A$. All dates quoted in the construction are in these units unless stated otherwise. The unobstructed distance for displacement $(u,v)$ is $\max(|u|,|v|,|u+v|)$ by the step bounds and taking cancelling coordinates together.

Set

$$
D=1000n^3,\quad k_i=-6i,\quad
a_i=10n^2+(4n+5)i,\quad L=100n^2,\quad R=2a_1
$$

for $1\le i\le n$. Start at $(0,-D)$. Put guards across the roof $(x,0)$ for $-L\le x\le R$. In each column group with $k=k_i$ and $a=a_i$ add the following guards:

* $(k-1,-z)$ for $1\le z\le a+1$.
* $(k+1,-z)$ for $1\le z\le a+1$ except $z=a$.
* $(k+3,-z)$ for $2\le z\le a+1$.
* $(k,-a-1)$ and $(k+2,-a-1)$.

Call the two roof guards at $x=k-1,k$ the sources of group $i$. The three targets are $(-q,3)$ for $q=1,2,3$. Additional guards used for the calendar will be specified below. They do not interfere with the approaches in the following calculation.

#### Old distances

An unobstructed column $x$ with $-L\le x\le0$ reaches $(x,-z)$ in $D-z$ steps for $1\le z\le a_n+2$. Shift left on the first $|x|$ upward steps and proceed vertically. This works also for an obstructed column up to just below its bottom. Columns with $0\le x\le R$ reach $(x,-1)$ in $D-1+x$ steps by moving right at that level from column zero.

For one group write $p_z=(k,-z)$ and $q_z=(k+2,-z)$ for $1\le z\le a$, and $w=(k+1,-a)$. The only entrance from the unprotected exterior to these sites is the edge from $(k+3,-1)$ to $q_1$. The opening $(k+3,-1)$ is reached at $D-1$ using the diagonal step from $(k+4,-2)$. The $q$-column leads down to $q_a$, then to $w$, which meets $p_a$ and $p_{a-1}$. These and the consecutive edges along the two columns are all internal edges, by the six steps. Thus $q_z$ is reached at $D+z-1$, $w$ at $D+a$ and $p_1$ at $D+2a-1$.

Above the roof, for $-6n-2\le x\le0$ and $y\ge1$, an old approach must cross row zero at some $x'<-L$ or $x'>R$. In the first case it needs at least $D+L+1-6n-2$ steps, by first paying $D$ to get to row zero and then the horizontal change. In the second it needs at least $D+2R+2$, by paying $D+x'$ to cross and at least $x'$ to return. Both bounds exceed

$$
\tau_n=D+2a_n+6n+4.
$$

Consequently each of the two sources in group $i$ has deadline $D+2a_i$, via $p_1$. Their other lower neighbors are blocked. The upper neighbors and all three targets are late. The targets are accessible by going around the right end and approaching on row 2.

Every other wall guard is due by $D+2a_1$. The two outer walls can be approached from neighboring free columns $k-2,k+4$, and the bottom from below. The separator $(k+1,-z)$ for $1\le z<a$ can be approached from $q_z$ by $D+z$. Note $a_n<2a_1$. The remaining roof sites either have an unobstructed column below, or lie at $k+1,k+2,k+3$ and can use $q_1$ or the opening. The exceptional $x>0$ part costs at most $D+R$. This proves the claimed deadline bound.

#### Filling the calendar

Put $\tau_i=D+2a_i+6n+4$. Let $N$ count the wall guards other than the $2n$ sources. Add $m_1=2\tau_1-N-2$ guards of deadline $\tau_1$, and $m_i=2(\tau_i-\tau_{i-1})-2$ of deadline $\tau_i$ for $2\le i\le n$. These are nonnegative. For example $N+2n\le L+R+1+n(3a_n+3)<D$, and $\sum_{i=2}^n m_i<D$.

Use coordinates $(u,v)=(x,y+D)$ relative to the starting site. For the first batch choose any $m_1$ sites from the two segments

$$
v=-\tau_1,\quad 0\le u\le\tau_1,
\qquad
u=-\tau_1,\quad 0\le v\le\tau_1.
$$

The first segment has shortest approaches by $(1,-1)$ steps followed by $(0,-1)$ steps. To the second take $(-1,1)$ first then $(-1,0)$. These approaches are clear, as the latter path is already far to the left when high enough to meet any of the walls. In later batches choose $u=\tau_i$ and distinct $v$ in $[-D+1,-1]$, distinct across all later batches together. Move by $(1,-1)$ and then $(1,0)$. No previous batch interferes. This gives each added guard its exact full-grid distance as deadline. None lies on the old distance witnesses above, including the route around the right end. They can never be reached early from a source, by the triangle inequality.

In actual turns the number due by $t_i=2\tau_i$ is exactly $t_i$ for every $i$. Up to the first batch all earlier wall obligations fit since there are fewer than $D$ and none is due before $2(D-a_n-1)$. Between consecutive batches only the next two sources become due. Their common actual deadline exceeds the preceding batch time by $2(2(4n+5)-6n-4)>2$. The three targets have deadlines at least $t_n+4$ by the explicit upper-region lower bounds. Thus $F(t)\le t$ at all times and sorting by deadline yields a legal play with $K=t_n+3$ listed guards. There is an infinite unprotected path straight down column $x=-1$ from just left of the start. If continued placements are desired, an infinite reserved path can be avoided by choosing fresh sites arbitrarily far away each turn.

#### Early walks and overload

Each source $(r,0)$ of group $i$ can go up to $(r,1)$, across row 1 and then up twice to any target, in at most $6n+4$ triangular steps. It can similarly go along row 1 to just above either source of any group $j>i$ and descend in time strictly before that source's deadline. Every intervening $B$ is also late. Its incident $A$ sites above the wall have the lower bounds just proved, and any incident roof sites are protected. No other wall guard can be reached early, since all its deadlines are at most the initial source deadline. Neither can any calendar filler be reached early.

Take any nonempty subset with least group $i$. At time $t_i$ all three targets are accelerated past the cut and at most two guards in the opened closure were due. Since $F(t_i)=t_i$, this gives the required strict overload. Also the closure has size at most $2(n-i+1)$ and $K=t_n+3$, giving $t_i\le K-|\mathrm{closure}|-1$. Independence holds because all guards are $A$ vertices. This exhibits square-root reuse with the overload test on all subsets in a legal escaping play. It leaves open additional constraints specific to minimum containments, including the normalization on contact gaps for *all* guards and tests using arbitrary additional guards as sources.

Each selected source itself has all three neighbors in the old burn. Its unique earliest contact is the lower $B$ vertex reached from $p_1$, and both other contacts are late by the upper-region bound. Thus opening a subset of selected sources and its earlier-walk closure cannot expose additional sites outside the old burn and the opened vertices. The three targets are designated stopping sites. The old burn is cofinite because deleting finitely many vertices of the honeycomb leaves just one infinite component. Thus the actual exterior target set is empty. Global singleton normalization also fails. For instance the three neighbors of $B(k-1,-a-1)$ are protected.

#### Optional strengthening with three disjoint routes per pair

Replace only the target at $(-3,3)$ by $(-6n-2,3)$. All the preceding bounds are unchanged, including the upper-region estimate. Now one can take three internally disjoint early walks to distinct targets from the sources at $k-1,k$, with either source duplicated. The first steps use $B(k-2,0),B(k-1,0),B(k,0)$ respectively. The middle first step is available to either start. Continue up to the three respective $A$ vertices of row 1.

* The left path goes left along row 1 and then up to the leftmost target.
* The middle path goes up to row 2 before heading right to $x=-2$ and then up to its target.
* The right path goes right on row 1 to $x=-1$ and then up to its target.

If the left path turns immediately after a leftward step, omit the backtrack at the last intervening $B$ vertex, going directly from it to row 2. These routes share no vertices after leaving their starts. Each arrives by $t_i$. The two sources of each group can be paid at their deadline and one turn earlier, and the targets on the final three turns. To realize this, reserve those two turns in each interval between successive batches and fill all other positions with the guards due at the end of that interval, paying the $N$ non-source wall guards first in the first interval. Thus the intervals from the source slots to their deadlines plus distance to the designated target set are disjoint between different groups. This version even satisfies the disjoint-route test of PR #376 for the selected sources and designated terminals with this order. The separate interval tests of #4513 also hold for these sources since every represented group contributes three distinct target intervals, disjoint in time from those of any other group.

#### A single chain and two designated terminals

Alternatively retain only the two targets $(-6n-2,3)$ and $(-1,3)$. Keep **both** roof guards per group and all calendar fillers, selecting only the source $(k_i,0)$ of each group. Its twin $(k_i-1,0)$ remains an interior guard through which early walks may continue. Both are singleton holes, and the selected guards form a chain. From $(k_i,0)$ take the two disjoint arms starting through $B(k_i-1,0)$ to the left and $B(k_i,0)$ to the right, using row 1 and turning up at the respective terminal columns.

For any nonempty selected subset with first group $i$, opening its entire earlier-walk closure opens exactly one guard due by $t_i$. Its twin has the same deadline, so cannot be reached strictly early from this subset. All later pairs can be reached and opened. Both targets advance, $F(t_i)=t_i$ still holds, and $K=t_n+2$ gives $t_i\le K-(1+2(n-i))-1$. Thus even a chain of $n$ selected guards and two designated targets realizes square-root growth for the full selected-subset overload test. This variant needs the distinction between selected starts and further interior guards in their closure.

## 8. A minimum example on a different graph

For any r ≥ 1 take dates s₀ = 8, sⱼ₊₁ = 2sⱼ + 6. Put L = 2sᵣ₋₁ + 5 = 14·2ʳ − 7, K = L+2. There will be one guard due on each turn 1 through L. On a selected date s this is an interior guard gₛ. All remaining dates have exterior guards fₜ. Two further exterior guards h₀,h₁ are due at 2L+1.

Construct a finite core with these edges.

* Start with a path p₀,...,p_L, rooted at p₀. From p_L run two separate paths q_L,...,q₁,h₀ and z_L,...,z₁,h₁. The first edges are p_L q_L and p_L z_L.
* For each selected date s join gₛ to pₛ₋₁. Include the two paths gₛ xₛ qₛ₋₁ and gₛ yₛ qₛ₊₁ and the rung qₛ wₛ zₛ. These add four new vertices gₛ,xₛ,yₛ,wₛ.
* For 1 ≤ t < 8 join fₜ to pₜ₋₁. For every selected s create a separate private path to each fₜ with s < t ≤ 2s+5. Its start is an anchor at distance s−1 from p₀ in an auxiliary tree rooted at p₀. The path length is t−s+1. All anchors are distinct leaves of the auxiliary tree, and the private paths have disjoint new vertices.
* One concrete auxiliary tree starts with a spine a₀ = p₀,a₁,... and stops at the last required branching index. For each s let m = ⌈log₂(s+5)⌉ and attach a full binary tree of height m by joining its root to a_{s−2−m}. Its leaves have depth s−1. The branching indices are positive and strictly increasing, since the argument s+5 more than doubles with each new date and m increases by at most two. Choose s+5 leaves. Delete unused branches if desired.
* At each fₜ and each hᵢ attach two children followed by a full infinite binary tree below each child. No other edges are present.

The graph has maximum degree three, including at the origin. Draw p, q, z in three parallel rows in increasing index order. Draw the g paths between p and q, with disjoint windows [s−1,s+1], and the rungs between q and z. Join the right ends through p_L on the outside. The f and h trees attach in the unbounded face. This is planar. Each individual g window contains a six-cycle. A cycle using an edge of the p path must reach another window or p_L along p, with distance more than six. In the two upper rows two different rungs give length at least six, also counting the end through p_L as a rung. A cycle using the four-edge arc qₛ₋₁ xₛ gₛ yₛ qₛ₊₁ has length at least six since its endpoints are nonadjacent. Thus the girth is six.

### The deadlines and a feasible play

Delete the indicated guards and take the origin component C. Its distances are i on pᵢ, depth in the auxiliary tree and along its private paths, 2L+1−i on both qᵢ and zᵢ, 2L+2−s on wₛ, 2L+3−s on xₛ and 2L+1−s on yₛ. Each label is realized by a path, and changes by one on every edge of C. These labels give the stated deadlines. Their parities extend to a bipartition including guards and trees. All guards are independent. There is one earliest contact at each guard, and the later contacts of gₛ are at least four turns later. Its three neighbors lie in C. As in PR 376, E comprises the boundary guards in all infinite components of the complement of C. Each fₜ and each hᵢ has its own such component.

Protect each guard due through L at its deadline, then h₀,h₁ on L+1,L+2. This is feasible. F(t)=t for 0 ≤ t ≤ L.

### Why even an arbitrary strategy needs all K guards

Whenever a vertex with two fresh full binary subtrees burns, and those subtrees have no earlier protection, containment is impossible. At the next turn one protection misses at least one of the two branches entirely, and induction continues from its burning child. This reasoning allows arbitrary remote prepayments.

Take a feasible finite burn of minimum boundary size and schedule only its boundary, leaving unused turns idle. Every exterior tree root fₜ or hᵢ is outside this burn. Indeed if it burned, at least two boundary guards would lie in its descendant tree, one on each child branch. The first such protection must have come no later than the turn the root burned, by the fresh-subtrees argument. Replace that protection by protection of the root on the same turn and discard all others in its tree. The sole entrance to this tree is its root, so the resulting burn can only shrink and the boundary size strictly decreases. This contradicts minimality.

Now induct on the forced turns 1 through L. At a filler turn t all earlier turns have gone to the designated guards. The predecessor of fₜ is already burning along its original path. Since fₜ must remain unburned and was not previously protected, it must be protected now.

At a selected turn s suppose gₛ is omitted. Its predecessor pₛ₋₁ is burning, so gₛ burns at turn s. There are s+5 private paths to the intervening fₜ from anchors already burning by s−1. Besides these, there are two paths from gₛ to h₀,h₁,

    gₛ xₛ qₛ₋₁ qₛ₋₂ ... q₁ h₀
    gₛ yₛ qₛ₊₁ qₛ wₛ zₛ zₛ₋₁ ... z₁ h₁.

Their lengths are s+1 and s+5, so both deadlines along these paths are at most 2s+5. The s+7 paths have pairwise disjoint vertices after their burning starts. No earlier protection has met them. Each needs a protection on it by 2s+5 since the exterior roots cannot burn. There are only s+6 turns from s through 2s+5 inclusive. This contradiction forces gₛ as claimed.

After turn L, p_L has burned, and the disjoint branches to h₀,h₁ each still need one protection. Thus K is minimum. In a minimum burn these two last boundary protections must lie on those two branches, one on each. Any protection strictly before the endpoint of a branch has deadline at most 2L by its direct path, while the original endpoints both have deadline 2L+1. All first L forced guards still have their original deadlines by their untouched direct paths. The original boundary therefore minimizes the cumulative profile lexicographically as well.

### Incomparability and exact overload

On the core assign the height i to pᵢ, i−1 to qᵢ,zᵢ, s to gₛ,wₛ, s−1 to xₛ,yₛ, and −1 to h₀,h₁. Use depth on the auxiliary tree and its paths, t on fₜ. Every edge changes the height by one. Consequently no selected source can arrive strictly before the deadline of another selected source or of any fₜ. Both displayed paths to hᵢ are early because every visited vertex after the source has clock at least L+1, while their arrivals are at most 2s+5 ≤ L. Hence M=2 and |S|=r=log₂((K+5)/14), with all interior guards selected. For any nonempty subset with first date s, at t=2s+5 the overload of #4653 is exactly two accelerated exterior guards against one removed obligation and zero slack. The upper time limit t ≤ K−|R|−1 follows because all other members of R have distinct dates after t through L. This is a genuine minimum example on a different graph.

### A variant with comparable sources

The same forced calendar also allows a chain. Given n ≥ 2 choose B=4n+8 and the dates sᵢ=Bi for 1 ≤ i ≤ n, L=B(n+1)−1. Keep the p path through p_L but take the two returning paths from p_L through q_Q,...,q₁ and z_Q,...,z₁ with Q=4n+1. For each sᵢ keep the contact p_{sᵢ−1}, using the same two paths and rung on the q,z rows centered at jᵢ=4i instead of sᵢ. Keep the early fillers through s₁−1 on the p path, then use B−1 private paths for all sᵢ < t ≤ sᵢ+B−1 anchored at depth sᵢ−1. The spine construction now takes m=⌈log₂(B−1)⌉ and branching indices sᵢ−2−m.

The degree, planarity and girth arguments are unchanged. In the old burn T(qⱼ)=T(zⱼ)=L+Q+1−j. At j=jᵢ±1 these labels are even like sᵢ, as required for the length-two paths from g. The targets have deadlines L+Q+1. All later contacts at each g again come at least four turns after its first. The two disjoint escape lengths are jᵢ+1 and jᵢ+5, both at most B−1. Together with the B−1 private filler paths they demand B+1 payments in the B turns from sᵢ through sᵢ+B−1 if g is omitted. The previous forcing argument and the two final disjoint paths again give minimum size K=L+2 and the lexicographically least cumulative deadlines.

For k>i the walk from the guard at sᵢ through y, along q from jᵢ+1 to jₖ−1, and then through x to the guard at sₖ, takes 4(k−i)+2 steps. Its intermediate clocks exceed L, and it arrives strictly before sₖ. Thus these guards form a chain. Even if a walk reenters p via an accelerated guard, all fillers from s₁ onward lie in the separate auxiliary tree. Any walk reaching it from the selected guards must pass the origin of clock zero. The initial p fillers have deadlines before the first source. So no filler can be reached early. For any subset starting at sᵢ take t=sᵢ+B−1. Its closure contains precisely one guard due by t, both h are accelerated and F(t)=t. The horizon K−|R|−1 exceeds or equals t by (B−1)(n−i). Hence M=2 and the spread of source deadlines is B(n−1), giving n of order the square root of the spread. Again the graph is not the honeycomb.

## What remains open

The examples in Sections 6 and 7 test only the indicated subsets and designated terminals. A better bound in a minimum honeycomb containment could exploit overloads for the other wall guards or additional global geometry. Section 8 changes the graph. The original containment question remains open. This is a written argument with no claim of Lean verification.

Research and review with Codex for TheBeems.
