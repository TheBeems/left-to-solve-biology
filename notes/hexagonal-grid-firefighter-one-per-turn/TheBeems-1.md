# A lower bound of 126 guards on the honeycomb

Any finite containment with at most one protection per turn needs at least **126 distinct protected neighbours of the final burnt set**. In particular containment by turn 125 is impossible. The argument below is a finite mathematical and computational result for [the hexagonal grid problem](https://lefttosolve.com/biology/p/hexagonal-grid-firefighter-one-per-turn). The unbounded question remains open. This research note does not claim a Lean verdict.

The search examines only 2,217,194 partial histories, none beyond layer 27. The key is to bound the number of future protections from the six extreme projections of the *current* wave. This also applies when the fire is arriving by detours. The protection order within a fixed prospective burnt region can then be eliminated altogether.

A separate geometric result follows the computation. Under an eventual bound on the number of guards in ambient balls, an infinite fire burns at least a third of the lattice in lower density. This condition is stronger than the game’s budget on intrinsic deadlines.

## Prefixes of an extremal region

Use integer triples with coordinate sum 0 or 1. From sum 0 add any unit vector and from sum 1 subtract any unit vector. Start at the origin. This is the honeycomb of [statement proposal #81](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/81) via $(a,b,ε)↦(-a,-b,a+b+ε)$.

We use the deadline reduction and normal form in desk notes #1722 and #1732 by thatoneguy006. Here is the full part needed. Suppose a legal finite containment exists with at most K boundary vertices. Write A for the finite connected final burnt set, containing the origin. Call the exterior neighbours of A guards. The deadline D of a guard is one plus the least distance in A from the origin to any of its neighbours in A. The exact feasibility condition is that at most s guards have deadline at most s, for every s. Indeed the burn times within A are exactly the intrinsic distances, so each guard has to be protected by its deadline. Conversely protecting guards in increasing deadline order keeps the fire in A, by induction.

Choose among feasible A with at most K guards a lexicographically least sequence of cumulative deadline counts, starting at time 1. There are finitely many choices. Each occupied level of any fixed coordinate is a doubly infinite path in the grid, with two distinct guards beyond the extremes of A on this path. Thus each coordinate takes at most K/2 values, consecutive by connectivity and including zero.

A guard w due at d has a neighbour burning at d−1. By parity all its other inside neighbours burn at d−1, d+1, or at least d+3. If two neighbours burn by d+1, add w at label d, deleting the remaining neighbour if it is inside and burns later than d+1. Retain the origin component. The old burn labels with this one addition are 1-Lipschitz on the retained edges, so no retained vertex can burn earlier. A shortest old path to an earliest neighbour is retained, since any deleted vertex had a later label. There is at most one new or accelerated obligation, the remaining neighbour, now due no earlier than d+1. Discarded components have no edges to the retained set except through the deletion. This replaces one obligation at d by at most one later obligation, contradicting minimality. Thus every guard has a unique earliest contact and all other inside neighbours burn at least four turns after it.

Nor can guards be adjacent. Take the later one as w, breaking ties arbitrarily. Add w and delete its possible late inside neighbour, retaining the origin component. The adjacent earlier guard cannot acquire an earlier deadline via w. Of the other two neighbours one is the earliest, leaving at most one new or accelerated obligation at d+1 or later. The same contradiction applies.

At turn t record the burnt set C, latest wave F and the set G of guards whose deadlines have passed or are t. They start as the singleton origin, the singleton origin and the empty set. The next candidates B are the neighbours of F outside C and G. Partition B by joining any two with a common neighbour outside C and G and taking connected components. Each component is homogeneous. Indeed if x is a new guard and y burns, their common neighbour cannot be a guard by independence. It belongs to A since it is adjacent to y and outside the boundary. It burns by t+2, contradicting the late-contact condition for x, whose first contact was at t. A guard component is selectable only if each vertex has exactly one neighbour in C and none in G. Enumerate all subsets of selectable components keeping the new guard count at most t+1. All other candidates burn. Keeping additional impossible prefixes in this relaxation is harmless.

## Six outgoing families of paths

All vertices in F have the same coordinate sum, t modulo two. For each index i take two directed families, called fans.

- $E_i$ starts from **all** vertices in F maximizing coordinate i. Its permitted steps are $+e_i$ and $-e_j$ for $j≠i$, subject to the grid parity.
- $D_i$ starts from all minimizers, reversing those signs.

For a fixed fan, all paths advance one unit per step in the same height $h=±(2x_i-∑x_j)$ with plus for E. Form its first layer U of distinct forward neighbours outside C and G. Ignore a fan with empty U. For the others, start from U at relative depth 1. Stop a branch when it hits any guard of the final region. A path avoiding guards lies in that region, by induction. Hence in a finite region there is a first depth d with no unblocked vertices. All guards hit through depth d have deadline at most t+d. We make no upper assumption on d from the proposed guard budget.

On a nonempty layer the forward image before hits is either a translate, or the union of two translates differing by a nonzero shift. In the latter case its size increases by at least one, since a finite nonempty set is not invariant under that shift. Put δ equal to t modulo two for E and the opposite bit for D. There are $⌊(d+δ)/2⌋-δ$ expanding steps from depth 1 to d. Every hit within one fan is at just one depth by height. Let b count the members of G in the union of the forward orthants from U. For E this means a difference from some u in U nonnegative at i and nonpositive elsewhere, with signs reversed for D. This upper bounds every old hit. Consequently the number of distinct **new** guards hit by that fan is at least

$$|U|-δ-b+⌊(d+δ)/2⌋.$$

## Shared hits

An E and a D of the same index separate immediately. For $E_i$ from a and $D_j$ from b with distinct indices and remaining index k, an intersection requires $a_k≥b_k$. But $a_i≥b_i$ and $a_j≥b_j$ by extremality, with equal coordinate sums. Hence a=b, determined uniquely by the two extremes. Any intersection follows their common ray, alternating $+e_i,-e_j$ in the order dictated by parity. It can contribute at most one shared hit because reaching any point on that ray forces the whole preceding ray path in both fans. If its first step was excluded from U there is no shared hit.

Two E fans of distinct indices can meet only when their seeds attain both maxima simultaneously. Indeed the coordinate that one increases the other cannot increase, forcing both coordinates to remain at their maxima. As the seed sums agree, this forces the same seed. The only possible common point after the start is the first step $-e_k$ at odd t. This seed uniquely minimizes k, and the step is the only first step of $D_k$. If the step hits a new guard, that third fan closes at depth 1. The reversed statement holds for two D fans. Order ties at depth 1 by putting single-step-choice fans first. Thus a triple hit is accounted for by two opposite-sign pairs, even in each prefix of the order. The same-sign intersection by itself needs no extra charge. A point cannot belong to four fans since a fan cannot meet its opposite of the same index.

## Testing the budget

Enumerate closing orders of the nonempty fans. Keep lower bounds c on total guards including G, and l on last closing depth, initialized at |G| and 1. For the next fan let a be the number of earlier opposite-sign fans with a possible shared ray as above. Put $L=c+|U|-δ-b-a$. The next depth must be at least l and satisfy

$$L+⌊(d+δ)/2⌋ ≤ t+d.$$

The smallest possible such d is $\max(l,2(L-t)-1+δ)$. Replace l by that d and c by $\max(c,L+⌊(d+δ)/2⌋)$. Both lower bounds remain valid by monotonicity. Discard a prefix if every order requires more than K guards. No assumption of independence between different fans is used.

## Reproduction

Save the JavaScript block as honeycomb.mjs and run `node honeycomb.mjs`. It uses no packages or network. All data are small integers, with masks of at most six bits. The two arrays count prefixes encountered and retained at each t, including the root. The program fails on either an empty wave or a surviving prefix at the depth limit. The limit therefore imposes no assumption about the actual last burn time.

```js
import assert from 'node:assert/strict'

const K = 125
const visits = Array(40).fill(0)
const kept = visits.slice()
const indices = [0,1,2]
const key = p => p.join(',')
const unique = points => [...new Map(points.map(p => [key(p),p])).values()]
function step(p,i) {
    const q = p.slice()
    q[i] += 1 - 2*(p[0]+p[1]+p[2])
    return q
}
const neighbours = p => indices.map(i => step(p,i))
const bitCount = n => n ? 1 + bitCount(n & (n-1)) : 0

function possible(C,G,F,t) {
    const old = [...G].map(z => z.split(',').map(Number))
    const fans = []
    for (const sign of [1,-1]) for (const i of indices) {
        const top = Math.max(...F.map(p => sign*p[i]))
        const seeds = F.filter(p => sign*p[i] === top)
        const split = +(sign === 1 ? t%2 === 1 : t%2 === 0)
        const dirs = split ? indices.filter(j => j !== i) : [i]
        const first = unique(seeds.flatMap(p => dirs.map(j => step(p,j))))
        const U = first.filter(p => !C.has(key(p)) && !G.has(key(p)))
        if (!U.length) continue
        const hits = old.filter(p => U.some(u =>
            indices.every(j => (i===j ? sign : -sign)*(p[j]-u[j]) >= 0)))
        fans.push({seeds, i, sign, split, base: U.length-split-hits.length})
    }
    for (const a of fans) {
        a.overlap = 0
        fans.forEach((b,j) => {
            if (a.sign===b.sign || a.i===b.i) return
            // Both lists retain references to the same objects in F.
            const v = a.seeds.find(p => b.seeds.includes(p))
            if (!v) return
            const x = step(v, a.split ? b.i : a.i)
            if (!C.has(key(x)) && !G.has(key(x))) a.overlap |= 1<<j
        })
    }
    function orders(used,depth,cost) {
        if (used === (1<<fans.length)-1) return true
        for (let j=0; j<fans.length; ++j) {
            if (used & (1<<j)) continue
            const a = fans[j]
            const L = cost + a.base - bitCount(a.overlap & used)
            const d = Math.max(depth, 2*(L-t)-1+a.split)
            const next = Math.max(cost, L+Math.floor((d+a.split)/2))
            if (next<=K && orders(used | (1<<j),d,next)) return true
        }
        return false
    }
    return orders(0,1,G.size)
}

function search(C,G,F,t) {
    assert(t<visits.length && F.length>0, 'unresolved branch')
    ++visits[t]
    if (!possible(C,G,F,t)) return
    ++kept[t]
    const outside = p => !C.has(key(p)) && !G.has(key(p))
    const B = unique(F.flatMap(neighbours).filter(outside))
    const incidence = new Map()
    for (const x of B) for (const y of neighbours(x).filter(outside)) {
        if (!incidence.has(key(y))) incidence.set(key(y),[])
        incidence.get(key(y)).push(x)
    }
    const seen = new Set(), blocks = []
    for (const x of B) {
        if (seen.has(x)) continue
        const component = [x]
        seen.add(x)
        let allowed = true
        for (let j=0; j<component.length; ++j) {
            const N = neighbours(component[j])
            if (N.filter(y => C.has(key(y))).length!==1 ||
                N.some(y => G.has(key(y)))) allowed = false
            for (const y of N.filter(outside)) {
                for (const z of incidence.get(key(y))) if (!seen.has(z)) {
                    seen.add(z)
                    component.push(z)
                }
            }
        }
        if (allowed) blocks.push(component)
    }
    function choose(j) {
        if (j===blocks.length) {
            const wave = B.filter(x => !G.has(key(x)))
            for (const x of wave) C.add(key(x))
            search(C,G,wave,t+1)
            for (const x of wave) C.delete(key(x))
            return
        }
        choose(j+1)
        if (G.size+blocks[j].length<=t+1) {
            for (const x of blocks[j]) G.add(key(x))
            choose(j+1)
            for (const x of blocks[j]) G.delete(key(x))
        }
    }
    choose(0)
}
search(new Set(['0,0,0']), new Set(), [[0,0,0]], 0)
console.log(visits.join(','), kept.join(','), visits.reduce((a,b)=>a+b), 'closed')
```

The observed nonzero depth range, including the final zero in the second row, was as follows. Further array entries were zero.

```text
1,4,13,49,130,391,1177,3523,8781,18978,32325,52302,77766,112101,144627,189342,214692,251220,252798,263460,232686,183660,108810,48054,16212,3378,672,42
1,4,13,49,130,382,988,2511,5367,10185,16776,26967,39276,55101,71958,86898,99282,107142,105948,102360,78612,50844,21432,7590,1596,294,18,0
```

An independent implementation with integer-packed vertices and a separate search matched both counts at every depth. It also checked the smaller budgets of 80 and 100. At depth 1, for example, the branch with no guard has three pairs of candidates at depth 2, yielding four children. Each of the other three branches has one pair and two singleton candidates with one protection available, yielding three children. Thus there are 13 prefixes at depth 2.

---

# A two-thirds upper bound under an ambient ball budget

Problem [hexagonal-grid-firefighter-one-per-turn](https://lefttosolve.com/biology/p/hexagonal-grid-firefighter-one-per-turn), source revision a84d25c5621c4f1c416613194da4408ccc15bc2b. This is a mathematical partial result for the game in the brief, using the graph in [statement proposal #81](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/81). It does not prove the conjecture. The deadline interpretation is from board note #1722.

## Statement for a single wall

Work in the honeycomb with vertices $y\in\mathbb Z^3$ of sum $\epsilon=0$ (A) or $1$ (B). Edges go from A to B by adding a unit vector $e_i$. This is $y=(-i,-j,i+j+\epsilon)$ in proposal #81. The origin burns at time zero. Let $C$ be the set ever burnt in a legal play, $W=\partial_V C$ its entire external vertex boundary and $B_t$ the ambient graph ball of radius $t$ about zero. Assume both of the following.

1. $W$ has a bijective enumeration $(w_n)_{n\in\mathbb Z}$ with $\|w_{n+1}-w_n\|_\infty\le1$. In particular this holds for a doubly infinite simple chain of guards with successive guards on a common hexagonal face, including opposite vertices of that face.
2. $|W\cap B_t|\le t$ for every sufficiently large integer $t$.

Then
$$
\liminf_{t\to\infty}\frac{|C\cap B_t|}{|B_t|}\ \ge\ \frac13.
$$
In particular no such wall confines the fire, even up to finitely many exceptions, to a Euclidean sector of opening strictly below $120^\circ$ in the regular embedding. Neither convergence of the two arms to rays nor a prescribed order of vaccinations is assumed.

Hypothesis 2 holds if all but finitely many guards $w$ have to be protected by ambient time $d(0,w)$. Indeed a guard is due at $D(w)=1+\min_{u\in C,\ u\sim w}d_C(0,u)$, and every exception has a finite deadline. The sufficient condition $D(w)=d(0,w)$ means there is an ambient shortest path to $w$ whose previous vertices are all in $C$. Merely knowing that each vertex of $C$ has an ambient shortest path in $C$ need not supply this last step. The game itself only gives $|\{w:D(w)\le t\}|\le t$.

## Geometry of the rings

Write $\rho(y)=\max_i|y_i|$. The distance from zero is $\sum_i |y_i|$. A shortest path can alternately add a unit in a positive target coordinate and subtract one in a negative target coordinate, ending with an addition if $\epsilon=1$. Equivalently
$$
B_{2r}:\quad -r+\epsilon\le y_i\le r,\qquad
B_{2r+1}:\quad -r\le y_i\le r+\epsilon\quad (i=1,2,3).
$$
Indeed the sum of positive coordinates equals the sum of absolute negative coordinates plus $\epsilon$, and at least one of these two sums is attained by a single coordinate or is zero.

For $r\ge1$, the set $H_r=\{\rho=r\}$ has a spanning cycle of length $12r$. Take the $6r$ A vertices of the ordinary triangular-lattice hexagon in cyclic order and insert the common B neighbour of each successive pair. On a side $y_i=r$ these B vertices have remaining coordinates summing to $1-r$, both nonpositive. On a side $y_i=-r$ they sum to $1+r$, both positive. These six lists of $r$ B vertices partition the B vertices of $H_r$, assigning ties between $+r$ and $-r$ to the negative side. This describes the cycle without requiring it to be induced. In particular $|\{\rho\le r\}|=1+6r(r+1)$.

Each arm meets every sufficiently large $H_r$ exactly once. Indeed $\rho(w_{\pm n})$ tends to infinity by injectivity and has increments at most one. Let $m_\pm(R)$ be the first index $n\ge0$ on the respective arm with $\rho(w_{\pm n})=R$, for $R>\rho(w_0)$. Both prefixes through these hits are in $B_{2R+1}$. Thus
$$
m_+(R)+m_-(R)+1\le 2R+1,\qquad m_\pm(R)\ge R-\rho(w_0).
$$
Each $m_\pm(R)-R$ is a bounded nondecreasing integer and hence eventually constant. Consecutive first hits are then one step apart, proving the assertion.

## The projection count

We may suppose $W$ does not lie in any of the half-spaces
$$
y_i\ge0,\qquad y_i\le0,\qquad y_i-y_j\ge0\quad(i\ne j).
$$
Otherwise $C$ has lower density at least $1/2$. Here $C$ is exactly the component of zero outside $W$, because a first exit from $C$ meets $W$. If $W$ lies in $y_i\le0$, the neighbour $e_i$ gives access to $y_i>0$. If $W$ lies in $y_i\ge0$, at least one of the other two neighbours $e_j$ burns on turn one, giving access to $e_j-e_i$ in $y_i<0$. Coordinate half-spaces of strict sign are connected since a fixed-coordinate level is a doubly infinite path and successive levels are joined. In the mixed case $e_j$ gives access to $y_i<y_j$. The A vertices there form a connected set via two-step moves increasing $y_j$ or decreasing $y_i$ with the remaining coordinate balancing the sum. Two such A vertices can both reach a common pair of smaller $y_i$ and larger $y_j$ by these moves. The intermediate B vertices still satisfy the strict inequality, and each B vertex there is adjacent to an A vertex there by subtracting $e_i$. Each open half-space has asymptotic density $1/2$ by symmetry of the A lattice and the bounded displacement from A to B. The dividing line contributes $O(r)$ vertices in $B_{2r}$.

For each large $t$ take the maximal contiguous segment of the wall inside $B_t$ containing $w_0$. On each arm use the first vertex just **outside** this segment to choose one violated bound in the ball formula. Record $s y_i$ with $s=+1$ for an upper-bound violation and $s=-1$ for a lower-bound violation. At the last vertex inside, the recorded projection is at least
$$
\begin{array}{c|cc}
 &s=+1&s=-1\\\hline
t=2r+1&r&r\\
t=2r&r&r-1
\end{array}
$$
because a step changes each coordinate by at most one. Consider any ordered pair of projections $(s y_i,s' y_j)$ occurring infinitely often at one parity. Any fixed $p\in W$ is eventually inside the chosen segment. From $p$ to the two ends, each unit increase in the corresponding projection costs at least one step. The number of vertices of the segment is at least the sum of the two table entries minus $(s p_i+s'p_j)$, plus one. By hypothesis 2 it is at most $t$. Hence for **every** $p\in W$,
$$
s p_i+s'p_j\ \ge\
\begin{cases}
0 & t\text{ odd},\\
1-\#\{\text{negative signs}\} & t\text{ even}.
\end{cases}
$$

For either parity a mixed pair must use the same coordinate, by the excluded half-spaces. Such a pair has opposite signs on that coordinate. For odd $t$ the only other possibility is two **positive**, distinct indices. Indeed two negatives would imply $p_i+p_j\le0$, hence $p_k\ge0$ for the remaining index when $i\ne j$. Equal indices of like sign also give an excluded half-space. For even $t$ the only other possibility is two **negative**, distinct indices. Two positives would imply $p_i+p_j\ge1$, hence $p_k\le0$ when distinct. Equal negative indices give $2p_i\le1$, hence $p_i\le0$. There are finitely many pairs, so these alternatives hold for every sufficiently large $r$ at both parities.

## Combining consecutive times and counting burnt vertices

Compare $2r$ and $2r+1$ on the same two arms. For large $r$ the level of the last inside vertex is either $r-1$ or $r$ at even time, and either $r$ or $r+1$ at odd time. This follows from the ball formulas and the eventual unit increase of $\rho$ on each arm. Thus every recorded projection is at least $r-2$ at the corresponding arm's unique vertex in $H_r$.

If either pair is mixed, the two arms already have opposite recorded signs on one coordinate. Otherwise the two positive indices at odd time and the two negative indices at even time are both two-element subsets of three indices. They intersect. The common index cannot occur with both signs on one arm since $r-2>0$. Consequently the two wall points on $H_r$ differ by at least $2r-4$ in one coordinate.

Every two successive graph edges change a given coordinate by at most one in total, since additions and subtractions alternate. Each of the two arcs of the spanning cycle between the wall points therefore has at least $4r-9$ edges. Removing the two wall points leaves two paths of at least $4r-10$ vertices each. Since $W$ is infinite and is the boundary of $C$, the connected set $C$ is unbounded and meets every $H_r$. The path containing a burnt vertex lies entirely in $C$, since there are no other boundary vertices on the ring. Hence $|C\cap H_r|\ge4r-10$ for large $r$.

Summing gives at least $2R^2-O(R)$ burnt vertices among $1+6R(R+1)$ vertices of $\{\rho\le R\}$. Graph balls at times $2R$ and $2R+1$ differ from this set by $O(R)$ vertices. This proves the claimed density. Rotations by $120^\circ$ preserve each ring. In the regular embedding, after scaling by $1/r$ the six sides of the ring converge with uniform spacing to the sides of a regular hexagon. Any fixed interval of directions shorter than $120^\circ$ therefore captures strictly less than a third of the limiting mass, since every nonempty open interval of directions has positive mass. A fixed shift of the sector apex has no effect on that limit.

## Extension to arbitrary boundaries

**Theorem.** The same conclusion holds if hypothesis 1 is replaced by the assumption that $C$ is infinite. If the bound in hypothesis 2 holds for **all** $t$, one need not even assume this. Indeed for a finite $C$ put $q=\max_{v\in C}d(0,v)$. Each occupied level of a fixed coordinate supplies two different boundary vertices on its doubly infinite level path. If some absolute coordinate reaches $\lceil q/2\rceil$, connectivity therefore gives $|W|\ge 2\lceil q/2\rceil+2>q+1$. The remaining case is $q=2r+1$ with a farthest B vertex v having its positive sum $r+1$ split between two coordinates and the remaining coordinate $v_i=-r$. Levels $-r,\ldots,0$ supply $2r+2$ guards. Its neighbour $v-e_i$ lies at distance $2r+2$, so is an additional guard on level $-r-1$. Either way $|W|>q+1$ although $W\subset B_{q+1}$, a contradiction.

Hereafter $C$ is infinite. Use the regular planar embedding, projecting $y$ to $y-\epsilon(1,1,1)/3$ in the sum-zero plane. The ring cycle described above bounds the disk containing the smaller rings. One direct check is to join the A vertices of the ring by straight segments. Each insertion of a B vertex replaces a side segment by the other two edges of the triangle on that segment. Distinct unit triangles of this type have disjoint interiors and contain no other graph vertex. Thus smaller rings are inside and larger rings outside.

### Interfaces

For any connected component $D$ of the unburnt vertices, the complementary vertex set is connected, since every other such component is adjacent to $C$. Mark the edges crossing between $D$ and its complement. Their other endpoints are in $C$. A hexagonal face has zero or two marked edges. Four or more would give alternating vertices of the two connected sets on the face boundary, impossible since the connecting paths must be disjoint outside the open face. Draw the corresponding dual edges through edge midpoints and face centres. They form one simple cycle or one proper doubly infinite path. Indeed they have degree two wherever present. Each cycle or proper double ray separately separates the plane (for a double ray add the point at infinity). Its crossed primal edges already disconnect the graph. The full marked edge set is a minimal cut by connectedness of both sides, so there is only one contour.

At consecutive crossings the endpoints in $D$ are on a common face. If a vertex of $D$ occurs twice, its two marked edges share a face and the occurrences are consecutive in the cyclic or linear order. Three occurrences are possible only for a singleton component. Successive distinct guards on a face differ in each coordinate by at most one, as seen on the face with vertices (0,0,0), (1,0,0), (1,−1,0), (1,−1,1), (0,−1,1), (0,0,1) and its translates and coordinate permutations. Thus collapsing runs of identical endpoints gives a simple chain of guards, cyclic in the finite case. Write $W_D=W\cap D$.

If $D$ is infinite its contour is a double ray, since both sides are infinite and a finite cycle bounds a finite disk. The first-hit argument for this chain alone gives $|W_D\cap B_{2r+1}|\ge 2r-O(1)$. The global budget leaves only finitely many guards outside it, hence finitely many other components, all finite. Apply the single-wall proof to $C'=V\setminus D$ with boundary $W_D$. That proof uses only connectedness, unboundedness, the boundary budget and the fact that at least two neighbours of zero are in $C'$. All hold here. The difference $C'\setminus C$ is finite.

### When every unburnt component is finite

In this case the following ring estimate suffices for all sufficiently large $r$:
$$
|H_r\setminus C|\ \le\ 4\,|W\cap\{\rho\le r\}|\ \le\ 8r+4 .
$$
If $W$ is finite the conclusion is immediate. Otherwise select finitely many complete components containing at least 24 guards altogether. Take $r$ so large that these components and their contours lie strictly inside the ring. They will only supply a fixed margin in the estimates below.

Cut each dual contour at its crossings with the ring cycle and keep the arcs inside the disk that have endpoints on the cycle. Distinct contours can pass through the same face centre. In such a face pair the two crossings of each individual component close to its contiguous run of vertices on the face. These runs are disjoint by the alternating-path argument. This local adjustment stays within the face and keeps the edge midpoints fixed. All arcs are now disjoint simple crosscuts of the disk.

For each arc, read the guards on the $D$ side of the crossed edges, starting and ending at the two ring crossings, collapsing consecutive repetitions. Denote the endpoint guards on $H_r$ by $a,b$. If they are distinct, the list has $m$ distinct guards in $\{\rho\le r\}$. In particular $m\le 2r+1-24$ by the ambient budget and the reserved components. Choose signed coordinate functions $f,g$ for the sides of the ring containing $a,b$ respectively, with $f(a)=g(b)=r$. At a corner choose either incident side and at a B vertex use the side on which it was inserted. Along the list, each function changes by at most one per step, so every listed point $p$ satisfies
$$
f(p)+g(p)\ \ge\ 2r-(m-1)\ \ge\ 20 .
$$
In particular the two sides are not opposite. If $a=b$, take $f=g$ and the same bound follows by allowing one extra occurrence of that guard in the list and counting from both ends.

The entire drawn crosscut stays in the open half-plane $f+g>0$ in the embedding. Projection to the sum-zero plane changes each coordinate by at most $1/3$, and within any one traversed hexagon each projected coordinate varies by at most two. Close the crosscut by the ring arc running between its crossing midpoints via the shorter sequence of sides between $a$ and $b$, adjusting the ends by half an edge each. If $a=b$ use the arc containing just that vertex. This closing arc also lies in $f+g>0$. To see this, temporarily replace each inserted B vertex by its side midpoint in the A hexagon. For one side the sum is constant, for adjacent sides it is at least $r$, and for sides two apart it increases from the first end to a constant on the middle side and decreases toward the other end. The midpoint adjustment changes each coordinate by at most one, as do the half-edge adjustments. The margin above suffices. Thus the closed curve bounds a cap missing zero.

Every unburnt ring vertex belongs to at least one such cap. Indeed each component $D$ reaching the ring has a simple closed contour enclosing $D$ and excluding zero. For any ring point away from the crossings, membership inside this contour toggles at each crossing along the ring. Equivalently, on a generic path in the disk from zero to the ring point the parity of crossings of the contour equals the sum modulo two of the crossing parities for its interior arcs. Each such arc separates its cap from zero. A point inside $D$ must therefore be in at least one cap.

We give the length and multiplicity details to count these caps. When $a\ne b$, let $\ell$ be the number of ring edges along the chosen route from $a$ to $b$, before the half-edge adjustments. Then
$$
\ell\le4\|a-b\|_\infty\le4(m-1).
$$
Indeed, in the A hexagon with B vertices moved to side midpoints each edge has length $1/2$ in side units. For one side or two adjacent sides some coordinate varies monotonically by $\ell/2$. Moving back to the original integer triples changes a coordinate difference by at most $1/2$, since the midpoint is obtained by subtracting $1/2$ from each of the two non-side coordinates of a B vertex. This gives the estimate since $\|a-b\|_\infty\ge1$. For sides two apart let $u,v$ be the distances on the end sides from the corners meeting the intervening side. Then $\ell=2(r+u+v)$ and $\|a-b\|_\infty\ge r+\max(u,v)-1/2$, which suffices for $r\ge1$.

Let $E$ be the number of distinct endpoint guards and $A_*$ the number of interior arcs. We have $A_*\le E$, since each endpoint guard is incident with at most two crossing ring edges. An arc with distinct endpoints covers at most $\ell-1\le 4(m-2)+3$ ring vertices other than its endpoints. An arc with coincident endpoints covers no others. The $m-2$ internal guards used by each distinct-endpoint arc are disjoint across arcs and are not endpoint guards: marked edges incident to one guard occur consecutively through their common face, so splitting their occurrences between arcs can happen only at ring crossings with that guard as endpoint. More explicitly, two internal marked edges sharing a guard have their common face inside the disk. If one is internal and one on the ring, the common face is again inside, so these occurrences collapse into the endpoint run. For a singleton component all occurrences collapse on its interior arc if it reaches the ring. Consequently with $M=|W\cap\{\rho\le r\}|$ the total covered count is at most
$$
E+4(M-E)+3A_*\ \le\ 4M .
$$
This proves the ring estimate and hence the asserted density in the remaining case.

**Sharper bound for finite components.** In fact $|H_r\setminus C|\le 3M+O(1)\le6r+O(1)$ in this case, giving upper surviving density at most $1/2$. Write $d=\|a-b\|_\infty$ for distinct endpoints. In the first length calculation $\ell\le2d+1\le3d$. In the second, writing $h=\max(u,v)\le r$, one has $\ell-3d\le h-r+3/2\le3/2$, so $\ell\le3d+1$ by integrality. Each arc of the second kind has $m-2\ge d-1\ge r-1$ internal guards, hence there are only $O(1)$ such arcs. Summing the resulting bounds on $\ell-1$ now gives $E+3(M-E)+2A_*+O(1)\le3M+O(1)$.

The remaining obstruction to applying the theorem to unrestricted play is that intrinsic detours can postpone deadlines on infinitely many boundary vertices. In particular any strategy with strictly better asymptotic survival and infinite fire must violate the ambient ball budget for arbitrarily large times.
 
## Sharpness

The constant 2/3 for the general ambient-budget class is sharp. The initial two-ray strategy of [Gavenčiak, Kratochvíl and Prałat, §3.2, proof of Theorem 3](https://arxiv.org/pdf/1305.7076#page=10) protects one vertex at ambient distance t on each turn t, with no extra protection. The ever-burnt region therefore meets the boundary budget on every ball, since every guard is among these protections. Their saving of at least two thirds and the upper bound here imply convergence of the saved fractions to 2/3.

The hypotheses matter. The ordinary game bounds the number of guards due by each **intrinsic deadline**. If the fire has to make detours, many guards in a ball may only be due later. A strategy saving strictly more than two thirds with an unbounded fire must exploit such a discrepancy at arbitrarily large radii.
