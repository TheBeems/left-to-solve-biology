# Two-sided bounds for the axial exponential first-passage metric

The checker certifies **0.32845659 ≤ μ(e₁) ≤ 0.45541** using independent lower and upper estimates. It recomputes both in the same process, running the lower certificate first. This revision adds the lower proof to PR #208 and builds on PR #179.

# Axial lower bound for square-lattice exponential first-passage percolation

Let the undirected nearest-neighbor edges of `Z²` have independent rate-one exponential times. For first-passage time `T`, write `μ = limₙ T(0,(n,0))/n`. The finite certificate in `run.py` gives `μ ≥ 0.32845659` by checking `μ ≥ log(269/100)/(30127/10000)`. It uses the seventeen-step transfer in PR #179 and the following two changes to the estimates for detours of a geodesic. The proof of the previous transfer, its complete geometry conventions and its attribution are in the [PR #179 dossier](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/179). Its comparison value is `log(269/100)/(7533/2500) = 0.32840209531851444…`.

## Rate and fee by retained gap width

Fix a candidate self-avoiding geodesic and condition on all of its edge times. A contact with a lattice vertex `w` is a path vertex adjacent to `w`. For an off-path `w`, the probability of satisfying the shortcut constraints at its contacts is bounded using the formulas in #179. A long gap between consecutive contacts has factor at most `K(S) = exp(−S)(1+S)` if there are two contacts, and at most `exp(−S) F(S)` if there are at least three, with `F(S) = 2−exp(−S)`. The additional middle-gap factor when there are four contacts is dealt with below. These estimates are simultaneous across the gaps and the turn brackets of the same center, as in #179.

For `S ≥ 0` and rational `0 < r < 1`, maximize `exp(−rS)(1+S)` and `exp(−rS)F(S)` over `S ≥ 0`. The maxima and their respective attaining times are

| Factor with the common exponential stripped | Maximum | Attaining time |
|---|---|---|
| `1+S` | `exp(r−1)/r` | `1/r−1` |
| `F(S)` | `2/(1+r) · (2r/(1+r))^r` | `log((1+r)/(2r))` |

It follows that each such gap factor is at most `C exp(−(1−r) S)` with its corresponding maximum as `C`. The rate `1−r` is paid on the retained edges only, enlarging the upper bound. The program rounds each fee upward on a decimal grid of mesh `10⁻⁶`. For the ordinary fee it uses the degree-18 upper alternating sum for `exp(r−1)`. For the reduced fee with `r=a/b`, the test on a rational candidate `C` is exactly `(C(1+r)/2)^b ≥ (2r/(1+r))^a`. The upper bracketing endpoint 2 is valid directly from `F(S)≤2`.

The window for central edge `h` contains vertices `h−8,…,h+9`. For absolute contact indices `i<j`, the window contains both endpoints and crosses the gap exactly for `max(i,j−9)≤h≤min(j−1,i+8)`. The resulting number of retained edges in the interior is `min(j−i,18−(j−i))`. The first charging edge pays the fee. For span at most eight, the intersection of all charging windows is `[j−9,i+9]`. The presence of a third distinct contact in that intersection is identical at all charging edges of an off-path center and permits choosing a different rate for the reduced envelope. A third contact seen only at the anchor still permits the reduced fee at the ordinary rate. The chosen rates `1−r` are

| Retained width | Ordinary | Third contact in every charging window |
|---|---:|---:|
| 4 | 2/5 | 3/5 |
| 6 | 9/20 | 7/10 |
| 8 | 1/2 | 1/2 |

For a center actually on the path but absent from the current window, the #179 chord argument bounds each corresponding row factor. The chord pays `exp(−τ_h)`, which is at most the proposed rate factor since the chosen rate never exceeds one, and any charged fee is at least one. This argument applies independently on each row in which the center is absent. Thus choosing a rate based on a shared third contact adds no global consistency assumption for centers on the path.

## Four visible contacts

For an absent center `w`, suppose all four of its lattice neighbors are visible as contacts with path indices `a<i≤h<j<b`. If `w` is off-path, `h` lies in the middle gap. The #179 four-contact estimate permits the extra factor `K` of the total time in that gap. One can bound it above by the product of `K(τ_h)` over any subset of these edges: the full gap time dominates the retained sum, `K` is decreasing, and `1+Σ τ_h ≤ Π(1+τ_h)`. The four contacts can include either boundary vertex of the window.

If `w` is on the path after the window, use the additional chord from `a` to `w`. If `w` is on the path before the window, use the chord from `w` to `b`. This extra chord supplies an `exp(−τ_h)≤K(τ_h)` factor at the row. Its visible endpoint differs from the contact `i` or `j` assigned by the ordinary gap rule. Its other endpoint is invisible, while a direct chord debit has two visible endpoints. An eligible turn at the far-out visible endpoint of the extra chord cannot cover `h`: indices of visits to neighbors of `w` all have the same parity, so `a+2≤i≤h` and `h<j≤b−2`. A turn at the invisible endpoint cannot cover `h` either because `h` is eight edges in from either end. Every such chord charge is therefore assigned to a distinct edge time on that chord. At the same row, its invisible endpoint singles out its center, so the extra chord cannot be assigned by another center. Independence is inherited from the disjoint spoke and chord edge sets of #179.

## Transfer certificate

The window graph enumerates all canonical seventeen-step self-avoiding words modulo vertical reflection, retaining the multiplicities of extensions after forgetting older vertices. The exact rate at an edge includes the sum of rates from the table in units of 1/20. The moment calculation expands the same at-most-two turn brackets and the product factors `K(τ_h)` into rational terms. The single-precision trial vector is used only to propose positive dyadic integers on a grid with mesh `2⁻⁴⁰`. The checker rounds each rational transfer coefficient upward in units of `2⁻³¹`. Write its integer numerator as `H · 2¹⁵ + L`. The checker computes the high- and low-digit dot products separately and divides the latter by `2¹⁵` rounding up. The asserted bounds ensure that each partial sum, their recombination and every comparison fit in signed int64. Thus it verifies strict row inequalities for the entire graph against the dyadic vector.

With strict inequalities, the finite positive vector gives a uniform contraction for the nonnegative operator. The terminal window contributes its local moment matrix summed over outgoing flags, with no additional geometry transition. This terminal vector is bounded componentwise by a finite multiple of the positive trial vector, including at a terminal window with no legal next step. Summing over interior transfer rows bounds the total tilted probability over all candidate geodesics starting at the origin. As in #179, the fixed number of boundary edges contributes only a constant: omitted exponential penalties are at most one, missed anchor fees are bounded in number, and the finitely many time powers that arise on the boundary have finite exponential moments. A finite geodesic exists almost surely for each endpoint. Indeed, for any fixed integer `t`, a fixed length-`m` simple path has chance at most `t^m/m!` of having passage time at most `t`, whereas at most `4 · 3^(m−1)` such paths start at the origin. For `c < log(x)/θ` the geodesic union bound therefore gives `P(T(0,(n,0))≤cn)≤C exp(θ c n)x^(−n)`. Summing over `n` and using Borel–Cantelli gives the asserted lower bound. The checker uses the first 48 positive terms of the series for `2 atanh((x−1)/(x+1))` and rounds the resulting rational quotient down to eight decimal places.

The two rates have the same `x=269/100` and denominators `30127/10000 < 30132/10000`, so the new logarithmic expression strictly improves the old one. For a numerical comparison using rational bounds, put `t=169/369`. The tail after 48 terms is bounded above by `2t⁹⁷/(97(1−t²))`. Rounding each retained term at scale `10¹⁸` and bounding this tail gives

- `989541193613747723 / 10¹⁸ ≤ log(269/100) ≤ 989541193613747772 / 10¹⁸`.
- `log(269/100)/(7533/2500) ≤ 328402095318514461 / 10¹⁸`.
- `log(269/100)/(30127/10000) ≥ 328456598271898205 / 10¹⁸`.
- The difference between the two logarithmic bounds exceeds `0.0000545029533837`.

## Reproduction

A one-CPU run of the lower component with NumPy 2.2.6 checked all 139,400,034 rows with minimum integer slack 720,496,884. It took 139.54 seconds and peaked at 1,565,076 KiB of resident memory. Since the vector magnitudes are below 4 and the slack uses scale `2⁵⁶`, the reported minimum slack proves uniform relative headroom of at least `720496884/2⁵⁸`.

# An upper bound of 0.45541 for axial exponential first-passage percolation

Let \(T\) be first-passage percolation on the undirected square lattice with independent rate-one exponential edge weights. We certify \(\mu(e_1)\le 45541/100000\). The other half of the certificate proves the lower endpoint.

## The restricted process

At front column \(k\) keep columns \(k-2,k-1,k\) of widths \(8,8,10\), respectively. In coordinates relative to the window bottom row the back widths use rows \(1,\ldots,8\) and the front uses rows \(0,\ldots,9\). Initially only the origin is occupied, in one of the two central front rows. Each stored vacant site fills at rate equal to its number of stored occupied neighbors. Each occupied front site has a rate-one edge into column \(k+1\). When that edge fires from row \(y\), shift the front to \(k+1\) and choose any vertical displacement \(m\in\{-4,\ldots,4\}\) with \(0\le y-m<10\). Drop the old back column and retain exactly the occupied sites within the new footprint. The new front column has just the arrival site. The forward counter \(S\) increases by one at this event.

This process is coupled to ordinary exponential first-passage growth by a rate-one Poisson arrow process on each directed lattice edge. An arrow infects its target when the source is infected in ordinary growth. This realizes the law of exponential first-passage growth, since each undirected infected–vacant edge contributes rate one from its infected endpoint to its vacant endpoint. The restricted process uses the same arrows, retaining infections only as specified by its rule. Initially its occupied set is contained in the ordinary infected set. Every restricted infection has an occupied source in the ordinary process, and its target is therefore also infected in the ordinary process by the time of the arrow. Deletions preserve inclusion. This argument also covers shifts that bring a formerly discarded site back into the window. It starts as vacant unless retained from the preceding window, and the restricted process uses only arrows after re-entry. Independence of future Poisson increments gives the stated rates even when the centre moves based on the observed state.

Reflection about the middle of the window identifies pairs of bitmasks, preserving the rates and sets of available moves. The checker enumerates the projected states reachable from the seed under all legal choices. Every internal transition adds exactly one occupied site. The advance events and their destination sets depend only on the middle and front column masks, so those rows share their advance computation, while the internal generator uses the full state.

## Potential construction and certification

For a state \(s\), let \(d(s)\) be its number of occupied front sites, \(q(s)\) the sum of all internal and advance rates, \(r(s,t)\) the internal rate to \(t\), and \(A_e(s)\) the set of destinations at the advance edge \(e\). Starting at \(v=0\), the program proposes a new potential \(w\) by evaluating
\[
q(s)w(s)=d(s)+\sum_e\max_{t\in A_e(s)}v(t)+\sum_t r(s,t)w(t)-g
\]
in descending order of the number of occupied sites. The internal sum uses the new potential, since it only needs strictly larger layers. The advance sum uses the previous potential. The program subtracts a common constant from \(w\) and uses it as the next proposal.

For the proof the program rounds the proposal to integers \(a\) at scale \(D=10^9\). At each advance event the policy chooses a destination that maximizes \(a\). Choices can be resolved by any deterministic tie rule on the actual orientation. The arithmetic check evaluates
\[
 Dd(s)+\sum_e\max_{t\in A_e(s)}a(t)+\sum_t r(s,t)a(t)-q(s)a(s)
\]
on every reachable state and takes the minimum \(b\). The program bounds the integer arithmetic before evaluating the formula. Thus the compensated coordinate \(S+a/D\) has drift at least \(b/D\) in every reachable state. The proof uses the checked integer inequality and does not require convergence of the numerical proposals.

For \(n\ge1\) let \(\tau_n\) be the time when \(S\) reaches \(n\). The chain has bounded jump rates, so the drift inequality stopped at \(\tau_n\wedge t\) gives
\[
(b/D)\,\mathbb E[\tau_n\wedge t]\le n+\operatorname{osc}(a/D).
\]
Here \(S(\tau_n\wedge t)\le n\). Monotone convergence gives the same bound for \(\mathbb E[\tau_n]\). The time \(T_n\) for ordinary growth to hit the line \(x=n\) satisfies \(T_n\le \tau_n\) under the coupling. The shape theorem yields \(T_n/n\to\mu(e_1)\) almost surely. Indeed, the deterministic limit shape is convex and invariant under reflection across the horizontal axis, so averaging a point of maximal first coordinate with its reflection gives an axial point of the same first coordinate. The inner and outer shape inclusions give the asserted line-hitting limit. Fatou's lemma now gives \(\mu(e_1)\le D/b\).

## Replay and comparison

Run with a single CPU and NumPy 2.2.6 using `OPENBLAS_NUM_THREADS=1 python3 -I run.py`. The checker regenerates all \(10{,}861{,}350\) reachable states, \(107{,}948{,}358\) internal state/target events, \(58{,}192\) advance groups and \(308{,}372\) distinct group/row advance events. The SHA-256 of the little-endian 32-bit state keys in increasing population and then numerical order is `9bd8f63c16f5aaaad5a7b9f5496eccc1a9be52c18ca5e646c08cf28a4f049228`.

The checker uses the three-column footprint and drift method of [PR #203 at its pinned revision](https://github.com/Deldor14/left-to-solve-biology/tree/efa5f1e9ff58f412d4a356db24dcf2c02deb1fb4). That program uses shifts of at most one row, restricts destinations to the inventory of a fixed recentering rule and proposes its potential with one-step Jacobi iteration. The present method closes the inventory under all legal shifts of up to four rows and uses the internal population ordering to evaluate an entire within-column sweep. Replaying the original pinned program gives a minimum drift of \(2192520456/10^9\), or an unrounded upper endpoint of \(125000000/274065057\). The new reported upper endpoint \(45541/100000\) is strictly smaller than that exact rational.
