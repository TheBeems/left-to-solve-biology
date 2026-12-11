# An upper bound of 0.45541 for axial exponential first-passage percolation

Let \(T\) be first-passage percolation on the undirected square lattice with independent rate-one exponential edge weights. We certify \(\mu(e_1)\le 45541/100000\). The lower endpoint \(0.30\) in the reported interval is from [Alm and Parviainen](https://doi.org/10.1017/S0963548302005266).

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
