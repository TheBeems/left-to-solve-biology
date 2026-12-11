# Certified bounds for the uniform four-symbol noncrossing matching constant

We prove `3387/10000 ≤ β ≤ 51/125`, or **0.3387 ≤ β ≤ 0.408**. The interval has width 0.0693. PR #139 previously certified `[0.33575, 0.4231]`, of width 0.08735. The lower certificate uses the two ends of one word and has no offset dimension. The upper certificate reweights the four symbol types while preserving their mean log weight under the uniform distribution. [Previous two-sided certificate](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/139) · [Problem and verification contract](https://lefttosolve.com/biology/p/random-rna-max-base-pairs-constant)

## Matching from the two ends of one word

For a uniformly random word of length \(n\), reveal the first \(H=6\) letters
from each end. A state \(s=(x,y)\) consists of the two visible windows, each
read from its own end toward the middle. One move skips the first letter
from either window, or takes the pair formed by the first letters of both
windows when they are compatible. Taking a pair consumes both letters. The
compatible ordered pairs are AU, UA, CG, GC, GU and UG. After the move,
reveal one replacement letter for each letter consumed.

Write \(C\) for the combined count of consumed letters. For \(n\ge 2H+5\),
stop after the first move for which \(C\ge n-2H-4\). Each step increases
\(C\) by at most two, so \(C\le n-2H-3\) at the stop and at every earlier
step. Each new position revealed therefore lies in the previously unseen
middle, and the two new positions on a pair move are distinct. Conditioned
on the full history, the replacement letters are independent uniform
letters. In particular, the number consumed from either end can be used to
locate the windows in the word while the Bellman state consists of the
windows alone.

A pair spans the remaining word at the time of its selection. Following
moves use positions strictly inside that pair, and at least three positions
remain inside it immediately after its selection. The resulting pairs are
compatible and nested, each position is used at most once, and every span
is at least four. Thus the number of selected pairs is bounded above by
\(N(X_n)\) for the original word \(X_n\).

For \(\lambda=67740/100000\), a move consuming \(c\) letters has reward
\(r=\mathbf 1_{\mathrm{pair}}-\lambda c/2\). Define
\(T(v)(s)=\max_a[r(s,a)+\mathbb E(v(s')\mid s,a)]\), with the maximum over
the legal moves. The program verifies \(T(v)\ge v\) in every state. Choose a
maximizing move at each step. The accumulated reward plus the current
potential \(v(s)\) is then a submartingale. The stopping time is bounded by
\(n\), so the expected sum of the rewards at the stop is at least
\(-\operatorname{osc}(v)\), where \(\operatorname{osc}(v)=\max v-\min v\).
Consequently,

\[
\mathbb E[N(X_n)] \ge \frac{\lambda}{2}(n-2H-4)-\operatorname{osc}(v).
\]

Divide by \(n\) and let \(n\) tend to infinity. This gives
\(\beta\ge\lambda/2=3387/10000\).

## Exact Bellman check

Each window has a base-4 code whose low digit is the front symbol. The
symbols A, C, G and U have codes 0, 1, 2 and 3. Appending a uniform symbol
\(b\) after consuming the front of a window with code \(w\) gives code
\(\lfloor w/4\rfloor+4^{H-1}b\). The program checks all \(4^{2H}=16,777,216\)
ordered states. A skip averages over four successors and a match over
sixteen.

The potential has the form \(v=V/S\) with integer entries \(V\) and
\(S=2\cdot 100000\cdot 32=6,400,000\). For a ratio \(p/100000\), each
Bellman row is multiplied by \(16S\). A skip has integer reward term
\(-16p\cdot32\) plus four times its four-entry successor sum. A match has
reward term \(32(100000-p)\cdot32\) plus its sixteen-entry successor sum.
The program takes the maximum of these terms and subtracts \(16V\) in the
current state. At \(p=67740\) the smallest result is **7188**, attained for
example at window codes \((2064,3855)\). This gives strict slack for the
claimed endpoint.

To select \(V\), the program starts at zero and performs 192 integer value
iterations at \(p=67700\). Each iteration divides the scaled Bellman output
by 16, rounds down, and subtracts the resulting value of state \((0,0)\).
The certificate uses the final vector and the separate Bellman check at
\(p=67740\). All operations use exact integers. Each Bellman evaluation
checks that \(32\max|V|\) plus the largest absolute scaled reward term fits
in signed 32-bit arithmetic. This covers the successor sums, reward sums,
and the final subtraction. Before centering the proposal, division by 16
keeps every entry within \([-2^{27},2^{27}]\), so centering is also safe.
The program verifies selected Bellman rows by directly enumerating fresh
symbols with Python integers.

## Reproduce the certificate

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py` with Python 3.12
and NumPy. The last line is `{"interval": ["3387/10000", "51/125"]}`. The
potential's SHA-256 digest is
`f8be648308c3e108d033b8ed91d35c0993db5bf39a8fbe9f2a15b72c84f19a11`,
using row-major signed little-endian 32-bit entries. An optional
`--export potential.i32` writes those entries for an independent checker.
The recorded run took 12.11 seconds on one core and reached a maximum
resident set size of 245,772 KiB.

The finite-window Bellman strategy and certificate follow PRs #2 and #139.
This calculation applies the strategy directly to a single word, uses the
total number of consumed letters at stopping, and checks a six-letter
window at each end with exact integer iteration.
[PR #2](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/2)
· [PR #139](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/139)

## Composition-weighted upper bound

The certificate proves `beta <= 51/125 = 0.408` for the pair relation AU/UA, CG/GC, GU/UG and minimum endpoint separation 4. The saturated and non-widenable loop method is from [PR #64](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/64), also used in [PR #139](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/139) to certify 0.4231. The composition weights below improve the bound for the same uniform distribution.

### Canonical matchings and the first moment

For each word choose a maximum noncrossing matching with largest total span. A loop is the material immediately inside a pair or outside all pairs. Read a loop as a sequence of its direct child pairs and its unpaired positions.

* If two unpaired positions of a loop at separation at least 4 have compatible symbols, they can be paired. Every child lies wholly between them or wholly outside, so the new pair preserves noncrossing.
* If an unpaired position precedes a child and is compatible with its right endpoint, it can replace the left endpoint. If an unpaired position follows a child and is compatible with its left endpoint, it can replace the right endpoint. Either replacement preserves validity and increases total span. The extended child encloses any intervening siblings.

Thus a chosen maximum matching satisfies both restrictions. Fix `u > 1` and give A and C weight `r` and G and U weight `1/r`. Write `W_n` for the sum over all length-`n` words and valid matchings that satisfy both restrictions, with each term equal to `u^(number of pairs) * product of symbol weights / 4^n`. The chosen matching occurs in the sum for each word. Jensen's inequality for the exponential gives

```text
u^E[N(X_n)] <= E[u^N(X_n) * product_i w(X_i)] <= W_n.
```

In the first inequality the expectation of the sum of the log symbol weights is exactly zero under the uniform distribution because the product of the four symbol weights is one. Independence gives the factor `4^-n` and factors the weights over positions.

### Loop automaton

The state records a mask of forbidden next unpaired symbols, a mask of forbidden next child right endpoints, and the partner masks of the last at most three consecutive unpaired symbols. The start state has empty masks and window. Each state permits stopping.

* To read an unpaired symbol, test the first mask. Add the partner mask leaving the window to the first mask, and add the current symbol's partner mask to the second. The three stored positions have separation at most 3 from the next position.
* To read a child with endpoints `(a,b)`, require a compatible pair and test `b` against the second mask. Merge the second mask and the partners of `a` into the first mask and clear the window. Across a child, earlier unpaired positions are far enough away to trigger saturation. The second mask continues to test every unpaired symbol seen so far against a future child's right endpoint.

These updates exhaust the two restrictions. Edges with equal source, target and weight still count separately when they use different symbols or endpoint choices. A legal child contains at least three positions, making its total length at least five. Its interior rules use only its own loop and recursive children.

### Rational supersolution

Take `u = 100`, `r = 7/4`, `z = 3819/25000` and `p = 363/25000`. In the automaton, an unpaired symbol `a` has transition weight `z*w(a)/4`. Temporarily assign every child with endpoints `(a,b)` the transition weight `p*w(a)*w(b)`. Here the product of endpoint weights is one for AU, UA, CG and GC, and `1/r^2` for GU and UG.

Let `Y` be the vector generated by the code. The exact checks show that all its entries are positive and, for every state, `Y_s >= 1 + sum_{s->t} weight(s->t)*Y_t`. Induction on path length bounds the total weight of automaton paths from the start by `Y_start`. Consider loops whose number of nesting layers is at most `h`, stripping endpoint symbol weights from the definition of child activity. For `h=0` no children are allowed, so the sum of weights is bounded by the same automaton. In any loop allowed to stop from the start, the sum of weights of completions with length less than three is exactly `B = 1 + q + q^2`, where `q = z*(r+1/r)/2`: these completions contain only unpaired symbols and no restrictions apply. If the bound holds up to layer `h`, a child with an interior of at most `h` layers has activity at most `u*z^2*(Y_start-B)/16`, which is at most `p` by the second exact check. The automaton bound therefore holds at layer `h+1`. Every matching has finite depth, so the nonnegative weight sum satisfies `sum_n W_n*z^n <= Y_start`.

Consequently `E[N(X_n)]*log(u) <= log(Y_start) - n*log(z)`. Divide by `n*log(u)` and pass to the limit. The final exact integer comparison `100^51 * 3819^125 >= 25000^125` gives `beta <= -log(z)/log(100) <= 51/125`.

The checker uses Python integers and fractions throughout. It rebuilds all 694 reachable rows and checks each rational inequality after generating a candidate vector by rounded integer iteration. A standalone WSL run took 0.20 seconds and about 11 MiB peak resident memory.
