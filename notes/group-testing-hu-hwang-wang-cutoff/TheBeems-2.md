# An entropy bound for adaptive OR trees and a 2.727 cutoff

**Claim.** With exactly $d$ marked elements in an $n$-element set, the minimax number $M(d,n)$ of adaptive noiseless OR tests equals $n-1$ whenever

$$
d\ge 10^{15},\qquad d<n,\qquad 1000n\le2727d.
$$

Sections 1–4 give the simpler bound 2.722. Section 5 strengthens it to 2.727 by tracking disjoint positive pools. Section 6 proves a limitation of the entropy method.

This is a mathematical research note for review. It does not settle the conjectured cutoff of 3 or give a Lean proof. The contribution concerns the asymptotic range. Riccio and Colbourn give every fixed ratio below $\log_{3/2}3=2.70951\ldots$ for sufficiently large $d$. See [their paper](https://doi.org/10.11650/twjm/1500407300) and the [later account by Scheidweiler and Triesch](https://arxiv.org/abs/2012.02630). For the separate uniform and small-parameter questions see [#92](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/92), [#163](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/163), [#202](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/202) and [#277](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/277). The current revision of #92 already extends the uniform ratio in #202 to 2.70. None of their finite certificates are needed here.

The key is a bound on the **whole transcript** under an independent prior. A test with nearly one bit of entropy must use up potential stored in individual posterior probabilities. The second observation is that every strategy for exactly $r$ marks also localizes each smaller input to a list of $r$ elements. This permits an independent prior even though the original problem has a fixed number of marks.

## 1. Product inputs

Use base-two entropy, with $h$ the binary entropy function. All decimals below denote exact rationals. Fix

$$
p=0.25256,\qquad w=0.01592,\qquad c=0.00393.
$$

Let $X$ have independent Bernoulli($p$) entries on $N$ sites. Let $Y$ be the transcript up to a leaf of **any** finite deterministic adaptive OR tree and let $\ell$ be its random depth. We prove

$$
H(Y)\le (1-c)\,\mathbb E\ell.
$$

At any node of positive probability, discard sites already tested in negative pools. On the live sites the posterior is the product prior conditioned on an increasing event, namely hitting every previous positive pool. Adaptivity causes no other restriction since the earlier answers determine all earlier queries. Every live marginal $x$ is at least $p$ by comparing the event with that bit set to one and zero. The same holds after fixing another live bit to one whenever the conditioning has positive probability.

Give each site of marginal $x$ potential

$$
f(0)=0,\qquad f(x)=\min\{30(x-p),1-x\}\quad(p\le x\le1).
$$

The total potential starts at zero and is always nonnegative. At a node write $L$ for the current total minus its conditional expected value one step later. A live site outside the tested pool remains live on each possible child, so concavity on $[p,1]$ and the law of total expectation give a nonnegative contribution to $L$. Discarded sites stay at zero.

Suppose the test contains $s$ live sites, with probability $a$ of a positive answer. Set $D(a)=1-h(a)$. We will show at every internal node that

$$
D(a)+wL\ \ge\ c. \tag{1}
$$

When $s=0$ the test is deterministic. Otherwise $a\ge a_s=1-(1-p)^s$ since setting all queried bits to zero can only decrease the probability of the increasing event. A tested live marginal changes to $x/a$ on a positive answer and to zero on a negative one. Its contribution is

$$
f(x)-a f(x/a)\ \ge\ \max\{x-a,-30p(1-a)\}. \tag{2}
$$

Indeed $f(x)\ge0$ and $a f(x/a)\le a-x$. Also on the first piece of $f$ the new expected potential is at most $30(x-ap)$, and on the second piece the contribution is at least $1-a$. We use $D(a)\ge 2(a-1/2)^2/\ln 2$, which follows by integrating the second derivative $1/((\ln 2)a(1-a))\ge4/\ln 2$ about $1/2$.

* **One live site.** Here $L\ge f(a)$. For $a<0.28$ the entropy deficit alone suffices. For $a\ge0.28$ the second piece applies and $L\ge1-a$.
* **Two live sites.** If one marginal is on the second piece, $L\ge1+p-2a$ by (2). This also covers the preceding one-site second-piece case since $a\ge p$. Completing the square gives

$$
D(a)+wL\ \ge\ pw-\tfrac12(\ln 2)w^2\ >\ c.
$$

If both marginals $x,y$ are on the first piece, their joint probability of being marked is at least $p\max(x,y)$ by the conditioning observation. Thus $x+y\ge 2a/(2-p)$. Bounding the new expected potentials by $a-x$ and $a-y$ gives

$$
L\ge 31(x+y)-60p-2a\ \ge\ (62/(2-p)-2)a-60p.
$$

On $[a_2,1)$ the derivative $D'(a)=\log_2(a/(1-a))$ is greater than $-1/2$ and $w(62/(2-p)-2)>1/2$. Consequently the lower estimate for (1) is smallest at $a_2$. There it is $D(a_2)-2w(a_2-p)>c$.

* **Three live sites.** By (2), $L\ge-3(a-p)$. The function $D(a)-3w(a-p)$ increases from $a_3$ onward since $a_3>0.58$ and $D'(0.58)>3w$. Its value at $a_3$ exceeds $c$.
* **Four to seven live sites.** Here $a\ge 1-(3/4)^4>0.68$ and $L\ge-7(3/4)$. Hence the bound is at least $2(0.18)^2/0.694-7w(3/4)>c$.
* **Eight or more live sites.** Here $a>0.89$ and $L\ge-8s(3/4)^s\ge-64(3/4)^8$ by (2) and monotonicity of $s(3/4)^s$ in this range. Again $2(0.39)^2/0.694-64w(3/4)^8>c$.

This proves (1), including deterministic endpoints by continuity where needed. Sum it with weights equal to the node probabilities. Their sum over internal nodes is $\mathbb E\ell$. The sum of the $L$ terms is the initial potential minus expected final potential, hence nonpositive. By the chain rule, or by padding the transcript with deterministic answers after stopping, the sum of the conditional entropies is $H(Y)$. This proves the claimed transcript bound.

## 2. Fixed cardinality via list recovery

Set $\eta=10^{-7}$. Suppose $N\ge10^{15}$ and

$$
p+\eta\le r/N\le p+2\eta.
$$

Run an optimal exact-$r$ tree on the independent prior. First prune any query with only one legal outcome, retaining its possible child. The resulting tree has depth at most the exact minimax cost even on arbitrary inputs. Fill in any missing child by a leaf. It is harmless for these leaves to have arbitrary labels, since they are unreachable on legal inputs.

**List property.** At any leaf, every input reaching it with at most $r$ marks is contained in the same list of $r$ sites. To see this, remove all sites in negative queries. If at most $r$ sites remain, use any list containing those sites. Otherwise every input of size at most $r$ on this path can be extended among the remaining sites to size $r$. Positive answers persist and negative answers cannot change. The exact-$r$ strategy identifies that extension uniquely, so its support is the desired common list. If no such input exists, choose any list.

Let $B$ be the exceptional event that the number of marks differs from $pN$ by more than $\eta N$. Hoeffding's inequality gives $\Pr(B)\le2e^{-2\eta^2N}\le2e^{-20}$. Outside $B$ the input lies in the list and omits at most $3\eta N$ sites from it. Hence there are at most $\sum_{j\le3\eta N}\binom Nj\le2^{Nh(3\eta)}$ possibilities given the leaf. The latter follows by summing binomial probabilities at density $3\eta$ and lower bounding each word probability in this range by $2^{-Nh(3\eta)}$.

Spending one bit on the exception flag and at most $N$ bits on exceptional inputs gives

$$
H(X\mid Y)\le 1+Nh(3\eta)+2Ne^{-20}.
$$

Now $H(X)=Nh(p)$ and $Y$ is a function of $X$. Section 1 implies

$$
M(r,N)\ge\frac{N(h(p)-h(3\eta)-2e^{-20})-1}{1-c}>0.818519 N. \tag{3}
$$

## 3. Transfer to the original parameters

Use the Hu–Hwang–Wang diagonal inequality for $0\le q<d<n$,

$$
M(d,n)\ge\min\{n-1,2q+M(d-q,n-q)\}.
$$

See [Hu, Hwang and Wang](https://doi.org/10.1137/0602011). For completeness the following derivation uses [Leu, Lemmas 2.2–2.7](https://doi.org/10.1017/S1446181108000175). Induct on $n$. The case $q=0$ is immediate. For $n=d+1$ an adversary can keep the unique unmarked item undetermined until $n-1$ singleton tests, as larger pools give no information. For $q>0$ an informative first query of size at least two has a positive branch of cost at least $1+M(d-1,n-1)$ by Lemma 2.7. Add the query itself and apply induction with $q-1$. A singleton query has a negative branch of cost $M(d,n-1)$. Apply induction there with $q$, using $M(d-q,n-q)\le1+M(d-q,n-q-1)$ from testing one item and monotonicity in the number of marks (Lemma 2.5). These cases give the inequality.

For $2d\le n\le2.722d$, put

$$
r=\left\lceil\frac{(p+\eta)(n-d)}{1-p-\eta}\right\rceil,\quad
q=d-r,\quad N=n-d+r,\quad u=r/N .
$$

Then $1\le r<d$, $N\ge d\ge10^{15}$ and $p+\eta\le u\le p+\eta+1/N\le p+2\eta$. With $A=(0.818519-2(p+2\eta))/(1-p-2\eta)$ we have $0<A<1$ and $1.722 A>0.722$. By (3) and monotonicity of $(0.818519-2u)/(1-u)$,

$$
2q+M(r,N)>2d+(n-d)A\ge n .
$$

The diagonal inequality gives $M(d,n)\ge n-1$. For $d<n<2d$ descend from $2d$ using Leu's Lemma 2.3. Testing $n-1$ individuals always suffices.

## 4. Checking the numbers

The only close comparisons use

    ln 2 < 0.694
    D(a₂) − 2w(a₂−p) > 0.003943
    D(a₃) − 3w(a₃−p) > 0.003940
    h(p) > 0.815310
    h(3η) < 0.000007
    2 exp(−20) + 10⁻¹⁵ < 10⁻⁸.

For the last line use the first 25 terms of the exponential series for exp(20) as a lower bound. The other comparisons can be reproduced with the rational arithmetic below. The logarithm uses the odd power series in $(x-1)/(x+1)$ through degree 51. After range reduction to $[1/2,2]$ the absolute error is at most $2(1/3)^{53}/(53(1-1/9))<10^{-24}$. The powers of two introduced by scaling are accounted for as exact integers in base two. The error in any displayed entropy comparison is less than $10^{-20}$.

~~~python
from fractions import Fraction as Q

def ln(x):
    # For 1/2 <= x <= 2 the omitted absolute tail is < 10^-24.
    assert Q(1,2) <= x <= 2
    t = (x-1)/(x+1)
    return 2*sum(t**j/j for j in range(1,53,2))

L2 = ln(Q(2))
def H(x):
    def lg(y):
        k=0
        while y<Q(1,2):
            k+=1
            y*=2
        return ln(y)/L2-k
    return -x*lg(x)-(1-x)*lg(1-x)

p=Q('0.25256')
w=Q('0.01592')
c=Q('0.00393')
a2=1-(1-p)**2
a3=1-(1-p)**3
e=Q(1,10**7)
from math import factorial
def test(name,x):
    print(name, "passed")
    assert x>Q(1,10**18)
test('D2',1-H(a2)-w*2*(a2-p)-c)
test('D3',1-H(a3)-w*3*(a3-p)-c)
test('max',p*w-Q(347,1000)*w*w-c)
test('H',H(p)-Q('.815310'))
test('loss',Q('.000007')-H(3*e))
test('rate',(Q('.815310')-Q('.000007')-Q('.00000001'))/(1-c)-Q('.818519'))
test('slope',Q('1.722')*(Q('.818519')-2*(p+2*e))/(1-p-2*e)-Q('.722'))
test("ln2",Q(".694")-L2)
test("tail",Q(1,10**8)-Q(1,10**15)-2/sum(Q(20**i,factorial(i)) for i in range(25)))
test("marked entropy",H(Q(".252"))-Q(".814432"))
test("marked rate",(Q(".814432")-Q(".000007")-Q(".00000001"))/(1-Q(".00545"))-Q(".818887"))
test("marked slope",Q("1.727")*(Q(".818887")-2*(Q(".252")+2*e))/(1-Q(".252")-2*e)-Q(".727"))
~~~

## 5. Supplement. Using disjoint positive pools to reach 2.727

The same conclusion holds when $d\ge10^{15}$, $d<n$ and $1000n\le2727d$. We prove this by refining the potential in Section 1. A positive test of two or three live sites leaves a constraint on their joint posterior. We keep track of some of these constraints to limit how much potential such a test can create.

Throughout this supplement take

$$
p=0.252,\qquad b=1-p,\qquad w=0.017,\qquad c=0.00545,\qquad v=\frac{2}{2-p}.
$$

Keep $f$, $a$, $s$, $a_s=1-b^s$ and $D$ as in Section 1 with the new $p$. Call a live marginal low if $30(x-p)<1-x$ and high otherwise.

### Keeping a disjoint family

Initially the family is empty. Its members are disjoint sets of two or three live sites known to contain at least one mark. At a query with $s\le13$, remove every member meeting the query. If $s=2$ or $3$ and the answer is positive, insert the set of live sites in this query. At a query with $s\ge14$, remove the members meeting the query only if the answer is negative. These rules preserve disjointness and the stated property of each member.

Write $[z]_+=\max(0,z)$. Subtract from the sum of the site potentials one term per member $S$ of the family, given by

$$
g(S)=\begin{cases}
5[1.2-\sum_{i\in S}x_i]_+ & |S|=2,\\
8[1.34-\sum_{i\in S}x_i]_+ & |S|=3.
\end{cases}
$$

We need bounds on $g(S)$ in terms of **any one** of its marginals $x$. Define the affine functions

$$
\begin{aligned}
H_2(x)&=5(1.2-x-(1-x)/b),&
J_2(x)&=5(1.2-1-px),\\
H_3(x)&=8(1.34-x-v(1-x)/b),&
J_3(x)&=8(1.34-v-(1+2p-v)x).
\end{aligned}
$$

For $j=|S|$, both $[H_j(x)]_+$ and $[J_j(x)]_+$ bound $g(S)$ from above. Indeed, conditional on the specified bit being zero, the other sites of $S$ contain a mark. Their conditional marginals sum to at least $m_2=1$ or $m_3=v$, respectively. For two remaining sites this follows from the joint probability bound in Section 1 applied with union probability one. Fixing a bit to zero still leaves an increasing condition on the other live bits. If the conditioning event is null, its contribution below is zero.

For any other site $i$ of $S$, the probability that it is marked and the specified bit is zero is at most $b x_i$, by conditioning on site $i$ being marked. Summing gives $\sum_{i\text{ other}}x_i\ge(1-x)m_j/b$, proving the $H_j$ bounds. Conditioning instead on both possible values of the specified bit gives $\sum_{i\text{ other}}x_i\ge(1-x)m_j+x(j-1)p$, proving the $J_j$ bounds.

In particular,

$$
g(S)=0\ \text{if }x\le0.32,\qquad
g(S)\le \min\{0.32,f(x)\}. \tag{4}
$$

Both $H_j$ are increasing and negative at $0.32$. The maxima of $\min(H_j,J_j)$ occur where the two lines meet, at $x=p/a_j$. The values there are less than $0.280$ and $0.320$, respectively. For $x\ge0.32$, both $J_j(x)\le1-x$ by their slopes and their values at $0.32$, and $f(x)=1-x$. This proves (4). Disjointness now makes the modified potential nonnegative. Its initial value is zero.

### The one-step inequality

Use $L$ for the expected decrease in the modified potential at the current node. As before we prove $D(a)+wL\ge c$. Untested sites have nonnegative expected decrease in $f$. An untouched member also contributes a nonnegative expected decrease in $-g$ by convexity of $g$ and the law of total expectation.

For $s\le13$, charge each removed member's old $g$ to one tested site in that member. Let $e_i$ denote the charge at site $i$, zero in the absence of a charge. By (4), $0\le e_i\le\min(0.32,f(x_i))$. Let $T$ denote the set of tested live sites and $z=\sum_{i\in T}x_i$. Since $a f(x_i/a)\le a-x_i$, the update rule gives

$$
L\ \ge\ \sum_{i\in T}(f(x_i)-e_i)+z-sa+
\begin{cases}
5[1.2a-z]_+&s=2,\\
8[1.34a-z]_+&s=3,\\
0&\text{otherwise}.
\end{cases} \tag{5}
$$

The extra term is the expected value of the newly inserted member's $g$, since its marginals are $x_i/a$ on the positive branch. For $s=0$ the entropy deficit is one and the potential is unchanged.

For numerical checks put $t=a-1/2$. We use

$$
D(a)\ge 2.88(t^2+2t^4/3)\ge2.88t^2. \tag{6}
$$

Indeed $D''(a)=4/((\ln 2)(1-4t^2))\ge (4/\ln 2)(1+4t^2)$. Integrate twice from $t=0$ and use $\ln 2<0.694$.

**One live site.** At a low marginal, $a<0.28$ and $L\ge0$. At a high marginal use

$$
L\ge1-a-\max\{0,H_2(a),J_3(a)\}.
$$

**Two live sites.** When both marginals are low, both charges vanish. Substituting $z\ge va$ in (5) gives

$$
L\ge26z-60p+4a\ge(26v+4)a-60p.
$$

When both are high, (5) gives $L\ge2-2a-0.64$. For one high marginal $x$ and one low marginal $y$, put $u=(a-p)/b$. Then $x\le u$, as the other bit has conditional probability at least $p$ of being marked given that the first bit is zero. This also holds if $x=1$. The low site has no charge. Using $y\ge p$ and the monotonicity of $H_2,H_3$ gives

$$
\begin{aligned}
L&\ge 1-5x+26y-30p+4a-e_x\\
 &\ge 1-4p-5u+4a-\max\{0,H_2(u),H_3(u)\},
\end{aligned}
$$

where $e_x$ is the charge at the high site.

**Three live sites.** When all marginals are low, (5) gives $L\ge23z-90p+7.72a\ge7.72a-21p$. If at least one is high, its contribution to $\sum_{i\in T}(f(x_i)-e_i+x_i)$ is at least $1-0.32$, and each other contribution is at least $p$. Hence $L\ge1+2p-3a-0.32$.

Here are the arithmetic details for these three cases. With two low marginals, $2.88t^2+w((26v+4)a-60p)$ increases for $a\ge a_2=0.440496$ and exceeds $0.00587$ at $a_2$. With three low marginals use the quartic in (6) plus $w(7.72a-21p)$. This increases for $a\ge a_3=0.581491008$ and exceeds $0.00556$ at $a_3$. For three sites including a high one, the quadratic plus $w(1+2p-3a-0.32)$ increases from $a_3$ and exceeds $0.00959$ there.

For the remaining bounds let $R(a)=A+Ba$ be any of the affine expressions in the following table. Completing the square gives the global minimum of $2.88t^2+wR(a)$ as $wR(1/2)-(wB)^2/11.52$. Each entry is a strict lower bound on this minimum, obtainable by rational substitution. Write $V=1-4p-5u+4a$.

| Case | $R(a)$ | Lower bound |
|---|---|---:|
| One high | $1-a$ | 0.00847 |
| One high | $1-a-H_2(a)$ | 0.00563 |
| One high | $1-a-J_3(a)$ | 0.00624 |
| Two high | $2-2a-0.64$ | 0.00601 |
| Mixed pair | $V$ | 0.00550 |
| Mixed pair | $V-H_2(u)$ | 0.00721 |
| Mixed pair | $V-H_3(u)$ | 0.00584 |

**Four to thirteen live sites.** Equation (5) gives $L\ge-s(a-p)\ge-0.75s$. For $s=4$, use $a>0.68$ and $2.88(0.18)^2-3w>c$. For $5\le s\le13$, use $a>0.76$ and $2.88(0.26)^2-13(0.75)w>c$.

**At least fourteen live sites.** For the purpose of Jensen's inequality, evaluate the old member functions $g$ on both children, including any newly zero marginals. Removing a member on the negative branch then decreases this expected sum by at most $10.72(1-a)$ per removed member, since $8(1.34)=10.72$ bounds each raw function. There are at most $s$ such members. By (2),

$$
L\ge-(30p+10.72)s(1-a)\ge-(30p+10.72)\,14(0.75)^{14}.
$$

Here $a>0.89$, so the quadratic in (6) suffices again. This completes the one-step inequality. Summing as in Section 1 yields $H(Y)\le(1-0.00545)\mathbb E\ell$.

### Endpoint and scale

Apply Section 2 with the new $p,c$ and unchanged $\eta=10^{-7}$, $N\ge10^{15}$. The logarithm estimate in Section 4 gives $h(0.252)>0.814432$. Consequently, for $p+\eta\le r/N\le p+2\eta$,

$$
M(r,N)\ge\frac{N(h(p)-h(3\eta)-2e^{-20})-1}{1-c}
>\frac{0.814432-0.000007-10^{-8}}{1-0.00545}N
>0.818887N.
$$

For $2d\le n\le2.727d$ and $d\ge10^{15}$ choose $r,q,N$ by the formulas of Section 3 with the new $p$. They still give $1\le r<d$, $N\ge10^{15}$ and the required interval for $r/N$. Now

$$
A=\frac{0.818887-2(p+2\eta)}{1-p-2\eta}
\quad\text{satisfies}\quad 0<A<1,\qquad 1.727A>0.727.
$$

Thus $2q+M(r,N)>2d+(n-d)A\ge n$. The diagonal inequality and the same descent below $2d$ give $M(d,n)=n-1$ throughout the claimed range.

## 6. A limitation of this route

There is a quantitative obstruction to reaching 3 by improving only the product-input entropy coefficient. Consider **only** the scheme in which one proves $H(Y)\le B(p)\mathbb E\ell$ for every tree on independent Bernoulli($p$) inputs, uses $h(p)/B(p)$ as the asymptotic lower bound per residual site and then applies the diagonal inequality. Necessarily this scheme has a cutoff at most $2+\rho<2.755$, where $\rho$ is the root of $\rho^3+\rho^2=1$ in $(0,1)$.

Here is a short argument using elementary sequential pooling strategies. See also [Aldridge on adaptive testing in the linear regime](https://arxiv.org/abs/1901.09687). Write $b=1-p$. An exact identification tree for product inputs has $H(Y)=Nh(p)$. Take the first two unresolved sites, test them together, and upon a positive answer test the first one. If it is marked, leave the second unresolved. Otherwise the second is marked. Each round uses $1+2p-p^2$ tests in expectation and resolves $2-p$ sites on average. Equivalently, resolve up to and including the first mark, or the whole group if there is none. For triples use the same rule, testing the second site separately only if the triple was positive and the first site negative. This costs $1+2(1-b^3)-p$ tests on average and resolves $1+b+b^2$ sites on average.

The unresolved bits still have the independent prior given the history. The tests reveal only the resolved prefix. Summing these expectations over the events that each round starts, and finishing fewer than three leftover sites individually, gives expected total cost at most $N$ times the ratio of these expectations plus two. Consequently

$$
h(p)/B(p)\le R=\min\{(1+2p-p^2)/(2-p),\ 2p+pb/(1-b^3)\}.
$$

With residual density tending to $p$, the diagonal argument requires $2+(n/d-1)(R-2p)/(1-p)\ge n/d$ in the limit. Substitution of the two bounds for $R$ gives

$$
n/d\ \le\ 1+\min\{1+b,\ (1-1/(1+b+b^2))^{-1}\}.
$$

The first expression inside the minimum increases and the second decreases. They cross at $b=\rho$, proving the obstruction. This calculation places no upper bound on the actual minimax cutoff. A worst-case argument could use rare transcripts that cost substantially more than the mean.
