# Two triangular families of positive tests on one exceptional path

Consider the [Hu–Hwang–Wang problem](https://lefttosolve.com/biology/p/group-testing-hu-hwang-wang-cutoff). The hidden input is a set of exactly $d$ marked items among $n>d$ items. A test asks whether a chosen subset meets this set. Write $M(d,n)$ for the minimum worst depth of a deterministic adaptive tree identifying the input. Call a test **wide** if it contains at least three items. Occurrences of tests are counted separately.

**Necessary condition.** Suppose the conjecture fails and $h$ is the smallest number of marks for which it fails. In **every** identifying tree of depth at most $n-2$ with $d=h$ and $d<n\le3d$, there is an input with an ordering $p_1,\ldots,p_d$ of its marks and $2d$ distinct positive test occurrences $A_i,B_i$ on its path such that

* the $A_i$ occur in increasing index order, and $B_i$ occurs after $A_i$,
* both $A_i$ and $B_i$ contain $p_i$ and avoid $p_1,\ldots,p_{i-1}$,
* $A_2,\ldots,A_d$ are wide.

Consequently the two incidence matrices on the marked columns, with each set of rows arranged by index, are upper triangular with unit diagonal over every field. The positive wide tests on this one path have rank at least $d-1$, even on the marked columns alone. At most $d-2$ tests on the path can be negative. No chronological ordering of the $B_i$ relative to one another is required.

This is a restriction on potential counterexamples. It gives neither a larger numerical cutoff nor a solution of the conjecture. It concerns rare paths, in contrast to the mean entropy method in [#360](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/360).

## 1. The row just beyond the conjectured range

Put
$$
f(d,n)=\min\{n-1,\lfloor (n+3d)/2\rfloor-1\}.
$$
For $d\ge1$ call a correct tree **short** if its height on admissible inputs is strictly less than $f(d,n)$. Let $D$ be the least $j\ge1$ admitting a short tree at some $j<u\le3j+2$, with $D=\infty$ if none exists. The use of these two extra columns is classical. See [Leu](https://doi.org/10.1017/S1446181108000175) and the discussion following B3 in [#277](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/277).

If $h$ exists, $D\le h$ and $D\ge h-1$. Indeed a short tree at $u\le3j$ already violates the conjecture. At $u=3j+1$, restricting to inputs omitting a given site gives a tree of depth at most $3j-2$ on $3j$ sites. At $u=3j+2$ a short tree has depth at most $3j-1$. On $3j+3$ sites with $j+1$ marks, test a pair. A negative answer leaves $3j+1$ sites, costing at most $3j$ more tests. On a positive answer test one member, thereby locating a mark. Remove it and use the short tree, ignoring any extra information. Total depth is at most $3j+1$ in either case. Hence $h\le j+1$.

We prove the stronger path statement for **any** short tree at any $n>d$, requiring $A_i$ to be wide whenever $d-i+1\le D$. In particular the last $\min(d,D)$ rows of the first family are wide. This implies the necessary condition above.

## 2. Simulating the positive branch while keeping the path

Here is the pair simulation B3 of [SpicyTrading, #277](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/277), specialized to one positive pool. We include the last-level detail since we will need to recover a second positive occurrence for each pivot.

Suppose $d\ge2$, $n\ge d+2$, and the root of a tree of height $H$ tests a pool containing distinct $x,y$. Follow its positive child. Simulate a problem with $d-1$ marks on the other $n-2$ sites and a proxy $w$. Each simulated input has two lifts. In one, mark $x$ and give $y$ the status of $w$. In the other, interchange $x,y$. Both are admissible and answer the root positively.

While tests avoid the pair, ask them unchanged. At the first subsequent test touching the pair, choose a touched member $p$ as the fixed mark, let the other represent $w$, and supply the positive answer for free. From there skip every test containing $p$ with a positive answer and ask all others after renaming. The lift is now fixed. If a leaf is reached without touching the pair, both lifts have to coincide, so $w$ is marked. In all cases the output determines the simulated input.

The simulation uses at most $H-2$ tests, allowing the following early termination. If at depth $H-1$ in the original tree no test after the root has touched the pair and the last query also avoids it, no consistent lift can contain just one of $x,y$. Its swap would give the same transcript. For any consistent lift containing both, every site outside it has already occurred in a negative test. Otherwise replace $x$ by that site, preserving the root answer via $y$ and all subsequent answers, a contradiction. Thus the complement of the union of negative tests is the unique possible lift among our inputs. Output it without asking the last query. The positive family here has at least two inputs, so $H\ge2$.

**Path observation.** If the simulated path tests every simulated mark at least once, there must be a first touch after the root. Otherwise $w$ is marked, including in the early termination case, yet no simulated query contains it. Thus on such a path we recover two distinct positive occurrences containing $p$, the root and the first touch. Every actually asked simulated test lifts to a different occurrence avoiding $p$, preserving its size and its incidence on all the other marks. The first touch can come after several of those occurrences.

## 3. Induction on the population

Delete empty queries. For $n=d+1$ the only informative tests are singletons and locating the unique unmarked item takes $n-1$ tests in the worst case. For $d=1$ and $n\le3$ the leaf count suffices. No short tree exists in these cases. Otherwise let the root pool have size $s$.

* If $s=1$, take the negative child and remove the tested item from all queries. This gives a short tree because $1+f(d,n-1)\ge f(d,n)$. Apply induction. Lifting restores only unmarked sites and cannot decrease test sizes.
* If $s=2$ and $n>3d$, do the same with the negative child and two removed sites. Here $n-2>d$ and $1+f(d,n-2)\ge f(d,n)$.
* If $d=1$ and $s\ge3$, follow the positive child. There are at least three possible marked sites in the pool. Some later test distinguishes two of them. Take the positive side at the first such split. The root and this test give the required pair of occurrences.
* In the remaining cases $d\ge2$ and $s\ge2$. Section 2 yields a short tree since $2+f(d-1,n-1)\ge f(d,n)$. If $s=2$ then $n\le3d$, so $n-1\le3(d-1)+2$ and this short tree forces $D\le d-1$. Thus whenever $d\le D$ the present root is wide.

In the last case apply induction to the simulated tree. The selected path tests every simulated mark because each is a pivot. Use the path observation, prepend $p$ to the pivot order, use the root and first touch for $A_1,B_1$, and lift the remaining rows in their original order. This proves all assertions, including the required widths. The three inequalities follow directly from the two terms defining $f$.

## 4. Consequences for restricted strategies

Even without any finite search, $D\ge2$ by the leaf count at $d=1$ through $n=5$. More generally suppose $M(j,u)\ge f(j,u)$ has been verified for $1\le j\le b$ and $j<u\le3j+2$. Then for every $d>b$, $n>d$, a tree whose positive wide rows on **each** path have rank at most $b$ over a fixed field has worst depth at least $f(d,n)$. Indeed $D>b$, and the triangular submatrix on the last $\min(d,D)$ pivots contradicts that rank bound in a short tree. Restriction to marked columns can only lower rank. This covers, for example, strategies using arbitrarily many wide tests from a family whose incidence vectors span dimension at most $b$.

Conditionally on the finite rows reported in [#277](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/277), one can take $b=5$ using the rows reported there as independently checked, or $b=6$ also using the single-implementation entry $(6,20)$. No finite computations are needed for the path theorem itself. The unresolved step is to rule out short trees that do admit such paired positive tests.
