# Uniform adjacent NK with K = 2

The interval in `claim.json` has width $6.9\cdot10^{-95}$ and lies strictly inside the width $2\cdot10^{-21}$ interval of [darbybailey, PR 216](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/216). It bounds the exponential base $\lambda$ for the **probability** that a fixed genotype is a local peak. I also obtain a bound for the expected number $M_N$ of local peaks valid for every ring size $N\ge4$,

$$
\left|\frac{M_N}{(2\lambda)^N}-1\right|\le (417/1000)^N .
$$

This concerns the random model with independent uniform table entries. The Gaussian and uniform two-site cases are separate targets in the same question.

Run `python3 -I run.py` with Python 3.12. All decisions use integers or fractions. The script generates a trial function, proves pointwise bounds, then uses a reflected left trial to obtain a quadratic error estimate. The last line encloses $\lambda$ to 99 places by outward rounding. The claim uses 96 places.

## From the ring to finite matrices

Let $p_N=M_N/2^N$. By symmetry this is the peak probability at the zero genotype. Conditional on the $N$ table entries there, each bit flip replaces three entries. Different flips use distinct fresh entries, even in a shared table. Each comparison therefore contributes the distribution function of a sum of three independent uniforms,

$$6F(t)=t^3-3(t-1)_+^3+3(t-2)_+^3,\qquad 0\le t\le3.$$

For $N\ge3$, $p_N$ is the integral over the unit cube in $N$ dimensions of the cyclic product of $F(x_i+x_{i+1}+x_{i+2})$. For instance $p_3=1/4$ since the original and the three replacement sums are independent with the same continuous law. Define

$$
(Tg)(x,y)=\int_0^1 F(x+y+z)g(y,z)\,dz,\qquad (Jg)(x,y)=g(y,x).
$$

For the proof use the $n$ equal-subinterval midpoints in each variable and replace the integral by their average. The matrix $T_n$ on ordered pairs has entries $F(x+y+z)/n$ from $(x,y)$ to $(y,z)$ and zeros elsewhere. Use the average inner product. Then $T_n^*=JT_nJ$, and $\|T_n\|\le1$ by Cauchy–Schwarz. The matrix $A_n=T_n^2$ has strictly positive entries $K((x,y),(z,w))/n^2$, with

$$K((x,y),(z,w))=F(x+y+z)F(y+z+w).$$

Write $\lambda_n$ for the positive Perron root of $T_n$ and $f_n$ for its positive unit Perron vector. For fixed $N\ge3$, $\mathrm{tr}(T_n^N)\to p_N$ by the cyclic product formula.

For completeness $\lambda_n$ converges. Our trial below is uniformly positive and bounded, with $mh\le Th\le Mh$. The grid averages $T_nh$ approach $Th$ uniformly on grid points because the integrands in $z$ have uniformly bounded derivatives on each of a bounded number of pieces and at most one jump. Hence every limit point is in $[m,M]$ by the Perron ratio bounds. Take any subsequence with $\lambda_n\to\lambda>0$. Rescale the grid eigenvectors to maximum one and extend them to the square by applying the kernel $K$ with grid averaging and dividing by $\lambda_n^2$. The extensions agree with the grid values and are uniformly bounded and equicontinuous. A uniformly convergent subsequence has nonnegative limit $g$ of maximum one. Passing to the limit gives $T^2g=\lambda^2g$. Since $K$ is positive in the interior in its second argument, $g>0$ everywhere. The continuous positive function $g+Tg/\lambda$ has eigenvalue $\lambda$ under $T$. Applying the grid ratio bounds to this function gives convergence of the entire sequence. The finite-ring estimate below identifies $\lambda$ with the required exponential base.

## Exact transfer on two triangles

Use local coordinates $(X,Y)=(x,y)$ if $x+y\le1$ and $(1-x,1-y)$ otherwise. Each polynomial piece is given on $X,Y\ge0$, $X+Y\le1$. Either trace can be taken on the shared edge. No continuity of the trial across it is assumed.

Let $S=X+Y$ and use the integration variable $z$ on the lower piece and the reflected variable $1-z$ on the upper piece, calling the local variable $u$ in either case. For $0\le u\le1-Y$ the input polynomial is the current piece at $(Y,u)$. On the rest it is the other piece at $(1-Y,1-u)$. The CDF argument $t$ is $S+u$ below and $3-S-u$ above.

First integrate the full cubic $t^3-3(t-1)^3$ against the input. Function `local` forms the four moments of $u$ by the binomial theorem and ordinary integration on both intervals. Restore the truncated powers on $0\le u\le1-S$ by adding $-3(1-S-u)^3$ below and $+3(1-S-u)^3$ above. For a monomial $Y^i u^j$ this correction uses

$$\int_0^{1-S}u^j(1-S-u)^3\,du=\frac{(1-S)^{j+4}}{4\binom{j+4}{4}}.$$

The common denominator in `transfer` includes the final factor six. Each application raises the total degree by at most four.

To generate $h$, iterate at degree 40, eliminating terms above degree 40 by subtracting multiples of falling factorials $(40X)_{\underline a}(40Y)_{\underline b}$ with $a+b>40$. These vanish on the triangular interpolation grid. This projection and normalization use rounded integers only to choose the trial. The actual bound recomputes $Th$ exactly, **without projection**.

Convert both polynomials on each triangle to Bernstein coefficients of degree 44. A monomial $X^aY^b$ contributes at index $(i,j)$ the factor $\binom ia\binom jb a!b!(44-a-b)!/44!$. This follows by multiplying by $(X+Y+1-X-Y)^{44-a-b}$. The code omits the common divisor $44!$. All coefficients of $h$ are positive. As the basis is nonnegative and sums to one, the minimum and maximum coefficient ratios $m,M$ give the claimed pointwise bounds. In particular $m>0.62243$.

## Reflected residual and compression

Use square integrals and write

$$
 B=\langle h,h\rangle,\quad D=\langle Jh,h\rangle,\quad
 R=\langle Jh,Th\rangle/D,\quad W=\|Th-Rh\|^2 .
$$

The same quantities indexed by $n$ use the sampled trial and $T_n$. They converge to the integrals by the uniform quadrature observation above. All integrals use $\int_\triangle X^iY^j=i!j!/(i+j+2)!$. We have $D>0$ and $m\le R\le M$.

The squared Frobenius norm of $A_n$ tends to $H=\int K^2=109424921/653837184$. Indeed, fix $s=y+z$ and integrate in $x,w$ independently. For $i=0,1$ let $G_i(u)=15120\int_0^1 F(i+u+x)^2dx$. Integrating the three successive squares of $6F(i+v)$ on unit intervals gives the following coefficients in increasing order.

    G0 = [60,420,1260,2100,1470,-252,-840,180]
    G1 = [4398,10080,5040,-5040,-2310,1512,420,-180]

Specifically the three cubics are $v^3$, $1+3v+3v^2-2v^3$ and $5+3v-3v^2+v^3$. Integrate 420 times their squares on $[u,1]$ for piece $i$ and $[0,u]$ for piece $i+1$. The density of $s$ gives $15120^2 H=\int_0^1(uG_0^2+(1-u)G_1^2)\,du$.

Work now on sufficiently fine grids, suppressing the index $n$. Let $Q$ be orthogonal projection onto $f^\perp$, $C=QA|_{f^\perp}$, and $e=Qh$. In an orthonormal basis starting with $f$, the first column of $A$ is $(\lambda^2,0,\ldots)^t$. Thus $\|C\|^2\le\|A\|_F^2-\lambda^4<0.132^2$ eventually, by the strict limiting bound on $H-m^4$. Since $QAf=0$,

$$
 (R^2 I-C)e=Q(RI+T)(RI-T)h,\qquad
 \|e\|\le\frac{R+1}{R^2-0.132}\sqrt W<7\sqrt W
$$

with the non-strict version if $W=0$. The rational tests for the limiting values are strict. Since $J(h-e)$ is a left eigenvector and $\langle Jh,(T-RI)h\rangle=0$,

$$
 (\lambda-R)\langle J(h-e),h\rangle=-\langle Je,(T-RI)h\rangle .
$$

The code checks $56^2BW<D^2$, so the inner product on the left is at least $7D/8$. Passing to the limit yields $|\lambda-R|\le8W/D$. This step uses the reflected residual, with no variational principle for a nonsymmetric matrix.

## Finite rings

Return to indexed notation. Set $U=\|T^2 Jh\|^2/B$. Its grid version converges by the same uniform approximation and the continuity of $T Jh$. The code verifies $14^2W/B<10^{-80}$. Thus the positive unit vector $f_n$ differs from $h/\sqrt{B_n}$ on the grid by at most $2\|e_n\|/\sqrt{B_n}<10^{-40}$ for large $n$. This uses the positive inner product and normalization of the projection of $h$ onto $f_n$.

Triangularize $T_n$ unitarily starting with $f_n$. In the same basis $A_n$ has first row of squared norm $\|A_n^*f_n\|^2$. By reflection, the estimate on $f_n$ and $\|A_n\|\le1$, this is at least $U_n-2\cdot10^{-40}$. Removing the entire first row therefore bounds the sum of fourth powers of the moduli of all other eigenvalues of $T_n$. For $N\ge4$, the absolute trace remainder is at most that sum raised to $N/4$. Taking limits gives

$$
 |p_N-\lambda^N|\le(H-U+10^{-39})^{N/4}<(0.417\lambda)^N .
$$

The last comparison uses exact rational arithmetic. In particular $p_N^{1/N}\to\lambda$.

## Sources and checks

The transfer and triangular Bernstein comparison build on [PR 37](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/37) and [PR 216](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/216) at commit 4b1ac5c9dcb17ed0da2dabf2aa347aac865c7398. [PR 276](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/276) studies finite rings for the separate Gaussian two-site case. For the model see [Hwang et al.](https://arxiv.org/abs/1708.06556). The polynomial integration, residual proof and first-row estimate here were developed with Codex. A separate verifier reconstructed the 2070 image coefficients using grid integration and interpolation and checked the residual via Bernstein products.
