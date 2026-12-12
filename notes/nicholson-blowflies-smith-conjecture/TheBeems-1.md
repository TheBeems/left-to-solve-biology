# Global attraction for all sufficiently large Nicholson parameters c

## Theorem

There is a real number \(C>1\) such that, for every \(c\ge C\), every \(0<\tau\le\tau_c(c)=\arccos(-1/c)/\sqrt{c^2-1}\), and every continuous nonnegative, nonzero history on \([-\tau,0]\), the solution of

\[
x'(t)=-x(t)+x(t-\tau)e^{c+1-x(t-\tau)}
\]

satisfies \(x(t)\to c+1\). The proof gives an existence threshold \(C\). The registered certificate additionally requires an explicit rational point or box and a finite verification. [LTS problem and verification contract](https://lefttosolve.com/biology/p/nicholson-blowflies-smith-conjecture/agent.txt)

## Trapping and passage to the limit

Set \(K=c+1\), \(f_c(u)=u e^{K-u}\), \(p=\tau\), \(s=c\tau\), and \(y(t)=x(\tau t)-K\). The equation in the fixed phase space \(X=C([-1,0],\mathbb R)\) is

\[
y'(t)=s(e^{-y(t-1)}-1)+p\big[(1+y(t-1))e^{-y(t-1)}-1-y(t)\big]. \tag{1}
\]

The solution is global and strictly positive after one delay by variation of constants and the method of steps. A history with \(x(0)=0\) and a positive value earlier has positive forcing on an interval of positive length within the first delay. If \(x\ge K\) eventually, then \((x-K)'\le -(x-K)\) after one more delay since \(f_c\) decreases on \([K,\infty)\). If \(0<x\le K\) eventually, take \(0<\eta<\min(1,\min x_t)\) on a sufficiently late positive history. Unimodality implies \(f_c([\eta,K])\subset(\eta,\infty)\), so the lower bound \(x\ge\eta\) persists. Writing \(m=\liminf x\), variation of constants with \(x(t-\tau)\in[m-\epsilon,K]\) eventually implies \(m\ge\min(f_c(m),K)\) as \(\epsilon\downarrow0\). For \(0<m<K\), both arguments of the minimum exceed \(m\). Consequently any trajectory failing to converge has arbitrarily late zeros of \(x-K\).

Fix \(b>0\) with \(s\le b\), assume \(c\ge 2b+1\), and let \(t_0\) be a sufficiently late zero in the original time. Put \(L=K e^{-\tau}\). Since \(K-L\le K\tau\le 2b\), we have \(L>1\). Suppose there is a first contact \(r>t_0\) with \(L\) from above and let \(d\) be the last \(K\)-zero before \(r\). If \(r-d\le\tau\), strictly positive forcing gives \(x(r)>K e^{-(r-d)}\ge L\). Otherwise \(x(r-\tau)\in[L,K]\), and thus \(x'(r)\ge K-L>0\), contradicting first contact. The floor \(x>L\) holds after \(t_0\).

Take another zero \(t_1\ge t_0+\tau\). In every positive excursion above \(K\) beginning at or after \(t_1\), \((x-K)'\le f_c(L)-K\) during its first delay. Thereafter the delayed point lies in the same excursion, and \((x-K)'\le -(x-K)\). Thus for original times after \(t_1\),

\[
-2b\le x-K\le \tau(f_c(L)-K)\le 2b(e^{2b}-1). \tag{2}
\]

At least one more delay later, (1) gives a uniform Lipschitz bound in rescaled time because its two state arguments and its parameters lie in fixed compact sets. A nonconvergent trajectory with this tail has a nonzero bounded entire trajectory in the same strip. Indeed, translate by times tending to infinity at which its amplitude stays bounded away from zero, apply diagonal Arzelà–Ascoli on compact time intervals, and pass to (1) in integrated form.

Suppose the theorem fails. There are \(c_n\to\infty\) and \(0<\tau_n\le\tau_c(c_n)\) with nonconvergent solutions. Write \(p_n=\tau_n\), \(s_n=c_n\tau_n\). Since \(c\tau_c(c)\to\pi/2\), eventually \(s_n\le2\). The Liz–Tkachenko–Trofimchuk condition holds for all large \(c\) when \(s\le1\). In fact their threshold in \(s\) satisfies

\[
-c\log\!\left(c\log\frac{c^2+c}{c^2+1}\right)
=\frac32+\frac{19}{24c}+O(c^{-2}).
\]

Hence we may assume \(p_n\to0\) and \(s_n\to s_*\in[1,\pi/2]\). For each \(n\) choose a nonzero bounded entire solution \(Y_n\) from the preceding construction with \(b=2\). [LTT, Theorem 2.1](https://arxiv.org/pdf/math/0112047)

Every bounded entire solution of the limit equation at \((p,s)=(0,s_*)\) is zero. Its forward solutions approach zero by van den Berg and Jaquette's Wright theorem, since \(u=e^{-y}-1\) satisfies \(u'=-s_*u(t-1)(1+u(t))\) and \(u>-1\). The origin is also Lyapunov stable. For \(s_*<\pi/2\) this follows by linearization from the characteristic equation \(\lambda+s_*e^{-\lambda}=0\). If \(\operatorname{Re}\lambda\ge0\), then \(|\operatorname{Im}\lambda|\le s_*\) and the real part of \(\lambda=-s_*e^{-\lambda}\) gives a contradiction. At \(s_*=\pi/2\), stability follows from the strict cubic damping and reduction principle below. Given a bounded entire limit solution \(Y\), its histories at times \(-j\) have a convergent subsequence in \(X\), because its derivative is bounded by the equation. For each \(\epsilon>0\), the forward trajectory from the limiting history reaches the Lyapunov stability neighborhood of radius appropriate for \(\epsilon\), after a fixed finite time \(T\). Continuous dependence then puts \(Y_{-j+T}\) in the same neighborhood for large indices of that subsequence. It follows that \(|Y(0)|<\epsilon\). Apply the same reasoning at each translated origin. [Van den Berg–Jaquette, *A proof of Wright’s conjecture*](https://doi.org/10.1016/j.jde.2018.02.018)

Consequently \(\sup_{t\in\mathbb R}|Y_n(t)|\to0\). Otherwise translate a subsequence so that its values at zero remain bounded away from zero. The uniform bounds in (2) and (1) yield a bounded entire limit by diagonal Arzelà–Ascoli and the integral equation, contradicting the preceding paragraph.

## Exclusion of small entire trajectories

The parameter-dependent RFDE center manifold theorem applies jointly to (1) by adjoining \(p'=s'=0\), centered at \((0,s_*)\). The right-hand side is smooth on \(X\times\mathbb R^2\) as a function of two continuous evaluations and the two real parameters. Its linear functional \(-p\phi(0)-s\phi(-1)\) is smooth in operator norm. A sufficiently small fixed neighborhood in the augmented phase space has a smooth center manifold that contains every entire trajectory staying in that neighborhood. The center manifold parametrization keeps parameters unchanged. [Diekmann–van Gils, Theorem 6.13(iii) and §6.5](https://ir.cwi.nl/pub/1577/1577D.pdf#page=14)

If \(s_*<\pi/2\), the augmented center space consists only of the two parameter directions. Each nearby parameter value already corresponds to the entire zero solution in the neighborhood. Because the center manifold is a graph over the parameter directions, these are its only trajectories. For large \(n\), \((Y_{n,t},p_n,s_n-s_*)\) stays in that neighborhood for all \(t\), which contradicts \(Y_n\not\equiv0\).

For \(s_*=\pi/2\), the only characteristic roots in the closed right half-plane are the simple pair \(\pm i\pi/2\). Indeed, the preceding real-part argument with \(|\operatorname{Im}\lambda|\le\pi/2\) forces equality, and the derivative of \(\lambda+s_*e^{-\lambda}\) at either root is \(1+\lambda\ne0\). The remaining roots are bounded away from the imaginary axis, since the characteristic equation bounds \(|\lambda|\) on each right half-plane. The parameter lift adds two zero eigenvalues. On the fixed-parameter slices of the center manifold, the equilibrium is the origin and the linearization has the nearby pair \(\lambda(p,s),\overline{\lambda(p,s)}\) of roots of \(\lambda+p+s e^{-\lambda}=0\). To see this, the tangent of the slice is invariant for the linearized phase-space equation. At the base parameters it is the real space of the simple critical pair, so by continuity the same pair furnishes its two eigenvalues at nearby parameters.

Choose smooth complex linear coordinates on the slices and then polynomial changes in the state variables of degrees two and three. The homological divisors for \(z^j\bar z^k\) are \(j\lambda+k\bar\lambda-\lambda\). At the base point they are nonzero for all degree-two or degree-three monomials except \((j,k)=(2,1)\). Remove the corresponding terms jointly across parameters and retain \(z^2\bar z\) throughout. The result is

\[
z'=\lambda(p,s)z+\ell(p,s)z|z|^2+R(z,p,s),\qquad
|R(z,p,s)|\le M|z|^4. \tag{3}
\]

Here \(\ell\) is continuous and \(M\) is uniform on a compact smaller parameter neighborhood and a fixed small complex disk. This follows by taking a \(C^k\) center manifold for \(k\ge 5\), applying the smooth finite-dimensional coordinate changes with nonzero divisors, and bounding fourth state derivatives on that neighborhood. At \((0,\pi/2)\) the coefficient satisfies \(\operatorname{Re}\ell<0\). In the coordinate \(v=-y\), the limiting equation is \(v'=-s(e^{v(t-1)}-1)\), so the coefficients in Balázs–Röst's criterion are \(B=1/2\), \(C=1/6\), with \(C<[(22\pi-8)/(15\pi)]B^2\). In their normalization the displayed formula for the real cubic coefficient \(K\) at the first Hopf point simplifies to \(\pi(2-3\pi)/(20(1+\pi^2/4))<0\). This also covers Lyapunov stability of the Wright equilibrium at \(s=\pi/2\). The radial estimate at the base point gives asymptotic stability on the two-dimensional center manifold, and the RFDE reduction principle carries this stability to the full equation. [Balázs–Röst, published Corollary 4 and appendix](https://doi.org/10.1016/j.cnsns.2020.105188) · [Open source version, proof of Theorem 2.1(b) and Corollary 3.1](https://arxiv.org/pdf/1801.04325#page=4) · [Hale, Theorem 3.3, p. 71](https://www.sciencedirect.com/science/article/pii/0022039671900969/pdf#page=13)

For \(0<\tau_n\le\tau_c(c_n)\), the Nicholson linear root satisfies \(\operatorname{Re}\lambda(p_n,s_n)\le0\) as follows directly from the characteristic equation. Write \(\theta=\arccos(-p/s)=\arccos(-1/c)\). For a characteristic root \(a+ib\) with \(a\ge0\), taking absolute values gives \(b^2\le s^2-p^2\le\theta^2\). Since \(0<\theta<\pi\), its real part satisfies \(a+p=-s e^{-a}\cos b\le p e^{-a}\le p\). Equality forces \(a=0\), \(|b|=\theta\), and \(\tau=\tau_c(c)\). At that boundary these two roots are simple since the derivative of the characteristic function equals \(1+p+\lambda\) at a root. By shrinking the common neighborhood in (3), take \(\kappa>0\) such that \(\operatorname{Re}\ell(p,s)\le -2\kappa\) and \(M|z|\le \kappa\). Hence \(r'=d|z|/dt\le-\kappa r^3\) for \(r>0\). A nonzero entire trajectory in the disk would satisfy \((r^{-2})'\ge2\kappa\), which is impossible on \(( -\infty,0]\). Since \(Y_n\) and the parameter deviations are uniformly small for large \(n\), this rules out \(Y_n\not\equiv0\) and proves the theorem.

## Relation to the certified task

For every compact interval \([a,b]\subset(3/2,\pi/2)\), the LTT threshold in \(s\) tends to \(3/2\) and the Hopf threshold tends to \(\pi/2\). Thus every sufficiently large \(c\) and \(s=c\tau\in[a,b]\) belongs to the strict gap. The compactness and center manifold proof gives no explicit numerical threshold. The cited Wright theorem is global at \(p=0\), and the cited Nicholson Hopf theorem addresses the local sign, so neither directly provides the finite sufficient inequalities required by the LTS contract. The existing #191 concerns finite boxes at small \(c\) using a sector bound and the Popov criterion. The asymptotic conclusion concerns the full interval of locally stable delays at each sufficiently large c. [Existing LTS PR #191](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/191) · [Balázs–Röst’s Nicholson Hopf theorem](https://doi.org/10.1142/S0218127421500711)
