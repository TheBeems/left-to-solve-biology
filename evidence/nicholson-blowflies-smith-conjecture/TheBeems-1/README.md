# Nicholson blowflies Smith gap

For `x'(t) = -x(t) + x(t-tau) exp(c+1-x(t-tau))`, every positive solution converges to `c+1` in each of the 1,337 rational rectangles stored in `run.py`. The rectangles lie strictly inside the open gap specified by the problem. Their union has exact area `25515827623959028543/20000000000000000000` (approximately `1.275791381198`). [Problem statement](https://lefttosolve.com/biology/p/nicholson-blowflies-smith-conjecture)

Run `python3.12 -I run.py` from this directory. The program uses only the standard library and takes all input from rational literals in the file. The last line encloses the standalone area of this certificate, with both endpoints equal. Compared with the 45 rectangles from PR #185, the intersection has area `1.08442281758906964573`, the additional region has area `0.19136856360888178142`, and the union has area `1.27604283360888178142`. These decimals are exact. The 45 rectangles enter the area comparison only. The SHA-256 of the UTF-8 input rows with LF separators and no final newline is `c57dff9bde000c01238088f9cb5cb990b021176ebf6c1f3aeea703d9df7e6c1e`. [PR #185 at the comparison revision](https://github.com/lefttosolve-bio/left-to-solve-biology/blob/dbd27b4890bd50c7c214aa1248c2b58d76477edd/evidence/nicholson-blowflies-smith-conjecture/andreasfp96-stack-1/run.py)

## Theorem applications and interval checks

**Gap.** The function `L(c) = c log(1 + (c-1)/(c^2+1))` is increasing for `1<c<1+sqrt(2)` since both positive factors are increasing there. The Hopf delay `acos(-1/c)/sqrt(c^2-1)` decreases with `c>1`. For each rectangle the program checks `exp(-tau0) < L(c0)` and `0 < tau1 sqrt(c1^2-1) < pi` with `cos(tau1 sqrt(c1^2-1)) > -1/c1`. The strict inequalities apply to the closed rectangle, including its edges. [Liz–Tkachenko–Trofimchuk, Section 2](https://arxiv.org/abs/math/0112047)

**Eventual bounds.** Write `K=c+1`, `f(x)=x exp(K-x)`, `F_c(y)=f(K+y)-K` and `h=1-exp(-tau)`. The hypotheses of Lemma 7 hold since `f` is nonnegative on the positive half-line, `f(0)=0`, `f'(0)>1`, `f` has its unique critical point at 1 with `f''<0` on `[0,1]`, and `K>1`. Positive histories give the finite positive `liminf` and `limsup` of that lemma. The lemma encloses the interval of those limits in its image under the map `G(x)=K+h(f(x)-K)`. Corollary 9 starts the limit interval in `[G(G(1)), G(1)]`. [Liz–Röst, *On the Global Attractor of Delay Differential Equations with Unimodal Feedback*, Lemma 7 and Corollary 9](https://arxiv.org/abs/0807.3022)

For a slab let `H` be an interval upper bound for `1-exp(-tau1)`. A shifted upper bound is `U=H(exp(c1)-c1-1)`. A shifted lower bound is `L=H F_c1(U)`, since `F_c(y)` decreases in `y>=0` and in `c` for `y>=0`. Each subsequent refinement uses `[max(L,H F_c1(U)), min(U,H F_c1(L))]` when `L>=-c0`. On this band each `F_c` decreases in `y`, since `K+L>=1`. At its positive endpoint `F_c(U)<=0` decreases with `c`. At its negative endpoint `F_c(L)>=0` increases with `c`. This proves, uniformly throughout the slab, that the image contains the limit interval inside the refined band. The program rounds both endpoints outwards and decreases the final `L` by at least `10^-25` so every trajectory eventually stays strictly above `L`.

**Sector.** Put `w(y)=-F_c(y)`. The checks `c0+1+L>0` and `F_c0(L)>0` imply `F_c(y)>0` on `[L,0)`, using unimodality and `F_c(0)=0`. For `y>0`, `F_c(y)<0` and `w(y)/y` is an average of `(c+t)exp(-t)` over `0<=t<=y`, so it is at most `c`. On the negative side set `u=-y` and use

```text
w(-u)/(-u) = (1/u) integral_0^u (c-t) exp(t) dt
            = sum_{n>=0} (c-n)u^n/(n+1)! .
```

The continuous quotient at zero is `c`. The average increases with `c`. If `c<2`, the integrand has second derivative `(c-2-t)exp(t) <= c-2`, giving the bound `c+3(c-1)^2/(8(2-c))` by integrating the quadratic upper bound and maximizing it. Otherwise, or if this bound is too large, the polynomial through degree 16 gives an upper bound because all omitted terms are nonpositive. Its second derivative is at most `max(0,(c-2)/3)` for `u>=0`. The program verifies on each subinterval that the polynomial's midpoint value plus the absolute midpoint slope times the radius and half the curvature bound times the squared radius is strictly below the rational sector end `k`. For `y<L` extend `w` by `y w(L)/L`. The extension is continuous and globally Lipschitz and has sector `[0,k]`. The original tail of any trajectory obeys this extended equation once its whole delay history is above `L`.

**Absolute stability.** Write `W` for the sector extension. Use Wigren's formulation of the Popov criterion, citing Vidyasagar's Theorem 6.7.63. For Fig. 4 with `v = u2 + g*(u1-W(v))`, the theorem gives `v` square integrable if `u1`, `u2`, and `u2'` are square integrable, `g` and `g'` are causal integrable functions plus causal Dirac masses with absolutely summable coefficients, and `1/k + Re((1+i r omega) ghat(i omega))` has a uniformly positive lower bound for `omega>=0` with `r>=0`. Set `v(t)=y(t-tau)`, `u1=0`, and `g(t)=exp(-(t-tau))` for `t>=tau`, with `g=0` before `tau`. Then `g'` is the Dirac mass at `tau` minus `g`, and `ghat(s)=exp(-s tau)/(1+s)`. Variation of constants gives `u2(t)=y(t-tau)` before `tau` and `u2(t)=exp(-(t-tau))y(0)` thereafter. The frequency inequality, multiplied by `1+omega^2`, is `N(tau,omega)>0`, where

```text
N(tau,omega) = (1+omega^2)/k+(1+r omega^2)cos(omega tau)
               -(1-r)omega sin(omega tau).
```

Here `r` is the rational Popov multiplier in the input row. If `y` is eventually nonnegative or eventually nonpositive, the sector gives `(|y|)'<=-|y|` once the delay history has that sign. Otherwise restart the clock one delay after a late zero, when the whole history is differentiable and in the sector. Then `u2(0)=0` and both pieces of `u2` join continuously at `tau`. Both `u2` and its causal weak derivative are square integrable. The Lur'e system is globally well posed since `W` is Lipschitz. The computed frequency margin gives `v` square integrable. The trajectory and its derivative are bounded on this tail by the eventual bounds and the differential equation, so `v` is uniformly continuous. A uniformly continuous square-integrable function tends to zero, proving convergence to `K`. [Wigren, *IET Control Theory & Applications* 10 (2016), Lemma 2 and Fig. 4](https://doi.org/10.1049/iet-cta.2015.0580) · [Author manuscript, equation (37) and Appendix A.3](https://www.diva-portal.org/smash/get/diva2%3A1869830/FULLTEXT01.pdf#page=10)

**Frequency coverage.** For `omega>=Omega` the modulus of the Popov transfer term is `A(omega)=sqrt((1+r^2 omega^2)/(1+omega^2))`. The conditions `0<r<1/k<1` and `k^2(1+r^2 Omega^2)<1+Omega^2` give `A(omega)<1/k` on that entire tail. For `0<=omega<=Omega` the phase of the cosine in the normalized frequency expression is `phi(omega,tau)=omega tau+atan(omega)-atan(r omega)`. The condition `r Omega^2<1` makes `atan(omega)-atan(r omega)` increasing throughout the interval. The test `Omega tau1<pi` plus strict positivity of `(1+r Omega^2)sin(Omega tau1)+(1-r)Omega cos(Omega tau1)` gives `phi(Omega,tau1)<pi`, since that expression has the sign of `sin(phi)` and `0<=phi<3pi/2`. The real transfer term is therefore nonincreasing in `tau` over the entire compact region. The verifier checks only `tau1`, bisecting the frequency interval. Each accepted subinterval uses a midpoint value of `N`, a midpoint bound for `|N'|`, and the following bound for `|N''|` on `[0,Omega]`:

```text
2/k + 2r + 4r Omega tau1 + (1+r Omega^2)tau1^2
    + 2(1-r)tau1 + (1-r)Omega tau1^2 .
```

## Arithmetic and reproduction

- `Fraction` supplies the exact geometry and the rational tail and phase prerequisites. Intersection areas use the product of the exact intersection lengths, with no double counting because both families are disjoint in their interiors.
- Decimal interval endpoints use 48 significant digits. Basic arithmetic uses directed rounding. Decimal's correctly rounded `exp`, `ln`, and `sqrt` are widened by one representable number on their respective sides. Sine and cosine use Taylor polynomials through degree 39 (zero coefficients included), with a certified error at most `4^40/40! < 10^-23` on `[0,4]`. A rational Machin-formula check encloses the required lower bound on pi.
- The dyadic subdivisions cover their complete intervals through the common midpoint. Each Taylor radius bounds both endpoint distances, including any rounding in the choice of midpoint. Each search has a finite node limit that raises an error if reached before all subintervals pass.
