# Five branches of hyperbolic limit cycles in a seven-parameter box

The nominal example, section centers and integer Taylor integrator are due to [0thomas, PR #403](https://github.com/lefttosolve-bio/left-to-solve-biology/tree/33cff0f7bb125ad393db6c85f428a21b6cf1cdd8/evidence/leslie-holling-iii-limit-cycles/0thomas-1) (desk notes 4833, 4834, 4837). We verified that example in note 4888. This submission adds an explicit neighborhood and validates all five branches uniformly by separating the phase and transverse variations.

**Claim.** Independently multiply each of the seven nominal parameters by any real factor in $[1-\rho,1+\rho]$, where $\rho=10^{-19}$. Throughout this closed box each of the five section intervals used below contains exactly one fixed point of the first downward return. They give five distinct hyperbolic limit cycles. In order of increasing initial abscissa, the third and fifth attract and the other three repel. The output $[5,5]$ counts the five certified branches. This gives a lower bound of five on the total number of cycles. Additional orbits elsewhere remain possible.

The nominal parameters are
$$
r=H=1,\quad K=100,\quad s=0.99022810793,\qquad A=0.483192065,\quad B=1.049153416,
$$
$$
a=100/(AB),\qquad b=-0.99-1/A-1/B,\qquad m=0.99a(1-A/100)(1-B/100).
$$
All decimals are exact. $H$ denotes the model's parameter $h$. The integration scale $h_*=AB/25$ (variable `h` in the program) stays fixed. Run with Python 3.12 and assertions enabled. The checks use integers and fractions.

## Coordinates and parameter bounds

For each system use $z=1-y/(Hx)$ and multiply the original field by $h_*D$, where $D=1+bx+ax^2$. This is equivalently multiplication by $xD$ and then by $h_*/x$. The program checks $b^2<4a$ uniformly and $x>0,\ z<1$ on every step. Thus both the coordinate change and the positive time change preserve the return map in $x$ on $z=0$. Define
$$
M=h_*mHx^2,\quad W=h_*sD,\quad R=M-W,\quad P=h_*r(1-x/K)D-M.
$$
The field is $F=x(P+Mz)$ and $G=(1-z)(P+Rz)$. Its divergence is
$$
\theta=xP'+R+(3M-2R)z.
$$

Join the nominal tuple to any point of the box along a straight segment with parameter $\lambda\in[0,1]$. Each uncollected coefficient of $P,M,W$ has at most three multiplicative factors that vary, and at most one reciprocal factor. Each varying factor relative to its nominal value belongs to $[1-\rho,1+\rho]$ and has derivative of magnitude at most $\rho$. The product rule therefore bounds the absolute derivative of each term by its nominal absolute value times
$$
d=4\rho(1+\rho)^3/(1-\rho)^2.
$$
The same bound controls the difference from nominal values. Sum before cancellation to get the arrays dP, dM and dW. Evaluating these nonnegative polynomials on $u=\max|x|,\ v=\max|z|$ gives the field bounds df and dg. For the trace use $3M-2R=M+2W$. For the Jacobian use
$$
J_{11}=P+xP'+3Mz,\quad J_{12}=xM,\quad
J_{21}=(1-z)(P'+R'z),\quad J_{22}=(1-2z)R-P.
$$
The four error bounds in the code follow by the triangle inequality. These formulas are in the original $(x,z)$ coordinates.

## Nominal integration

For each unit step the nominal reference is a pair of degree-40 polynomials $X/S,Z/S$, where $S=10^{80}$ and the arrays contain integers. The recurrence in jet uses the coefficients of $P,M,W$ cleared by their common denominator $L$. It computes the full polynomial defect through degree 160, since the field has degree at most four. The derivative terms of orders 0 to 39 are subtracted on denominator $LS^4$. Summing the absolute residual coefficients separately gives rx and rz, uniform defect bounds on the unit interval. The signed coefficient sums in cover bound each polynomial throughout the step.

The nominal error bound $e$ uses the Euclidean norm in $(x,z/w)$, with positive $w$ chosen per step. On changing $w$ multiply by $\max(1,w_{\rm old}/w)$. The trial box pads the polynomial ranges by $r_*$ and $\max(w,1/50)r_*$. On this box the nominal scaled Jacobian has symmetric part with largest eigenvalue at most
$$
\max(J_{11},J_{22})+|wJ_{12}+J_{21}/w|/2.
$$
The code bounds this above by a nonnegative lam. The differential inequality for the error norm gives a bound $(e+\mathrm{rx}+\mathrm{rz}/w)\exp(\mathrm{lam})$ throughout the step. The new value is rounded upward and checked strictly below $r_*$. This closes the nominal enclosure by first exit. All exponential bounds use $\exp(t)\le(1-t/32)^{-32}$ for $t<32$, with upward rounding of $t/32$.

## Separating motion along the orbit from transverse motion

For the parameter variation use fixed coordinates $(x,50z)$. Write $f=(F,50G)$ for the actual field in these coordinates, $J$ for its Jacobian in them, $u=\partial_\lambda f$ at fixed state, $v=\partial_\lambda(x,50z)$ at fixed time, and $Rf=(-50G,F)$ for rotation by a right angle. In this section the rotation letter is unrelated to the earlier polynomial. Set
$$
p=\frac{f\cdot v}{|f|^2},\qquad q=\det(f,v),\qquad
v=pf+q Rf/|f|^2.
$$
The squared speed is bounded below by the sum of the squared minimum absolute components on the trial box, checked positive. Differentiating with $\dot v=Jv+u$ and $\dot f=Jf$ gives
$$
\dot q=\theta q+\det(f,u),\qquad
\dot p=\frac{q}{|f|^4}(Rf)\cdot(J+J^T)f+\frac{f\cdot u}{|f|^2}.
$$
The second numerator involving $J$ has absolute value at most
$(|J_{11}-J_{22}|+|J_{12}+J_{21}|)|f|^2$ before multiplication by $q$. The code calls the parenthesized bound sym and includes the factors $1/50$ and $50$ for the off-diagonal entries. The trace is unchanged by the scaling.

The initial abscissa may vary linearly from a nominal value by up to radius, so initially $|q|\le50|G|\cdot\mathrm{radius}$ and $|p|\le |F|\cdot\mathrm{radius}/|f|^2$. At each step area and phase bound the incoming absolute values of $q$ and $p$. With $g$ an upper bound on $\exp(\max(0,\sup\theta))$ and force bounding $|\det(f,u)|$, variation of constants gives
$$
|q(t)|\le g(\mathrm{area}+\mathrm{force})=\mathrm{qmax}
$$
up to outward rounding throughout that step. Integration of the bound for $|\dot p|$ gives the updated phase. For the end of the step we use the sharper bound
$$
|q(1)|\le \exp\left(\int_0^1\theta\,dt\right)\mathrm{area}+g\,\mathrm{force}
$$
in local time, retaining contraction. The exponential of the integral is bounded using the certified trace primitive below.

The component bounds from the decomposition of $v$ give
$$
\mathrm{ex}\ \ge e+\mathrm{phase}\,|F|+\mathrm{qmax}\,50|G|/|f|^2,\qquad
\mathrm{ez}\ \ge we+\mathrm{phase}\,|G|+\mathrm{qmax}\,|F|/(50|f|^2).
$$
They bound the distance to the reference polynomials by integration in $\lambda$ over length at most one. To justify this argument simultaneously on all steps in a call, start at $\lambda=0$ with the strict nominal enclosures. As long as the solutions are in the trial boxes the estimates above hold. A first contact at any time is impossible because ex and ez are strictly smaller than the two paddings, including at a step boundary in both adjacent boxes. Compactness of the finite set of closed boxes, local existence and smooth dependence for polynomial ODEs give continuation to $\lambda=1$.

## Trace and return sections

The trace along the approximate solution has degree at most 120. The array T integrates its coefficients, each rounded down to a multiple of $1/S$. The error de includes $2\,\mathrm{len}(T)/S$ for coefficient and Horner rounding. It also includes the direct parameter error dtau and
$\mathrm{ex}\,\sup|\theta_x|+\mathrm{ez}\,\sup|\theta_z|$
for the nominal trace gradient on the box. This holds for every partial step, so the complete integral bound used for area is available after the component checks. No bound on the outgoing area was used to obtain those checks.

Use the five rational centers listed in run.py with respective radii $(10,2,8,7,3)\cdot10^{-10}$. For each center there are three calls.

* At each endpoint the initial point is fixed and only the parameters vary.
* At the midpoint the initial point varies over the whole interval at the same time as the parameters. Each particular choice is reached by its own straight line in this product box.

The polynomial enclosures, end signs and sign of $G$ on every possible crossing step prove that each trajectory leaves $z=0$ downward, crosses upward once and returns downward. In particular the section maps are smooth with these same crossing windows throughout each interpolation. All step ends exclude zero. At a trial time $t$ in a crossing step, the absolute value of the nominal $z$ is at most the absolute Horner value plus $we+\mathrm{len}(Z)/S$. Dividing by the minimum of $|G|$ bounds the time error dt. Using ez in place of $we$ gives t_all for the whole family. The bisection only chooses a trial time. Its accuracy is checked by these bounds. Add t_all times a bound for $|\theta|$ to the partial integral error at that time.

To enclose the nominal crossing abscissa use Horner evaluation with its rounding error, the nominal state error and $\mathrm{dt}\cdot\sup|F|$. At a crossing the moving time contributes a term parallel to $f$, so
$$
\frac{d x_{\rm hit}}{d\lambda}=v_1-Fv_2/(50G)=-q/(50G).
$$
Thus the extra abscissa error for parameter and initial variation is at most $\mathrm{qmax}/(50\inf|G|)$. Keeping this estimate separate from the time error avoids charging a large phase shift as transverse displacement.

The endpoint displacements have opposite signs for every parameter tuple. The intermediate value theorem supplies a fixed point in each interval. For any such fixed point, the derivative of the return map is $\exp\int\theta\,dt$ by Liouville's formula and the trivial tangential multiplier. The verified signs of the integrals on the full intervals are respectively $+,+,-,+,-$. Thus every zero of the displacement in a given interval is simple with the same crossing direction. There can be only one, since consecutive simple zeros cross in opposite directions and accumulation would force a nonsimple zero. The implicit function theorem and uniqueness give smooth branches throughout the box. Each orbit has only one downward hit per turn, so the disjoint intervals give different orbits.

As a further consequence, the result also holds for any positive rescaling of units. For $x=cX,\ y=dY,\ t=eT$ with $c,d,e>0$, the parameters in $(X,Y,T)$ are $(er,K/c,ecdm,c^2a,cb,es,cH/d)$ in the order $(r,K,m,a,b,s,H)$. Any system with these transformed parameters in the certified box inherits the same five orbits up to that change of units.
