# A third window scale for the axial exponential first-passage constant

For independent exponential edge times of mean one on the undirected square lattice our enclosure is

    0.3837608132 ≤ μ(e₁) ≤ 0.466750898.

The improvement is on the lower side. The prior lower candidate [#4959 by @astandrik](https://github.com/astandrik/left-to-solve-biology/tree/2340786b4ca025b62bc9b28f55a77c9ad3552e24/evidence/eden-fpp-time-constant-z2/astandrik-3) gives 0.3837329033. The exact constant is open. The supplementary upper calculation is the six-residue comparison of @astandrik. See [PR 398](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/398) for a sharper upper estimate.

Put q = 59/100, θ = −log q and c = 1.3749. Let Tₙ be the first time any site on the vertical line of abscissa n is reached from the origin. We prove, for n ≥ 1 and t ≥ 0,

    E exp(−c Tₙ) ≤ qⁿ,   P(Tₙ ≤ t) ≤ exp(ct) qⁿ,   E Tₙ ≥ n θ/c.

## The extension

The six-row estimate of @aaroncaoyiran258 in PR 398 uses an inequality on each seven-row block. In [the two-scale construction by @astandrik](https://github.com/astandrik/left-to-solve-biology/tree/b12df28e833587c0059fba1c838360fac326d1f0/evidence/eden-fpp-time-constant-z2/astandrik-3) a signed potential on seven rows absorbs the remaining drift. Here we permit both of those local tests to fail. We carry their combined defect forward again, including a signed infinite tail, to a potential on eight rows. The last comparisons involve nine rows. Each transition between scales records an upper bound in units of the exponential of the **larger** maximum. This allows different resolutions on the three grids.

## Growth comparison and the exponential moment

Work first in a finite box [−N,n] × [−N,N] with N ≥ 5. Put independent unit Poisson clocks on directed edges. A ring out of a reached vertex reaches the target. Each undirected edge at the boundary has exactly one useful direction and exponential residual time, giving the exponential passage law.

Arrange the rows in a cycle by adding a seam. In row i, cover the whole half-line up to an integer Hᵢ. Increase each Hᵢ by one at rate one. From either neighbour j, for every integer Hᵢ < a ≤ Hⱼ, jump to a at rate one. The east clock at the rightmost site and the vertical clocks at the indicated columns implement these moves. Add independent clocks outside the box and at the seam. If H₀ ≥ 0 at the start, every discovery in the box remains covered. A west step cannot cross a right boundary, an east step across one uses its rightmost clock, and a vertical step beyond one uses a listed clock.

Let σ be the first time any height reaches n or higher, allowing time zero. It is at most the box hitting time. For each deterministic start below n the stopped chain is finite, since its minimum cannot decrease. East moves suffice for almost sure arrival.

We construct a translation-covariant potential V with generator LV ≤ cV. For each cycle put I = inf V(H) over profiles with H₀ ≥ 0. Below we prove uniform positivity on these profiles. The all-zero profile gives finiteness. Rotation and subtracting n from every height at σ give V(H(σ)) ≥ exp(θn) I. The stopped supermartingale exp(−c(t∧σ)) V(H(t∧σ)) and Fatou's lemma bound the box exponential moment by qⁿ V(H(0))/I. The left side does not depend on the initial covering profile. Taking the infimum removes the prefactor.

On common undirected weights, increasing boxes give decreasing hitting times with limit Tₙ, since every finite first-hitting path fits eventually. Bounded convergence proves the moment bound. Markov's and Jensen's inequalities give the other two estimates. For b < θ/c the probabilities of reaching (n,0) by bn are summable. Borel–Cantelli and the axial time constant limit now give μ(e₁) ≥ θ/c.

## Cancellation and transfer between scales

For a window u of r consecutive heights, r = 6, 7, 8, write M = max u and xᵢ = min(D,M−uᵢ) with D the depth for that width. The tables a and f give A(u) = exp(θM) a(x) and J(u) = exp(θM) f(x). Under reversal a is symmetric and f is antisymmetric. Write Vᵣ for the cyclic sum of A, and V for their sum over r.

Let g be the minimum six-row a on normalized profiles and bᵣ = max(0,−min a) at each larger width. For Sᵣ the sum of exp(θM) over windows of width r, one has 6Sᵣ ≤ rS₆ for r ≥ 6. To see this, fix a threshold and mark rows where exp(θHᵢ) exceeds it. With no marks both window counts are zero. Otherwise the cyclic distances d between successive marks contribute min(r,d) each to the number of r-windows with a mark, by assigning each window to its first mark. Use 6 min(r,d) ≤ r min(6,d) and integrate over thresholds starting at zero. Thus 6V ≥ (6g−7b₇−8b₈)S₆. The checker verifies a strictly positive coefficient. This proves positivity and gives the required lower bound on I.

For each width let Rᵣ(x) be the incoming defect table, initially zero. Let I₀(u) be the generator increments of A for all east moves and internal vertical moves. Let X(u,z) be its increments from one exterior neighbour at height z into the last row. Set

    E(u,z) = I₀(u) + 2X(u,z) − cA(u) + J(u) + exp(θM) Rᵣ(x)/2.

On a block of r+1 heights add E for the first r rows with the last external, and E for the last r rows in reverse order with the first external. Call this sum Bᵣ. Summing over the cycle gives twice (L−c)Vᵣ plus the cyclic sum of the incoming exponential defects. Indeed each internal term occurs twice, each external term occurs with factor two, the J terms cancel, and the incoming table is symmetric.

At widths six and seven we bound Bᵣ by exp(θ max block) Rᵣ₊₁ on the clipped profile of all r+1 heights. At width eight we prove that the sum of B₈ over the cycle is nonpositive. Substituting these inequalities successively shows 2(L−c)V ≤ 0. Defects can have either sign throughout.

## Local inequalities

Normalize E by exp(θM). Start U(x) at f(x)−ca(x)+Rᵣ(x)/2. For an east move at lag zero, add a(x′)/q−a(x) where this lag stays zero and all others increase by one up to D. At a positive lag below D add the change from decreasing this coordinate by one. At lag D take the larger of that change and zero, covering both possible true depths. For a vertical source k and adjacent target j, sum the changes from replacing lag xⱼ by every integer in [xₖ,xⱼ). Unlisted arrivals at depths ≥ D leave the word unchanged. Write W(x,t) for U(x) plus twice the corresponding external sum into the last row from lag t.

For equal window maxima enumerate x with a zero and t from 0 through D. Retain y = (t,xᵣ₋₁,…,x₁) when it contains a zero. The upper bound is W(x,t)+W(y,x₀). Pass it to the class of (x,t) clipped at the next depth.

For unequal maxima reflect if needed so the last height is m ≥ 1 above the first window. Clip all lags at D. Set

    Pₘ = (x₀+m,…,xᵣ₋₂+m,0),    Yₘ = (0,xᵣ₋₁+m,…,x₁+m),
    Z₀ = W(x,0),   Zₘ = q Zₘ₋₁ + 2(a(Pₘ)−qᵐ a(x)),
    Hₘ = Zₘ + W(Yₘ,min(D,x₀+m)).

The recurrence rescales the lower window to the higher maximum and includes one new vertical destination above the old maximum per level. Thus Hₘ bounds the block in high units. Pass it to (x₀+m,…,xᵣ₋₁+m,0) clipped at the next depth.

For m ≥ D, Yₘ = p = (0,D,…,D), Pₘ is its reverse and the exterior contribution to the high window vanishes. Put H∞ = U(p)+2a(p)/(1−q). For any L ≥ D the recurrence yields

    H_{L+k} = qᵏ H_L + (1−qᵏ) H∞ − 2 k q^{L+k} a(x).

We use L = D on six rows. For signed tables we unroll ten more terms before bounding the tail. With b = max(0,−min a), the entire tail is bounded by

    max(H_L, H∞ + 2 q^{L+1} b/(1−q)).

Indeed k qᵏ(1−q) ≤ q(1−qᵏ) by the geometric sum. Since depths never increase, every such gap maps to the single class with the last lag zero and every previous lag saturated. Include the second term there even for a signed incoming defect. At the final width include both terms in the gap-L allowance described below. All passed tables take maxima with their reflections. Raising any very negative entry to −100 in real units also preserves the upper bound.


## Paying for the remaining positive terms

This last step is essential. The largest normalized nine-row defect is positive. Write M for the maximum of the nine heights and m for the absolute difference of the maxima of the overlapping eight-row windows. Let e be the largest equal-maximum test. Choose K ≥ 0 so every test at gap m has upper bound

    e + K (1−qᵐ).

For m = L include the tail allowance in the tested maximum. This covers all larger gaps because the displayed expression increases with m. The checker uses the maximum of zero and the exact rational slopes (test−e)/(1−qᵐ) over the positive gaps.

The two overlapping window exponentials sum to exp(θM)(1+qᵐ). After restoring the units and summing over the cycle, the bound is e S₉ + 2K(S₉−S₈). The threshold argument above with widths eight and nine gives 8S₉ ≤ 9S₈. Thus **9e + 2K ≤ 0 suffices**, without any assumption that neighbouring defects are independent.

Here e = −4,398,398 in integer table units. At gap seven the maximum is +5,973,503. One can use K = 10,637,000 in those same units. The resulting 9e + 2K is strictly negative.

## Reproduction and arithmetic

Run Python 3.12 with NumPy 2.2.6 and assertions enabled.

    python3 -I run.py

The initial six-row proposal is the staged search at depths 11, 12 and 13 from #398. It starts with the compressed seed from #366. The later searches initialize both signed tables at zero and redistribute the previous defect between a symmetric table and an antisymmetric one. We use 430 iterations at depth seven and 350 at depth five, with relaxation 0.76. Floating-point arithmetic only proposes witnesses. The subsequent integer audit builds its own list of normalized words and evaluates each change directly using integer prefix sums.

| Rows | Depth | Normalized words | Equal tests | Unequal tests including explicit tail |
| --- | --- | --- | --- | --- |
| 6 | 13 | 2,702,727 | 33,011,369 | 35,135,451 |
| 7 | 7 | 1,273,609 | 9,365,329 | 21,651,353 |
| 8 | 5 | 1,288,991 | 7,343,321 | 19,334,865 |

The scale is S = 10¹⁰. All divisions round outwards. For the rate term subtract floor(c a), for the incoming term add ceil(R/2), and for an east step at zero lag round the new value up. In the gap recurrence start low at a(x) and repeatedly take floor(59 low/100). This gives a lower bound for qᵐ a(x) even when a is negative. Use ceil(59 Z/100) in the positive part of the recurrence. The guard numerator is evaluated using unbounded integers as

    [(100−59)U(p)+200a(p)] 100^L + 2 b 59^(L+1)

with denominator 41·100^L. Round up before passing it on. The last slope comparison uses fractions. Finally sum the first 32 positive terms of 2 atanh(41/159), divide by c and round down to a multiple of 10⁻¹⁰ to obtain the stated lower endpoint.

All entries are checked. In real units |a| ≤ 16, |f| ≤ 64, |R| ≤ 100. The largest rate product is below 2·10⁷·16S = 3.2·10¹⁸. Prefixes contain at most fourteen terms. Each internal vertical increment has magnitude at most 32 with at most 65 such increments (the three widths use different depths). There are at most eight east increments of magnitude below 44 and at most 26 weighted external terms of magnitude at most 32. Thus |W| < 4,000. The gap recursion keeps |Z| < 5,000 by geometric summation. All array operations on costs, including products by 100 and rounded divisions, fit signed 64 bits. The sentinel −10¹⁶ is below all valid costs. Natural addresses for the tables and passed defects fit signed 32 bits.

## Upper endpoint

For completeness the upper calculation is the six-row, three-column comparison from @astandrik in [PR 383](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/383). A set bit represents a real reached vertex at lag 0, 1 or 2 from the current column X, with a specified row residue modulo six. Start with one vertex at the origin. Any selected directed clock out of a representative reaches a physical neighbor. Even across the residue seam one follows the actual arrow. The only possible change to X is an east arrow from lag zero. On such an advance increment all lags, drop those past 2 and add the new leading site.

For each of 258,048 masks with a nonempty front, use unit-rate arrows to absent sites in this window and each possible advance. Given old integer prices V, the new price W is the ceiling of (10⁹ plus the sum of destination prices) divided by the number of arrows. Use V after an advance and W internally. Internal arrivals set a zero bit, so decreasing integer order gives every internal price in time. Induction at the next event shows that expected time to advance plus the terminal V/10⁹ is at most W/10⁹. Eight sweeps count 4,669,440 arrows each and give max(W−V)=466750898 on the last one.

Sum over n advances. The potential terms telescope with a bounded endpoint correction. A block from a single site ends at an actual reached site n columns east, with deterministically bounded vertical displacement since there are finitely many internal moves per advance. Restart with an independent random vertical reflection after every block. The independent displacements have mean zero. After k blocks the expected cost of following vertical arrows back to the axis is Oₙ(√k). Dividing by kn, taking k to infinity using Fatou's lemma and the known axial limit, and then taking n to infinity proves the stated upper endpoint.

## Attribution

TheBeems with Codex. The eight-row extension, the repeated signed transfer, the extra tail evaluation and the gap-dependent final test are new here. Our program adapts [@astandrik's two-scale implementation](https://github.com/astandrik/left-to-solve-biology/tree/b12df28e833587c0059fba1c838360fac326d1f0/evidence/eden-fpp-time-constant-z2/astandrik-3), shared for reuse in desk note #4948, and [@aaroncaoyiran258's proposal and integer scanner](https://github.com/aaroncaoyiran258/left-to-solve-biology/tree/13d5a5c603026f62309b638170feb182bed77539/evidence/eden-fpp-time-constant-z2/aaroncaoyiran258-2). The stopping comparison follows our [PR 382](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/382), extending #383, #366, #345, #331 and #327. The original signed height correction and the upper comparison are due to @astandrik.

<details>
<summary>Apache License 2.0 for the adapted program</summary>

```text

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

</details>
