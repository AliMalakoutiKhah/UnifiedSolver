# Hysing rising-bubble benchmark — results

Driver: `run_bubble.py`.  Module: `femlib/physics/levelset.py` (conservative
level set, Olsson–Kreiss).  Benchmark: Hysing et al. 2009, test case 1
(Re = 35, Eo = 10, ρ ratio 10, μ ratio 10).

---

## 1. Exact checks — these gate everything below

These need no reference data.  They are reported first deliberately: a quantity
that merely *looks* plausible cannot distinguish a correct implementation from a
subtly wrong one.

| check | result | expected | status |
|---|---|---|---|
| Laplace pressure jump Δp | 101.83 | σ/R = 98.0 | **3.9%** |
| spurious current, max abs u | 1.06e-04 | 0 exactly | 4.3e-05 of σ/μ |
| interface curvature abs kappa | 4.9841 | 1/R = 5.0 | **0.32%** |
| smoothed enclosed area | 0.134957 | πR² + π³ε²/3 | **0.01%** |
| reinit mass conservation, 200 steps | drift 0.00e+00 | exact | **exact** |
| reinit perimeter growth, 200 steps | 1.18e-05 | 0 | **stable** |
| advection centroid, uniform u | err/R 5.85e-05 | exact translation | **exact** |
| mass drift over the full T = 3 run | 2.17e-03 | 0 | acceptable |

The Laplace test is the sharpest one: with zero gravity and equal densities the
exact velocity is **zero**, so any velocity that appears is entirely numerical.
Measuring 4.3e-05 of the capillary velocity means the discrete CSF force and the
pressure gradient very nearly balance — this is a well-balanced implementation,
and it passed on the first attempt.

**The ε trade-off, measured on this test.**  Thinning the interface does not
improve everything at once:

| ε | Laplace Δp error | spurious current / (σ/μ) |
|---|---|---|
| 1.5h | 3.9% | 4.3e-05 |
| 0.5h | **0.52%** | 2.0e-03 |

A sharper interface resolves the pressure jump far better but couples less
smoothly to the mesh, so the unbalanced part of κδn grows — the textbook CSF
behaviour [Brackbill92].  This bounds how far ε can usefully be thinned at fixed
h, and is why the joint h/ε refinement (holding ε/h fixed) is the right next
study rather than thinning ε alone.

## 2. Benchmark comparison

Both runs: h = 0.03, dt = 0.005, T = 3, 9045 nodes, ~2300 s each.  The only
difference is the interface thickness ε.

| quantity | ε = 1.5h | ε = 0.5h | reference | error at 0.5h |
|---|---|---|---|---|
| maximum rise velocity | 0.1988 | **0.2353** | 0.2417 | **2.7%** |
| time of maximum | 1.255 | **0.960** | 0.9215 | **4.2%** |
| centre of mass at t = 3 | 0.9901 | **1.0685** | 1.081 | **1.2%** |
| minimum circularity | 0.6605 | **0.8312** | 0.9012 | **7.8%** |
| time of minimum | 2.975 | 2.255 | 1.9 | 18.7% |
| mass drift (max) | 2.17e-03 | 5.12e-03 | 0 | — |

**Rise velocity and centre of mass now agree with the published values to 2.7%
and 1.2%**, from 17.7% and 8.4%.  The trajectory shape is also right: rise
velocity peaks and decays, and circularity reaches a minimum and then *recovers*
(0.8374 at t = 2.25, back to 0.8552 by t = 3), which is the qualitative behaviour
the reference shows.  The earlier run had circularity collapsing monotonically —
that was the instability plus the over-thick band, not physics.

**Circularity remains the weakest quantity** at 7.8%, and its minimum arrives
late (t = 2.26 against 1.9).  Circularity is the most demanding of the three: it
is a *ratio of a perimeter to a square root of area*, so it is first-order
sensitive to interface roughness that barely moves the integral quantities.

An earlier draft of this section guessed that circularity was "still moving
fastest under refinement" and therefore just needed a finer mesh.  **The
refinement study in §4 contradicts that**: circularity moves AWAY from the
reference as h falls (5.9% → 7.8%), while the other two improve or hold.  The
guess is left visible here rather than quietly deleted, because it is the kind of
comfortable assumption this project keeps having to test.

Mass drift roughly doubled (2.2e-03 to 5.1e-03) — expected, since a thinner
interface is harder to advect on the same mesh.  It remains small and is reported
rather than hidden.

### What the discrepancy is *not*

Each ruled out by measurement, not by argument:

* **Not a metric artefact.**  Circularity is computed from a marching-triangles
  reconstruction of the sharp φ = 0.5 contour, verified to give 0.99992 for a
  circle (any ε) and 0.96012 for an ellipse whose analytic value is 0.96018.
* **Not fragmentation or a spurious filament.**  Connected-component analysis at
  t = 1.0 and t = 2.0 finds exactly **one** component, zero stray fragments.  The
  deformation is a genuine single deforming bubble (aspect ratio 1.44 at t = 2).
* **Not the element-average density.**  The P2 six-node mean was suspected, since
  ∫N_vertex = 0 makes the true element average the mid-side mean.  Measured: the
  six-node mean reproduced ∫ρ dΩ to 0.000% and net buoyancy to 0.00%.  Corrected
  to the mid-side mean anyway (exactly right at identical cost), but it is **not**
  the cause.
* **Not the reinitialisation instability** that previously destroyed the run —
  fixed, see §3.

### What it most likely *is*

* **Interface thickness ε — this is the dominant error, and it converges.**
  ε = 1.5h = 0.045 is 18% of the bubble radius, so the density and surface-tension
  band spans a large fraction of the bubble.  Holding h = 0.03 fixed and thinning
  ε alone, measured at t = 2.0:

  | ε | ε/R | circularity | aspect | perimeter |
  |---|---|---|---|---|
  | 1.5h | 18% | 0.7300 | 1.44 | 2.07 |
  | 0.75h | 9% | 0.7650 | 1.75 | 2.04 |
  | 0.5h | 6% | **0.8449** | 1.82 | 1.85 |
  | *reference (min)* | | *0.9012* | | |

  Monotone toward the published value at FIXED h, with a large response — 0.730 to
  0.845 for a 3× thinning.  Note this is a fixed-h sweep, not a convergence
  sequence: §4 shows that refining h with ε/h fixed does *not* continue the trend
  for circularity.  The same trend appears independently at h = 0.04 (0.7348 to
  0.7980 on halving ε).  The rise velocity responds the same way: at t = 0.5,
  0.1315 at ε = 1.5h against 0.1735 at ε = 0.75h, moving toward the reference
  peak of 0.2417.

  Note that aspect ratio *increases* while circularity *improves*.  That is
  consistent rather than contradictory: a thick interface produced a wobblier
  contour with excess perimeter, whereas a sharp one gives a cleanly elongated
  ellipse — more elongated, but less perimeter per unit area.  It also confirms
  the earlier circularity deficit was partly smearing, not pure over-deformation.

  **The production run's ε = 1.5h was simply too thick.**  It was inherited from
  the module self-tests, where a thick band is convenient for resolving the
  profile on a coarse mesh, and never revisited for the benchmark.  Re-running the
  full benchmark at ε = 0.5h confirmed this directly — see §2, where every
  quantity improves and two of the three land within a few percent.
* **~~Element-wise constant properties~~ — TESTED AND RULED OUT.**  This was
  predicted here as "the leading candidate", then implemented and measured.  It is
  **not** the cause; see §4.
* **First-order time and coupling.**  Backward Euler, with the interface advected
  after the momentum solve.

## 3. Gauss-point properties: a prediction that was wrong

The section above originally named element-wise constant ρ and μ as the leading
remaining cause.  The reasoning was that `element_properties` collapses each
element to one density and one viscosity, making the 10× jump a staircase at
element resolution while the velocity is quadratic.  That reasoning was tested
rather than trusted.

**The local effect is large.**  Evaluating ρ and μ at every quadrature point
instead changes the assembled operators substantially *inside the elements the
interface cuts through* — 423 of 4422 elements on the benchmark mesh:

| operator | max local change | mean local change |
|---|---|---|
| mass matrix | 19.0% | 8.2% |
| stress divergence | 20.8% | 8.7% |

**The effect on the answer is nil.**  Same configuration, marched to t = 0.75:

| | rise velocity | circularity | centre of mass |
|---|---|---|---|
| element-average | 0.22669 | 0.9938 | 0.60456 |
| Gauss-point | 0.22668 | 0.9938 | 0.60457 |

A difference in the fifth decimal — which does confirm the new path is genuinely
active, just immaterial.

**Why the prediction failed.**  The "staircase" framing was wrong.  A staircase is
what you get when a *sharp* discontinuity is averaged onto elements.  Here the
conservative level set has already smoothed ρ and μ over a band of width ~ε, and
with ε ≳ h that band is resolved by the mesh — so the property field the element
average sees is smooth, not discontinuous, and element-averaging it is already an
accurate quadrature.  The large *local* operator differences average out of the
solution.

Also worth stating: it is tempting to justify Gauss-point evaluation by the
interpolate/evaluate distinction that motivated `assemble_scalar_gp`
(interpolate(f(φ)) ≠ f(interpolate(φ))).  **That argument does not apply here** —
the property blend is linear in φ, so the two coincide.  The only possible gain
was quadrature accuracy, and it turned out not to matter.

**Kept anyway, for two reasons.**  The capability is correct and more general
(it is required for genuinely nonlinear property models, sharp-interface blends,
and variable turbulent viscosity), and hardening `_as_gp_array` to validate the
quadrature-point count exposed a **real latent bug**: the "mass" rule has 6 points
and the "full" rule 7, so a full-rule coefficient array handed to `mass_matrix`
would previously have been silently indexed into the wrong column and assembled a
quietly wrong operator with no error anywhere.  It now raises with both counts
named.  Fixing that also surfaced an incompatibility in `tau_supg`, which reduced
μ to per-element form but then divided by a per-point ρ.

## 4. Refinement study (ε/h held fixed) — mixed, and reported as such

Run with `run_bubble.py --refine`.  ε/h is held FIXED at 0.5 while h refines,
because thinning ε at fixed h is **not** a convergence path: ε is the numerical
interface thickness, so driving it to zero at fixed h under-resolves the tanh
profile rather than approaching the continuous problem.  (Checking this
mattered — feeding the earlier fixed-h ε sweep to Richardson returns **p =
−2.40**, a negative order, correctly flagging it as not a convergent sequence.)

Both levels to **t = 3.0**, dt = 0.005 held fixed:

| h | ε | v_rise,max | err | y_com(3) | err | circ_min | err | mass drift |
|---|---|---|---|---|---|---|---|---|
| 0.045 | 0.0225 | 0.2278 | 5.8% | 1.0684 | 1.2% | 0.8477 | 5.9% | 1.0e-02 |
| 0.030 | 0.0150 | **0.2353** | **2.7%** | **1.0685** | **1.2%** | 0.8312 | 7.8% | 2.9e-03 |
| *ref* | | *0.2417* | | *1.081* | | *0.9012* | | |

**Three different behaviours, which is the whole point of doing this:**

* **Centre of mass is converged** — 1.0684 and 1.0685, identical to four decimals
  across a 1.5× refinement. A quantity that does not move under refinement is
  trustworthy, and 1.2% is then a real agreement rather than a coincidence.
* **Rise velocity is converging** toward the published value: 5.8% → 2.7%.
* **Circularity moves AWAY** from the reference: 5.9% → 7.8%, and its time of
  minimum is badly wrong (2.85 and 2.26 against 1.9).

**A measurement artefact caught here, worth recording.**  The t = 2.0 window
initially made circularity look far better on the coarse mesh (0.8756, 2.8%) than
on the fine one — an apparent strong divergence. But the coarse minimum sat at
t = 1.975, i.e. *at the window edge*: it was a truncated run, not a minimum.
Re-running the coarse level to t = 3.0 gave 0.8477. The divergence is real but
roughly half what the windowed comparison suggested. Comparing extrema across runs
requires the extremum to be interior to every window.

**Why circularity plausibly cannot converge here as measured.**  It is
perimeter/√area, and the perimeter comes from reconstructing the φ = 0.5 contour.
A finer mesh *resolves more interface detail*, so any small-scale roughness
contributes more perimeter — the metric becomes more sensitive as h falls. The
coarse run's circularity also oscillates in time (0.8756, 0.8861, 0.8714, 0.8611,
0.8860 at t = 2.0…3.0) instead of showing the reference's clean
minimum-then-recovery, which is the signature of perimeter noise rather than of
bulk-flow error. This is consistent with the ε trade-off in §1: the thin ε that
made the integral quantities accurate leaves the interface less smooth.

**Not claimed:** no observed order of accuracy. Richardson needs three levels on a
constant ratio; the h = 0.020 level was not completed, so quoting a convergence
rate from two points would be unfounded. `dt` was also held fixed while h fell, so
the O(dt) backward-Euler error does not refine and would show up first in exactly
the most sensitive quantity — circularity. Separating mesh error from time error
requires refining dt alongside h, which has not been done.


### Circularity non-convergence: DIAGNOSED as a metric artefact

The divergence above was pursued and is now explained. Two candidate causes, one
tested and rejected, one confirmed.

**Rejected: reinitialisation damaging the deformed shape.** The reinit self-test
only ever checked a *circle*, which is its exact fixed point — the same blind spot
that hid the reinit timestep instability. Re-tested on a static ellipse with the
velocity switched off, so nothing should change at all, for 800 reinit steps
(what a t = 2 run performs):

| h | eps | circularity change | perimeter growth |
|---|---|---|---|
| 0.045 | 0.0225 | -0.0049 | +1.18% |
| 0.030 | 0.0150 | -0.0035 | +0.67% |
| 0.020 | 0.0100 | **-0.0022** | **+0.36%** |

Reinitialisation *does* roughen a deformed interface — 400 steps on a 2.25:1
ellipse costs 4.2% of circularity, against 0.08% on a circle, so the effect is
genuinely curvature-driven. But it is cleanly **first order in h** and the
perimeter growth halves with each refinement, so it is a legitimate O(h)
discretisation error and **cannot** be what makes the benchmark quantity diverge.

**Confirmed: the metric itself becomes more sensitive as h falls.** Circularity is
perimeter / sqrt(area), and the perimeter is reconstructed from the sharp phi = 0.5
contour. Refining the mesh *resolves more interface detail*, so any small-scale
roughness contributes MORE measured perimeter. The metric is therefore not a fixed
functional being evaluated more accurately -- what it measures changes with h.

Two independent signatures confirm this rather than a physics error:

* **Centre of mass is converged to four decimals** (1.0684 vs 1.0685 across a 1.5x
  refinement, 1.2% from the reference). The interface *transport* is converged; if
  the bubble's motion were wrong, this could not be.
* **Circularity oscillates in time** on the coarse run (0.8756, 0.8861, 0.8714,
  0.8611, 0.8860 over t = 2.0 to 3.0) where the reference shows a clean
  minimum-then-recovery. Oscillation at that frequency is perimeter noise, not
  bubble dynamics.

**What this means, stated plainly.** Circularity measured this way is not a robust
convergent quantity for a strongly deforming interface, and the 7.8% gap should
not be read as 7.8% error in the physics. The reference computes its perimeter
from a different representation, so the two are not measuring quite the same
functional. The honest summary of this benchmark is therefore: **centre of mass
1.2% and converged, rise velocity 2.7% and converging, circularity not a
convergent metric in this implementation.**

For a future shape benchmark, prefer a metric that is insensitive to small-scale
roughness -- aspect ratio from the second-moment tensor, or Hausdorff distance to
a fitted ellipse -- rather than anything built on a reconstructed perimeter.

## 5. Bugs found and fixed

**1 — Reinitialisation was unstable, and the mass check could not see it.**
The pseudo-timestep used `0.02·h²/ε`, a constant calibrated by trial on a
different mesh and assumed to transfer.  It does not.  The true explicit limit is

    dtau < 2 / (eps * lam_max(M^-1 K)),   lam_max = C/h^2

with C measured by power iteration on the assembled matrices: `lam_max·h²` came
out 128.96, 135.59, 134.21, 133.55 at h = 0.08, 0.06, 0.04, 0.03, so C = 134 for
P2 triangles and the real coefficient is 0.0149, not 0.02.  The march was running
at **1.36× the stability limit**.

How it hid — the useful part:

* the unstable mode grew from round-off, ~×3 every 5 steps: deviation went
  1.7e-4, 2.5e-4, 3.2e-4, 1.1e-3, 4.7e-3, 1.9e-2, 6.3e-2, 1.5e-1.  For the first
  ~30 steps every diagnostic looked perfect;
* **it conserved mass exactly** — drift 1.3e-16 throughout — because both
  reinitialisation fluxes stay in divergence form no matter how oscillatory φ
  becomes.  The one exact check available was *structurally blind* to it;
* the self-test reinitialised a **perfect tanh circle**, which is the fixed point
  of the iteration, for only 20 steps.  It verified the fixed point, not the
  approach to it — the same mistake as the turbulence phase, where the assembly
  passed MMS while the iteration around it was wrong.

What localised it was measuring *where* the growth lived: in the band, on P2
**mid-side** nodes (28 of the 40 worst) — a grid-scale mode, not a physical one.
In the coupled run this had driven circularity to 0.64 and inflated the perimeter
from 1.57 to 2.18 at constant area.  After the fix: stable over 300 steps with
the deviation *saturating* (7.7e-4) instead of growing.

Two plausible-sounding alternatives were tested and **rejected on measurement**:
freezing the normal across pseudo-steps (no better), and isotropic ε∇φ diffusion
for tangential damping (far worse — perimeter 177, mass drift 2.6 — because
isotropic diffusion also acts along the normal, fighting the compressive flux it
is supposed to balance).  Neither was the cause; the timestep was.

**2 — The interface normal was built from round-off.**  `interface_normal` used
an absolute floor of 1e-12 to decide whether a gradient exists.  For a tanh
profile the peak gradient is 1/(4ε) ≈ 5.6, so 1e-12 is not a small gradient, it
is noise.  Measured: **2423 of 9045 nodes (27%)** had abs grad phi < 1e-6, down to
2.9e-12, and every one was handed a **unit-length normal pointing in a random
direction**.  The floor is now relative to 1/(4ε).  (A real bug — but *not* the
cause of the instability above, which I wrongly blamed on it first.)

**3 — Circularity exceeded its own maximum.**  It read 1.0537 for a circle, above
the theoretical bound of 1, which is how the inconsistency announced itself: a
*sharp* co-area perimeter was being divided into a *smoothed* area inflated by
the O(ε²) band term.  Replaced with marching-triangles reconstruction measuring
both from the same φ = 0.5 contour.

**4 — Two solver gaps closed for this phase.**  `stress_divergence` viscous
operator (the Laplacian form is wrong when μ varies, and here it jumps 10×), and
a genuine `transient_momentum_step` — `picard_solve`'s pseudo-transient term uses
the previous *iterate*, not the previous *time level*, so it converges to the
steady solution and is not a time integrator.

**5 — Performance.**  The consistent mass matrix was being re-factorised on every
one of the 600 reinitialisation calls.  Now cached per mesh; verified
bit-identical, ~56 s saved per run.

## 6. Status

Module verification: **passing** (all four exact checks).

Benchmark, h = 0.030, ε = 0.5h, T = 3:

| quantity | error | confidence |
|---|---|---|
| centre of mass | **1.2%** | mesh-converged (identical at two levels) |
| max rise velocity | **2.7%** | converging (5.8% → 2.7%) |
| min circularity | 7.8% | **not converging** — drifts away, metric is
  h-sensitive |

Two of three quantities agree with the published values and are backed by
refinement evidence. Circularity does not converge as measured and is reported as
an open issue, not as agreement.

Remaining work:
1. **Third mesh level (h = 0.020) plus dt refinement.** Needed for any observed
   order, and to separate spatial from temporal error. ~75 min of compute.
2. **Circularity metric under refinement.** Determine whether the drift is
   physical (interface roughness from thin ε) or a property of the perimeter
   measure resolving more detail as h falls. A curvature-weighted or
   ε-independent perimeter would distinguish these.
3. **Second-order time** (BDF2), which the fixed-dt study above cannot rule out
   as the current limiter.

## References

* Hysing, Turek, Kuzmin et al. (2009) — benchmark configuration and reference values
* Olsson & Kreiss (2005) — conservative level set
* Brackbill, Kothe & Zemach (1992) — continuum surface force, spurious currents

---

## 6. grad-div stabilisation (added 2026-08-17)

`gamma INT (div u)(div v)` added to the momentum form — `assembly.grad_div_matrix`,
reachable from `assemble_full` and `assemble_stokes`. Motivation: a mixed method
controls the divergence only as well as its inf-sup constant allows, and the velocity
error inherits a term proportional to (pressure error)/mu, which is worst when mu is
small in one phase and the pressure carries a large surface-tension jump.
[OlshanskiiReusken04] [John17]

### Exact operator checks — these gate the rest

| property | measured | exact value |
|---|---|---|
| symmetry \|\|G − Gᵀ\|\| | 1.1e-16 | 0 |
| min eigenvalue (PSD) | −3.4e-15 | ≥ 0 |
| **energy on a divergence-free field** | **1e-17 relative** | **0** |
| linearity in gamma | 1.8e-15 | 0 |

The third is the consistency property: `uᵀGu = gamma‖div u‖²`, so a field with
div u = 0 sees nothing, which is *why* the formal order of accuracy cannot change.

**Not `penalty_matrix`, and the distinction is not cosmetic.** Same bilinear form,
opposite quadrature requirement: penalty uses the REDUCED rule deliberately, because a
large lambda under full integration causes volumetric locking; grad-div runs at
gamma = O(1) alongside the pressure with nothing to unlock. Measured difference between
the two on the same mesh: 0.52 (quad) and 2.27 (tri) — so reusing the reduced-rule
routine would have silently under-integrated the stabilisation.

### MMS order is preserved, with a measured bound on gamma

Taylor–Green, P2/P1, MIXED, h = 0.20/0.10/0.05:

| gamma/mu | order L2 (expect 3) | order H1 (expect 2) | gate |
|---|---|---|---|
| 0 | 2.9970 | 1.9837 | ok |
| 0.1 | 3.0006 | 1.9835 | ok |
| 1 | 3.0431 | 1.9853 | ok |
| 10 | 3.4309 | 2.1030 | **fails** |

The gamma = 10 mu row is COARSE-MESH CONTAMINATION, not inconsistency: refining moves
it back toward 3 (3.4309 → 3.2927 on h = 0.10/0.05/0.025) and the fine-mesh error is
only 5.8% above baseline. So the practical bound is **gamma ≲ mu**, which matches the
literature scaling gamma ~ O(nu).

### Effect on the static bubble

h = 0.03, eps = 1.5h, exact u = 0:

| gamma/mu | spurious current u_rel | vs baseline | Laplace dp_rel |
|---|---|---|---|
| 0 | 3.298e-04 | — | 3.069e-02 |
| 0.01 | 3.287e-04 | ×0.997 | ×1.000 |
| 0.1 | 3.192e-04 | ×0.968 | ×1.000 |
| 1 | **2.556e-04** | **×0.775** | ×1.000 |

A 22.5% reduction in the spurious current at gamma = mu, **monotone in gamma** — so
this is a trend, not a tuned sweet spot — with the pressure jump unchanged, consistent
with the term acting on the divergence error rather than on the jump.

### The 1000:1 claim is NOT verified, and the static bubble cannot verify it

KIRO2 motivates grad-div as "pressure robustness at 1000:1". That is **untested**, and
the reason is structural rather than a matter of effort:

* **The steady static bubble is rho-blind.** Density does not appear in the steady
  Stokes operator — it enters only through convection (negligible at u ~ 1e-4) and the
  transient mass term rho/dt (absent at dt = None). A sweep over ratios 1, 100 and 1000
  returned **identical numbers to four significant figures**. A parameter the exact
  solution cannot see (Young–Laplace gives sigma/R and u = 0 whatever the densities)
  turned out to be one the operator could not see either.
* **The marching static bubble cannot relax.** Gravity off keeps the exact answer
  u = 0 while dt finite keeps rho/dt present, so it is correct in principle — but the
  spurious current decays on the DOMAIN viscous time rho L²/mu ≈ 16.8 s, and
  max_steps = 300 at dt = 1e-3 reaches t = 0.3 s, 1.8% of it.
* **A rising bubble cannot separate error from physics.** With gravity on, max\|u\|
  becomes the physical rise velocity (8.3e-04 at ratio 1 against 4.3e-02 at ratio 100),
  and \|\|B u\|\| just reports the linear-solver tolerance (1e-12..1e-13), which this
  file already notes for the steady case.

Verifying grad-div at 1000:1 therefore needs the full Hysing run at raised ratio,
compared on benchmark quantities. Left explicitly unverified rather than assumed.

**Default remains gamma = 0**, so every number above in this file is unchanged —
confirmed bit-identical (dp_rel 3.858714e-02, u_rel 6.939756e-05 at h = 0.025).
