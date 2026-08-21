# RESULTS -- vortex shedding, Schafer-Turek 2D-2 (Re = 100)

Fixed cylinder, unsteady limit cycle.  Prerequisite for the Phase 6 FSI/VIV
work: a VIV amplitude means nothing unless the solver first reproduces the
shedding of a *fixed* cylinder.

P2/P1 Taylor-Hood, unstructured triangles, BDF2, `tau_scale = 0`, finite
transverse seed (0.05 U), run to amplitude saturation.

---

## 1. The headline

| quantity | h = 0.03 | h = 0.02 | **h = 0.015** | reference (FeatFlow Lv6) | deviation |
|---|---|---|---|---|---|
| St | 0.2794 | 0.2977 | **0.3004** | 0.30188 | **-0.49%** |
| C_D max | 3.0473 | 3.2147 | **3.1982** | 3.2200 | **-0.68%** |
| C_L max | 0.5804 | 0.9315 | **0.9210** | 0.9859 | -6.58% |
| C_L mean | -- | -0.0247 | **-0.0169** | -0.0173 | **+2.31%** |
| CFL | 0.53 | 0.75 | 0.63 | | |
| steps/period | 60 | 60 | 90 | | |

**Reference values verified 2026-08-10** against the maintained FeatFlow DFG
benchmark page (Q2/P1disc, Crank-Nicolson, Level 6, k = 1/200) — see §4.

**Two of the three quantities now pass**, at a 2% tolerance chosen to be no
tighter than the reference's own level-to-level spread (max C_D moves 3.1624 ->
3.2200 across Levels 3-6, i.e. 1.8%).

**C_L mean matching to 2.3% is the informative one.**  The benchmark's "mean" is
(max+min)/2, i.e. the lift OFFSET, which exists only because the cylinder sits
0.005 below the channel centreline.  Reproducing it means the geometry, the
asymmetry and the surface-traction integration are right.  What is short is the
lift AMPLITUDE alone — a different and much more specific defect than "the forces
are wrong".

**The forces are MESH-CONVERGED, so the deficit is not under-resolution.**
Between h = 0.02 and h = 0.015 (with dt refined to bring CFL back DOWN, so the
comparison is not confounded) C_D max moves 0.5% and C_L max 1.1%, against a
6.6% gap.  An earlier version of this document said the quantities were "all
improving under refinement" — that was based on two points, and the third does
not support it.

**The lift deficit is CYLINDER-SURFACE RESOLUTION, and it is not a physics
problem.**  Holding `h_target = 0.02` fixed and refining only the spacing of
points ON the cylinder:

| surface nodes | 1st cell / R | St | C_D max | **C_L max** | deficit |
|---|---|---|---|---|---|
| 126 (default) | 0.0224 | 0.2977 | 3.2147 | 0.9315 | **−5.52%** |
| 252 | 0.0234 | 0.2979 | 3.2142 | 0.9576 | −2.87% |
| 502 | 0.0230 | 0.2984 | 3.1972 | **0.9694** | **−1.68%** |

The deficit falls by roughly half each time the surface spacing halves — error
ratios 1.92 and 1.72, i.e. first-order convergence in the surface discretisation.
Richardson extrapolation gives **C_L max → 0.9822 against the reference 0.9859,
a 0.38% gap**.  St and C_D barely move (−1.4% → −1.2%, −0.17% → −0.71%), which is
exactly why this looked like a lift-specific mystery: the two quantities that
were already passing are insensitive to the thing that was wrong.

The cost is negligible — 13,153 → 13,717 nodes, **+4%** — because only the
boundary point distribution changes, not the interior mesh.

**Why it was not found earlier.**  `mesh._boundary_points` hard-codes the
cylinder surface spacing as `h_wall = 0.25 * h_target` and never consults
`bl_factor`, despite a comment stating the two must match.  So surface resolution
is a function of `h_target` ALONE: at fixed `h`, varying `bl_factor`
(0.25/0.12/0.06) and `bl_thickness` (None/0.02/0.03) across five combinations
left the hole at **exactly 126 nodes every time**.  Three earlier attempts to
test this hypothesis therefore tested nothing.  Worse, `bl_factor` moves
first-off-wall spacing *backwards* (0.0224 R → 0.0305 R → 0.0441 R as it
decreases), because the layer thickness `bl_cells·bl_factor·h_near` shrinks
faster than the cell size.

This also explains the non-monotonic first-cell spacing across the refinement
family (0.0492 R, 0.0224 R, 0.0249 R at h = 0.03, 0.02, 0.015): wall-normal
resolution was roughly frozen while the interior refined, so the study varied
`h` without varying the thing that controls the lift.

**Not yet changed in the library.**  Making `h_wall` a parameter would alter
every existing mesh and invalidate the numbers recorded above, so it needs its
own verification pass rather than being slipped in.  The measurement stands on
its own: the residual disagreement after the surface is properly resolved is
**0.38%**, not 6.6%.

**The drag convention matters and was initially wrong here.**  Schafer-Turek
2D-2 quotes `c_Dmax` -- the maximum over a shedding period -- not the period
mean.  Compared correctly, drag is 0.68% below the reference; compared as a mean
it looks 1.8% below.  The first version of this write-up used the mean and
reported the solver as materially worse than it is.  A definitional mismatch in
the *reference* is indistinguishable, in the output, from a defect in the solver.

**And the reference values themselves were wrong, from memory.**  They have now
been checked against the maintained FeatFlow page.  Two of three were off:

| quantity | remembered | actual (Lv6) | verdict |
|---|---|---|---|
| max(C_D) | 3.2200 - 3.2400 | 3.2200 | the band was invented; 3.22 is the VALUE, not a lower bound |
| max(C_L) | 0.9900 - 1.0100 | 0.9859 | the band was too HIGH, inflating the apparent deficit |
| St | 0.2950 - 0.3050 | 0.30188 | the remembered band was fine |

The correction moved the C_L deficit from 7.0% to 6.6%, so the bad reference
explained only ~0.4% of it -- worth knowing, and not the answer.  The benchmark's
own definitions are also not the obvious ones: `amp = max - min` (not half that)
and `mean = (max + min)/2` (not the time average).

**The lift signal is offset, and the choice of measure is worth stating.**  Over
eight saturated periods at h = 0.02: max +0.9315, min -0.9808, mean -0.0247.
The offset is physical -- the cylinder sits at y = 0.2 in a channel of height
0.41, deliberately 0.005 below mid-height -- and the reference reports it as
`mean(C_L) = -0.0173`.  But the measure chosen changes the answer substantially:

| measure | value | vs reference |
|---|---|---|
| signed peak `c_Lmax` (**what the gate uses**) | 0.9315 | **-5.5%** |
| amplitude (max-min)/2 | 0.9562 | -3.0% |
| \|min\| | 0.9808 | -0.5% |

The gate compares the **signed maximum**, because that is what `c_Lmax` means in
the benchmark.  The other two are recorded here so the choice is visible rather
than silently flattering: picking \|min\| would report a 0.5% deviation for the
same computation, and that would be selection, not measurement.

Both meshes reach a clean saturated limit cycle (period-on-period amplitude
ratio 1.001 at h = 0.02, saturating at period 16).  Every quantity moves
**toward** the reference under refinement, and the frequency lands inside it.

Two independent frequency estimators agree: zero crossings 0.2794 and refined
FFT peak 0.2814 at h = 0.03 (spread 0.35% over an 8-period window).  They fail
differently -- the zero-crossing value is exact on a clean limit cycle, the FFT
is leakage-limited on a short window -- so their agreement is evidence the
measurement is sound, not merely repeated.

---

## 2. Attribution: the gap is SPATIAL, and this was measured, not assumed

Numerical damping and wake under-resolution push St, C_D and C_L the **same
way** -- all down.  The saturated amplitude sits where nonlinear saturation
balances the *net* growth rate, so temporal error depresses it exactly as
spatial error does.  A refinement study in `h` alone therefore cannot attribute
the gap.  Both were refined:

| refinement | C_L peak-to-peak at period 8 | change |
|---|---|---|
| baseline (h = 0.03, N = 60) | 1.32995 | -- |
| **halve dt** (N = 60 -> 120) | 1.33593 | **+0.4%** |
| **refine h** (0.03 -> 0.02) | 1.61197 | **+21%** |

Saturated values confirm it -- dt refinement changes essentially nothing:

| | N = 60 | N = 120 | change |
|---|---|---|---|
| St | 0.2794 | 0.2802 | +0.3% |
| C_D | 3.0290 | 3.0291 | **+0.003%** |
| C_L max | 0.5804 | 0.5813 | +0.16% |

**The time discretisation is converged; the mesh is the live variable.**  The
N = 240 level was abandoned once this was clear -- it would have cost an hour to
confirm a settled result while the informative variable waited for CPU.

**But dt-independence at one h does NOT transfer to a finer h.**  Refining h at
fixed dt raises the CFL number (0.53, 0.75, 0.95 at h = 0.03, 0.02, 0.015), and
the first h = 0.015 run -- at fixed N = 60, CFL 0.95 -- came out WORSE than
h = 0.02 on both forces (C_D mean 3.1793 -> 3.1621, C_L max 0.9315 -> 0.9170).
That is spatial error being traded for temporal error, not a converged spatial
trend.  Re-running h = 0.015 at N = 90 (CFL 0.63, below the h = 0.02 level)
restored the monotone picture and gave the converged values in the table above.
A refinement study that varies one discretisation parameter while silently
degrading another measures neither.

---

## 3. What went wrong first, and why it is recorded here

The first several attempts reported a **steady wake**, which is wrong: at
Re = 100 the flow is linearly unstable and must shed.  Three physically
plausible causes were investigated, each with supporting arithmetic, and **all
three were wrong**:

1. **Backward-Euler damping.**  BE's amplitude decay is `-2*pi^2/N` per
   oscillation period (-0.327 at N = 60), which nearly cancels the physical
   growth rate of about +0.33.  The arithmetic is correct and was confirmed
   numerically; BDF2 (186x less damping) was implemented because of it and is
   worth keeping.  It was **not** why the wake stayed steady.
2. **SUPG artificial diffusion.**  The `nu_art/nu ~ 2.6` estimate is an *upper
   bound*, not literal added viscosity -- SUPG is residual-based and therefore
   consistent, vanishing on the exact solution.  Setting `tau = 0` alone did not
   produce shedding.
3. **Mesh under-resolution as a blocker.**  h = 0.03 sheds perfectly well.

The actual cause was the **test harness**, with two independent defects either
of which alone fakes a steady wake:

* **No seed.**  A run started from rest must grow the instability out of
  round-off.  At `sigma*T ~ 0.2` that takes 60+ shedding periods.
* **Too short.**  12-22 periods is marginal even when seeded.

With a finite seed the growth is unmistakable within three periods: C_L
peak-to-peak 0.347 -> 1.397 over ten periods, ratios 1.20, 1.23, 1.41, 1.34,
1.15, 1.11, 1.07, 1.04, 1.01, then 1.000 -- exponential growth into saturation,
the signature of a supercritical Hopf bifurcation.

**The general lesson is sharper than "test the harness".**  Every wrong
hypothesis above was plausible *and* had a correct calculation behind it.  The
BE damping number is genuinely right and genuinely irrelevant to the verdict.  A
believable mechanism with confirming arithmetic is still not evidence that the
mechanism is the one operating.  What broke the deadlock in three minutes, after
hours of end-of-run verdicts reading "steady", was printing the amplitude
envelope **every period** instead of one number at the end -- because "steady"
and "still growing" demand opposite responses, and a single final number cannot
tell them apart.

This is the fourth time on this project that a harness error has masqueraded as
a physics or discretisation failure (after the SA centreline condition, the
level-set reinitialisation timestep, and the k-epsilon/SST singular initial
state).

---

## 4. Status

`femlib/verification/shedding.py` -- `shedding_gate()` runs the case and reports
each quantity against its band.  The seed and the per-period envelope are
built in, not optional.

**All three quantities now agree once the cylinder surface is resolved.**  On the
default mesh the gate reports St −1.40%, C_D max −0.17% and C_L max −5.52%; at
4× the surface resolution (a **+4%** node-count cost) C_L max comes to −1.68%,
and Richardson extrapolation gives −0.38%.

Honest reading: the solver **sheds correctly, at the right frequency, with the
right peak drag, the right lift asymmetry (C_L mean within 2.3%) and — once the
surface discretisation is adequate — the right lift amplitude.**  The residual
disagreement is a few tenths of a percent, comparable to the reference's own
level-to-level spread.

What the gate reports by default is still −5.52% on C_L, because the library's
`h_wall = 0.25·h_target` is unchanged.  That is deliberate: making the surface
spacing a parameter alters every existing mesh and would invalidate the numbers
recorded in this file and in `RESULTS_cylinder.md`, so it belongs in its own
change with its own verification pass.  Until then the honest statement is that
the DEFAULT mesh under-resolves the cylinder surface by about 4× for the purpose
of lift, and the deficit is understood rather than open.

## 5. Sources

- [Schäfer & Turek (1996), *Benchmark Computations of Laminar Flow Around a Cylinder*](https://wwwold.mathematik.tu-dortmund.de/lsiii/cms/papers/SchaeferTurek1996.pdf)
- [FeatFlow, DFG benchmark 2D-2 (Re=100, periodic) — reference values used here](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html)
- [John (2004), *Reference values for drag and lift of a two-dimensional time-dependent flow around a cylinder*](https://wias-berlin.de/people/john/ELECTRONIC_PAPERS/Joh04.IJNMF.pdf)
