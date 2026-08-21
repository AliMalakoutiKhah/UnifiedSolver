# UnifiedSolver — Roadmap

Every phase is gated on its verification passing before the next begins. That
ordering is the point: the older solvers in this project accumulated ~67,000
lines across ~20 near-duplicate files with zero quantitative verification of any
physics extension, and this structure exists to avoid repeating that.

---

## Done — Phases 0 and 1

| Module | Lines | Verified by |
|---|---|---|
| `references.py` | ~470 | 79 citations, 16 categories, duplicate-key guard |
| `config.py` | ~950 | 22 validity rules, self-demonstration |
| `elements.py` | ~760 | 5 element families × 4 properties; 8 quadrature rules against exact monomial integrals |
| `mesh.py` | ~1350 | area check per geometry × mesh × element; grading self-similarity |
| `assembly.py` | ~900 | 11 algebraic identities |
| `solver.py` | ~640 | benchmark agreement; two-method force cross-check |
| `verification/mms.py` | ~600 | L2 = 1.998, H1 = 1.003 |
| `run_cylinder.py` | ~430 | C_D within 1.6%, Δp within 1.1% |

**~6,100 lines.** Schäfer–Turek cylinder benchmark validated: C_D = 5.6790
against 5.5700–5.5900, Δp = 0.1159 against 0.1172–0.1176, two independent force
methods agreeing to 0.38%.

---

## Phase 1.5 — COMPLETE

All five items done. ~8,075 lines total; all modules verifying.

| Item | Outcome |
|---|---|
| **Wall-normal grading** | Partly done, and the original justification turned out to be **wrong**. It was queued to fix the 65% lift error and the 0.29 Richardson order; both were actually caused by the SUPG/PSPG stabilisation floor and the formulation choice, not by wall-normal resolution. What *was* needed and is done: making the boundary-layer thickness relative to element size rather than absolute, which restored mesh self-similarity (`Ne·h²` had been drifting 22%). Genuinely anisotropic grading is deferred to Phase 3, where y⁺ ≈ 1 makes it a real requirement. |
| **y⁺ diagnostic** | Done and verified to **2.8e-15** against analytic Poiseuille. Reports τ_w, u_τ, y₁, y⁺ per wall node plus a regime classification naming which turbulence models the mesh can support. Found a real bug: the first-off-wall search skipped mid-side nodes, so 63 of 126 P2 wall nodes returned NaN. |
| **Newton after Picard** | Done, verified by convergence **order**: with τ=0 (exact Jacobian) the empirical order is 2.02, 2.79, 1.99 — residual 5e-4 → 6e-13 in three Newton steps. With SUPG active it settles to ~1.0 exactly as predicted, since the SUPG derivative is omitted. That contrast is the evidence the Jacobian is right. |
| **MINI element** | Done. Static condensation was written and then **rejected**: the bubble must be a global unknown because the nonlinear iteration needs the full basis at the next iterate, and recovering a condensed bubble requires the matrix being assembled — circular. Verified on pressure quality, the discriminator that matters. |
| **GMRES+ILU** | Exercised and understood. **Tied with `spsolve`** at 29k DOF (0.51s vs 0.52s) because ILU fills to 10.6× and then needs only 3 iterations — nearly a direct solve wearing a Krylov hat. Default stays `spsolve`. |

### Benchmark, final

| Quantity | Computed | Reference | Deviation |
|---|---|---|---|
| C_D | 5.5802 | 5.5700–5.5900 | **0.00%** |
| C_L | 0.010192 | 0.0104–0.0110 | 1.89% |
| Δp | 0.1174 | 0.1172–0.1176 | **0.00%** |

Two independent force methods agree to 0.07%.

### The inf-sup condition, made visible

Measured on the cylinder at h = 0.014 — the clearest demonstration in the project so far:

| Pair | DOF | C_D | Δp | checkerboard |
|---|---|---|---|---|
| P1/P1 (unstable) | 18,666 | 5.6803 | 0.5948 | **1.145** |
| P1b/P1 MINI | 42,630 | 5.6121 | 0.1267 | **0.137** |
| P2/P1 Taylor-Hood | 55,074 | 5.5804 | 0.1184 | 0.042 |

The checkerboard indicator falls **8.4×** from P1/P1 to MINI. Note that P1/P1
still *converges* and still gives a plausible drag: inf-sup failure corrupts the
**pressure**, not the solve. That is precisely why it is easy to miss.

---

## Phase 2 — scalar transport  ✔ done

Heat, species, reaction and conjugate heat transfer are **one interface**: a
stabilised advection–diffusion–reaction equation differing only in diffusivity,
source term and coupling direction. Built once, instantiated four ways.

- energy equation; Boussinesq buoyancy back-coupling
- species transport with reaction; discontinuity capturing for sharp fronts
- conjugate heat transfer (solid subdomain, temperature continuity)
- Nusselt and Sherwood numbers

The SUPG τ must use the **scalar** diffusivity, not the momentum viscosity —
turbulent diffusivities can exceed the molecular value by orders of magnitude.

Verification: MMS extended with a manufactured scalar field alongside the
velocity; Nusselt against a published correlation.

---

## Phase 3 — turbulence: FROZEN-VELOCITY GATES COMPLETE, COUPLING IN PROGRESS

All closures pass a log-layer gate on a frozen analytic velocity, so any failure
there is the transport model's rather than the coupling's.

| model | recovered kappa | target | error | residual |
|---|---|---|---|---|
| Mixing length | 0.4049 | 0.41 | 1.2% | (algebraic) |
| Spalart-Allmaras | 0.4072 | 0.41 | **0.7%** | 1.5e-15 |
| k-epsilon | 0.4275 | **0.4327** | **1.2%** | 9.0e-14 |
| k-omega SST | 0.4084 | 0.41 | **0.4%** | 5.1e-10 |
| LES (Smagorinsky/WALE/Vreman) | operators verified | — | — | — |

The two-equation models converge in 4-5 Newton iterations at observed order
~2.1. Gates: `channel.closure_gate` and `channel.closure_gate_2eq`, now
registered as the `closure` gate -- **both had NO CALLER** until 2026-08-16, so
every number above came from a routine no suite ran.

**WHAT THE FROZEN GATE PRESCRIBES, which reframes these numbers.** The velocity
is frozen at the analytic law of the wall AND every node below y+ = 50 is handed
to the solver as Dirichlet data: measured, **1157 of 2509 nodes (46%)** at
ny_half = 48. The excluded band is the sublayer and buffer layer -- exactly where
omega ~ 1/y^2 and all of the stiffness lives.

So these kappa values say the transport models admit the log layer as an
equilibrium **on the easy half of the domain**. They do not say the closures can
be solved near the wall. The coupled driver prescribes only the wall itself
(~1% of nodes) and is a genuinely harder problem, not the same one with a worse
solver. The gate now prints that caveat on every run.

**These are FROZEN-VELOCITY numbers and were, for most of this project's life,
the only ones.** The coupled state as of 2026-08-15:

| model | coupled kappa | B | tau_w err | verdict |
|---|---|---|---|---|
| Mixing length | 0.4048 | 4.732 | 1.7e-04 | **PASSES** |
| Spalart-Allmaras | 0.3847 | 4.975 | 3.3e-02 | kappa and B in tolerance, does NOT converge |
| k-omega SST, log(omega)+Newton | 0.2630 | -2.84 | 6.6e-01 | turbulence SUSTAINED, Newton stalls |
| k-omega SST, segregated omega | 0.0192 | — | 7e-07 | **relaminarises** (`nu_t/nu = 0`) |
| k-epsilon | — | — | — | no coupled driver |

Three defects in the coupled path were found and fixed, and the third turned out
not to be a defect:

1. **`mu_t` was collapsed to one constant per element** by nearest-node lookup at
   the centroid — O(h) in a coefficient varying as `kappa*y` that multiplies the
   dominant term. Now evaluated at quadrature points, `(Ne, ngp)`.
2. **The viscous operator was the Laplacian form**, and `picard_solve` did not
   expose the flag at all. Measured on a variable-viscosity manufactured solution
   (`verification/operators.py`): stress-divergence converges at L2 order **3.04**,
   the Laplacian form at **-0.04** with the error *not falling* under a 4x
   refinement. Not an accuracy penalty — a consistent discretisation of a
   different equation. Every constant-mu MMS case in the suite is structurally
   blind to this, and `mms.py` now says so.
3. **The strain rate was recovered nodally then interpolated.** Expected to be a
   defect; it is not. The nodal path is **3.4x MORE accurate** on a smooth field
   because area-weighted recovery is superconvergent, and the Gauss-point path is
   17% *slower*. Its real property is exactness for a field the element space
   contains (1.3e-10 against 4.4e-3 below y+ = 10, where the nodal path smears the
   y+ = 11 branch kink). Kept as a switch (`s_mode`), not a fix.

**The correction to (2) made the channel worse, and that was the finding.**
`tau_w` went from 1.5e-5 to 43% off. There are TWO differences between the
operators: the volume term (only when mu varies) and the **boundary** term
(always). On a traction-free x-end the stress-divergence weak form imposes
`mu(dv/dx + du/dy) = 0`, i.e. **zero wall shear** — the largest term in the flow.
Measured against the exact parabola on constant-mu Poiseuille: Laplacian
**4e-14**, stress-divergence **6.5e-2 not converging**, 2.3x worse at the end
columns. Prescribing the ends drops it to 6.8e-14.

So the channel *configuration* was ill-posed for the correct operator. A
fully-developed channel is streamwise-**periodic** and has no traction-free end.

**Periodic boundary conditions** (`assembly.PeriodicConstraint`,
`periodic_pairs_x`, `periodic_scalar_x`) are now in, by master-slave DOF
identification. `T^T K T` is verified **exactly** against explicit row/column
accumulation; periodic Poiseuille is exact to 2.8e-14 for both operators. This
moved SA from **kappa = 0.0815 to 0.3847**, which was the project's largest open
failure.

Two things that were easy to get wrong there:
- **The residual must be reduced too.** At a slave dof the individual residual
  does not vanish; only the sum of slave and master rows does. At the converged
  periodic solution: reduced `T^T r` = 8.9e-14, unreduced `r` = **8.2e-01** — a
  factor of 9.3e12, and O(1) at the exact answer, so a convergence test on the
  unreduced residual could never terminate.
- **The scalar transport needs its own constraint**, since k/omega/nu_tilde live
  on `mesh.n_nodes` dofs. Otherwise the velocity closes on itself and the eddy
  viscosity does not.

**The old SUPG diagnosis was right about the location and wrong about the cause.**
It had localised the residual to the free x-boundary nodes and blamed the SUPG
source weighting, measured at ~50% of the Galerkin source mesh-independently.
That measurement was correct. The cure was not a better tau — it was that the
free face should not exist.

### The reported pressure is the MODIFIED pressure

The Boussinesq stress carries an isotropic part,
`-rho <u_i' u_j'> = 2 mu_t S_ij - (2/3) rho k delta_ij`, and the momentum assembly
omits the second term -- standard practice, but it means the unknown solved for is
`p_star = p + (2/3) rho k`, not `p`.

`rans.true_pressure` now does the subtraction, and is NOT applied automatically:
only the two-equation models have a k to subtract, and silently subtracting zero
for mixing length or SA would imply the isotropic part was represented there.

Gated on an exact property rather than a tolerance. For CONSTANT k the correction
is a uniform pressure shift and `INT_Gamma n ds = 0` over a closed body, so the
net force change must be exactly zero -- measured **1.0e-15**, which also checks
that the body's discrete normals close. For k peaked at the stagnation point the
change is **40% of the force**, so this is not cosmetic on a bluff body. The gate
asserts both directions, because a check that only verified the constant case
would be measuring nothing.

### Wilcox k-omega, and what it revealed about the limiter

`twoeq.KOmegaWilcox` is a SUBCLASS of `KOmegaSST` with `F1 == 1` and no
shear-stress limiter, so the two differ only in those two things and a difference
between runs is attributable. Verified by **reduction**, not only by constants:
identical to SST to `0.0e+00` where the limiter is inactive, and larger where it
engages (SST 6.2e-05 against Wilcox 1.0e+00). `TurbulenceModel.K_OMEGA` moves
from planned to implemented.

**THE CONTRAST IS THE FINDING.** Same driver, same mesh, same log(omega) form,
same periodic ends -- only the limiter differs:

| | SST (limiter present) | Wilcox (no limiter) |
|---|---|---|
| Newton residual | **stalls at 3.5**, 1 iteration | **3.4e-14 in 19**, then 3-5 |
| nu_t/nu max | 94.2 (alive) | **0.00** (k collapses) |
| kappa | 0.2630 | 0.0204 |
| tau_w error | 6.6e-01 | 2.3e-02 |

So the **shear-stress limiter is the Jacobian obstacle**: remove it and Newton
converges to round-off. This confirms a hypothesis that was only partially tested
earlier -- smoothing F1 and F2 changed nothing, but the limiter is a separate
`max(a1*omega, S*F2)`, and *smoothed is not absent*. `SMOOTH_FRAC = 1e-3` softens
the kink; it does not remove the near-degeneracy of differentiating across it when
many points sit on the switch.

**Neither model is a fix for the other** -- they fail in different places. SST
keeps turbulence alive and cannot converge; Wilcox converges and kills k (`d_k` =
2.94e+13 at outer 1, then oscillating with nu_t = 0 throughout). Wilcox
relaminarising is unsurprising in itself -- no limiter to cap production, no
k-epsilon branch outboard -- but the collapse is immediate, not a drift.

**The obvious fix was tried and REFUTED.** Freezing `nu_t` per outer iteration --
so the `max()` never enters the residual and cannot be differentiated -- does NOT
restore Newton: the inner residual still stalls after one iteration and then
*grows* (1.7 to 48 over 40 outer iterations) while nothing moves. So the limiter's
non-differentiability is necessary but not sufficient to explain the stall, and
Wilcox converging is not simply "because the limiter is gone" -- Wilcox
differentiates its own `nu_t = k/omega` perfectly well.

What remains, then, is not a smoothing question. The candidates are a genuinely
C^1 limiter blend (rather than a softened max), row equilibration on the two
equations -- the known limitation `newton_two_field` documents, since the psi
equation carries 99.9% of the residual norm -- or a continuation in Re_tau from a
converged low-Re state. None of these has been tested.

### BibTeX export with DOIs

`references.to_bibtex()` generates the .bib rather than maintaining one, for the
reason this project keeps rediscovering: a hand-kept file beside the module is a
second place for a citation to live. DOIs are a separate SPARSE map (11 recorded)
-- a DOI cannot be derived from a citation string, and adding a third tuple slot
would have meant touching all 121 entries to record that most are unknown.

Parsing prose is the risky part, so it is checked rather than trusted. The useful
check is the **year cross-check**: the key usually embeds the year (`Menter94`,
`Wilcox88`), giving an independent second source for the field most likely to be
mis-parsed. 118 of 121 entries cross-check.

Two real problems surfaced immediately, which is the argument for the check:

* **`Prandtl25` is 1925, not 2025.** A first draft mapped two-digit years 00-30
  to the 2000s, assuming the corpus began in 1925. It actually spans **1856-2019**,
  so that rule reported a false MISMATCH on a correctly-parsed entry. The fix is
  to check CONSISTENCY, not infer a century: the parsed year must simply end in
  the key's digits. That still catches a transposition or a mis-paired key without
  pretending to know which century a bare "25" means.
* **An orphan DOI** recorded against `OlssonKreiss05`, a key that does not exist
  (it is `Olsson05`). Same class as the citation-direction bug this module already
  guards -- a reference that resolves to nothing, in the other direction.

One entry is legitimately dateless (`NASA_TMR`, a standing web resource) and
exports as `@misc` with a URL. The exemption is narrow -- a URL and no year -- and
counted in the gate output, because a loose fallback would swallow a genuinely
malformed entry and emit a reference list that was confidently wrong.

Folded into the existing `references` gate rather than given its own, since it has
no independent subject matter. Falsified in both directions: a re-dated entry, an
orphan DOI and an unparseable entry each make the gate FAIL or raise.

### Grid Convergence Index

`mesh.grid_convergence_index` turns the existing Richardson machinery into a
reportable UNCERTAINTY rather than an error estimate. The distinction is the
point: Richardson says "the extrapolated drag is 5.5802 and the finest mesh is
within 0.3%", which assumes the observed order IS the asymptotic order and that
the meshes are in the asymptotic range. Both assumptions have failed in this
project three separate times -- a fitted order read as 1.25 / 1.55 / 2.00
depending on the window, and a non-monotone triple across ny_half = 32/48/72.

Roache's safety factor (1.25 with a measured three-grid order, 3.0 with an
assumed one) is an empirical **coverage factor**, calibrated so the band contains
the true value at roughly 95% frequency -- reported as such, not as a bound.

Gated on a CONSTRUCTED sequence with a known answer, `f = f_exact + C h^2`: the
order must come back 2 to round-off, the factor must be 1.25, the extrapolation
must return f_exact, and **the band must contain f_exact**. That last is the one
most likely to expose an order or factor error, and it is the whole purpose of the
method -- a band that does not contain the value it estimates is worthless.

Three refusals, because a GCI that cannot refuse would put a confident band on any
sequence: a non-monotone triple with no fallback order RAISES rather than inventing
one; a refinement ratio <= 1 (the reciprocal mistake) raises; and an implausible
measured order (outside 0.5-6) falls back to the theoretical order **and** reports
the conservative factor, rather than silently dividing by a near-zero `r^p - 1`.

Not yet applied to any reported benchmark number -- that is the next step, and it
belongs with the claims register (#28) so a quoted value and its band come from
one place.

### Still open

- **SA does not converge.** Period-2 residual cycle at ny_half = 48, relax = 0.4;
  force balance 3.3% against a 2% bar. Refuted: reducing relax to 0.05 (kappa
  identical to four figures at 0.2/0.1/0.05, itself evidence of a fixed point),
  and the positivity floor (the nodes below it are exactly the wall nodes). This
  is a nonlinear-iteration problem, not a boundary-condition one; the Newton path
  (`scalar.newton_scalar`, verified) is the next thing to try.
- **SST relaminarises**, and the root cause is traced.
  `omega_wall = 60 nu/(beta1 d1^2)` uses the smallest global y-spacing, giving
  5.50e5 against a log-law 5.99e3 one element away — a factor of 92 across one
  element, 3.4e5 across the mesh. `|grad omega|` reaches 6.1e8, so
  `grad k . grad omega` reaches -2.2e11, and cross-diffusion carries it as
  `1/omega` against `FLOOR_W = 1e-10`. The omega source reaches **3.5e19**, omega
  returns negative at 356-1033 nodes, and the `beta* k omega` sink then
  annihilates k (3.98e-1 to 1.18e-14 in four iterations). Capping the source at
  1e12 keeps k alive, confirming magnitude rather than sign is the mechanism.
  **`twoeq.coupled_coefficients_logw` already exists** — recorded as taking SST's
  residual from 1.97e6 to 27.6 — and no driver calls it. Wiring it in is the next
  step; it makes positivity structural and drops the dynamic range to ~13.

**Why the k-epsilon target is 0.4327 and not 0.41.** The standard constant set
implies kappa = sqrt((C2-C1) sigma_eps sqrt(C_mu)) = 0.4327, a real 5.5% offset
from the usually-quoted value. Two models with different constants each hitting
their OWN distinct target is the evidence that neither is tuned; a single fitted
parameter could hit one but not both.

### What actually blocked this, and the lesson

The two-equation models were pursued through a `log(omega)` reformulation,
smoothed min/max limiters, pseudo-transient continuation and a backtracking line
search. All four were real improvements — `log(omega)` alone cut SST's residual
from 1.97e+06 to 27.6 — and none of them fixed the problem, because the problem
was in the TEST HARNESS.

The analytic log-layer state is SINGULAR at the wall: both `epsilon = u_tau^3/(kappa y)`
and `omega = u_tau/(sqrt(beta*) kappa y)` diverge as y goes to zero. Residual at
that state, as a function of how much sublayer is excluded:

| excluded | residual |
|---|---|
| nothing | **3.2e+26** |
| y+ < 5 | 3.0e+02 |
| y+ < 15 | 1.0e+00 |
| y+ < 30 | 2.2e-01 |
| y+ < 50 | 7.2e-02 |

Newton was being asked to start from a state whose residual was 1e26, and the
MODELS were being blamed. Excluding the sublayer made both converge immediately,
quadratically, without any of the solver machinery being strictly necessary.

Two compounding traps are worth recording:

* Requesting a first NODE at y+ = 30 does **not** exclude the sublayer — a P2
  mesh nominally starting there still had its worst residual node at y+ = 4.9.
  The constraint has to be applied to every node below the cut.
* A hypothesis that is genuinely supported can still be the wrong explanation.
  SST's non-smooth limiters WERE a real defect — a step-size scan proved no
  descent direction existed at the stall, and 713 of 2509 nodes sat within 5% of
  the `max(a1 omega, S F2)` kink. But k-epsilon has no kinks at all and failed
  identically, which is what falsified smoothness as the general cause. Testing
  the simpler model was worth more than further work on the harder one.

This is the third time in this project that a harness error has masqueraded as a
model or discretisation failure (after the SA centreline condition and the
level-set reinitialisation timestep). The pattern is now explicit: **before
concluding a model is wrong, evaluate the residual at the state the model is
supposed to satisfy.**

---

### Background: the closure ladder

A deliberate ladder — each closure repairs a specific defect of the one before.

| # | Closure | Eqs | What it adds |
|---|---|---|---|
| 1 | Mixing length | 0 | The eddy-viscosity idea at its barest; shows why transport equations became necessary |
| 2 | Spalart–Allmaras (+ SA-neg) | 1 | Aerodynamic pedigree; SA-neg for undershoot robustness |
| 3 | Standard k–ε | 2 | Excellent in free shear, **poor near walls** — the defect that motivated k–ω. Needs wall functions |
| 4 | k–ω SST | 2 | Blends k–ω (walls) with k–ε (free stream); shear-stress limiter predicts separation |
| 5 | VMS-LES | — | Subgrid model from the *same* variational principle as the stabilisation. The natural LES for a stabilised FEM code — flagship |
| 6 | Smagorinsky (const + dynamic) | — | The classic baseline; the dynamic procedure removes the tuned C_s |
| 7 | WALE | — | Correct O(y³) near-wall asymptotics with no dynamic procedure |
| 8 | DDES on SST | 2 | Hybrid: RANS at walls, LES away; shielding function prevents grid-induced separation |

Prerequisites: **y⁺ diagnostic** (Phase 1.5) and **wall functions** — not
optional extras.

Verification gate: **turbulent channel flow, log-law recovery**. Fit κ and B from
the computed profile; κ ≈ 0.41 is an *output* of the model, not an input, so
recovering it tests the closure constants jointly. The deferred
Spalart–Allmaras work applies directly — the constants are already proven
correct, and the earlier failure was diagnosed to the driver.

**The 2-D caveat, which governs how results may be quoted.** Three-dimensional
turbulence cascades energy from large scales to small; two-dimensional turbulence
has an *inverse* cascade [Kraichnan67]. Closures 5–8 all assume the forward
cascade, so a 2-D LES applies a model against its own premise. It will converge
and produce plausible pictures — which is exactly why the oracle enforces the
warning rather than leaving it to a footnote. **RANS results (1–4) may be quoted
as predictions; LES/DES results (5–8) are numerics demonstrations.**

---

## Phase 4 — multiphase  ✔ done (with one documented limitation)

**Level set (conservative, Olsson–Kreiss)** — `femlib/physics/levelset.py`.
Verified: Laplace jump 0.52%, curvature 0.32%, reinitialisation conservation
exact, advection centroid 5.9e-05.  **Hysing benchmark: rise velocity 2.7%,
centre of mass 1.2%, circularity 7.8%** — see `RESULTS_bubble.md`.  This is the
supported multiphase path.

**Algebraic VOF** — `femlib/physics/vof.py`.  Conservative advection verified on
Zalesak's rotating slotted disk (mass drift 7.5e-07 over a full revolution).

**FEM-FCT flux limiter implemented and verified.**  An earlier note here said a
limiter was impossible in continuous Galerkin because "it needs cell-face fluxes
that a node-based CG assembly does not have."  That was wrong: it is true of the
mesh and false of the algebra.  For any transport operator with zero row sums,
`(Ku)_i = sum_j k_ij (u_j - u_i)`, so the edges of the sparsity graph act as
faces — Kuzmin's algebraic flux correction.  The row-sum identity is verified to
**6.8e-16**.

| scheme | alpha range | drift | band |
|---|---|---|---|
| no limiter, c_a = 0 | [-0.003, +0.651] | 1.9e-05 | 0.184 |
| no limiter, c_a = 1 | **DIVERGED at step 68** | — | — |
| FEM-FCT, c_a = 0 | [+2.3e-22, 0.769] | 2.9e-04 | 0.179 |
| FEM-FCT, c_a = 1 | **[+6.6e-12, 0.921]** | 2.0e-02 | 0.212 |

Compression at `c_alpha = 1` now completes the revolution **bounded**, where it
previously diverged.  Two caveats kept visible: the bound is achieved but the
accuracy is not better (L1 rises 0.68 to 0.91, and the interface does not sharpen
— the limiter cuts exactly the antidiffusion that would have sharpened it), and
the compression drift does not converge monotonically under refinement whereas
pure advection does cleanly (7.6e-04, 6.8e-06, 3.6e-08).  So compression is now
**safe but not yet useful**, and `c_alpha` still defaults to 0.

**FEM-FCT is restricted to P1, and not by choice.**  The limiter divides by the
lumped mass, and on a P2 triangle `INT N_vertex = 0` exactly — 121 of 441 lumped
entries are <= 1e-14 and one is negative.  P1 has 0 of 121.  This is the same
identity that broke level-set reinitialisation, on its **third** appearance in
this project.  A positive lumped mass is a genuine precondition of algebraic flux
correction.

---

---

## Phase 5 — compressible

### 1. Artificial compressibility ✔ done

`Formulation.ARTIFICIAL_COMPRESSIBILITY` in `solver.assemble_full`, plus
`assembly.pressure_mass_matrix`.  Gate: `verification/compressible.py`.

The relaxed constraint `(1/beta) dp/dt + div(u) = 0` puts `M_p/(beta dt)` on the
pressure-pressure block that MIXED leaves zero.  Verified on Taylor-Green Stokes
against the exact solution:

| claim | evidence |
|---|---|
| recovers the incompressible answer | err_u 4.000e-05 and err_p 1.197e-02, matching MIXED to four digits at beta = 1e4 |
| constraint recovered in the limit | max&#124;div u&#124; = 1.4e-08, 1.4e-10, 1.4e-12, 1.4e-14 across four decades of beta |
| **no pressure pin needed** | unpinned err_u 3.998e-05, identical to pinned; MIXED requires a pin |

**It does NOT cure inf-sup, and this is now enforced.**  It was tempting to argue
that a non-zero (2,2) block does what PSPG does.  Measured on equal-order P1/P1:
the system becomes *nonsingular* (MIXED is exactly singular there), but the
pressure error does not converge — 1.26e+06, 14.8, 14.4 at h = 0.12, 0.06, 0.03,
stalling at O(10) while the velocity converges normally (1.9e-02, 9.5e-03,
2.5e-03).  A non-convergent pressure error under refinement is the definition of
an inf-sup violation, not of under-resolution.  PSPG on the same pair gives
1.7e-01, some 85x better.  The validity oracle now **rejects** equal-order pairs
with this formulation, citing the measurement.

Note the trap: on a single mesh the velocity looks fine and the solve succeeds,
which is exactly the observation that would license the wrong conclusion.  Only
the refinement sequence distinguishes a stabilised equal-order method from an
unstabilised one — the same lesson the level-set reinitialisation taught.

### 2. Conservative-variable core ✔ done

`femlib/physics/euler.py` (U = [rho, rho u, rho v, rho E], weak-divergence flux,
pressure-sensor artificial viscosity, SSP-RK2, acoustic CFL) with
`femlib/verification/shocktube.py` as the gate.

Verified on **Sod's shock tube** against the exact Riemann solution.  The exact
solver is itself calibrated against published star-state values FIRST — it is the
measuring instrument, and an instrument is checked before it is trusted:

| gate | result |
|---|---|
| exact solver vs [Toro09] p*, u*, rho*_L, rho*_R | 0.0001–0.0014% |
| mass / energy drift, finest mesh | **2.6e-15 / 5.1e-15** |
| x-momentum vs exact impulse (p_L−p_R)·t | 3.3e-14 |
| max&#124;v&#124; (zero by symmetry) | **0.00e+00** |
| shock position error | 0.0105 (≈½ cell) |
| contact position error | 0.0255 (≈1.3 cells) |
| L1(rho) observed order | 0.55 → **0.82** |

First order is the **Godunov ceiling** at a discontinuity, so 0.82 is the correct
result rather than a shortfall.  The shock/contact asymmetry is the pressure
sensor working as designed: a contact has no pressure jump, so the viscosity stays
off there deliberately.

Full write-up, including three measurement bugs of my own that this caught, in
`RESULTS_compressible.md`.

---

## Phase 6 — advanced physics

### FSI / VIV — in progress

Three components, each gated SEPARATELY before being connected, because an FSI
computation has three places to be wrong that all produce the same symptom: an
amplitude that is plausible and incorrect.

| gate | evidence | status |
|---|---|---|
| **1. structure** | Newmark vs exact damped oscillator; order 1.99–2.00, energy drift 1.2e-14 over 100 periods, resonance phase = pi/2 to 5e-04.  Falsification test included: a deliberately wrong integrator IS rejected | ✔ passes |
| **2. ALE / GCL** | volume change = boundary flux to 8.5e-15 at the midpoint configuration; endpoint error matches the closed form `g/(2R+g)` at ratio 1.00000 across three growth values | ✔ passes |
| **3. added mass** | explicit amplification = `m_a/lhs` to 2.2e-16; threshold bracketed at m\*=1.01 (decays 0.990) / m\*=0.99 (grows 1.010); Aitken converges in 3 iterations down to m\*=0.1 where the loose scheme amplifies 10x per step | ✔ passes |
| **4. shedding** (prerequisite) | Schäfer–Turek 2D-2, fixed cylinder — see `RESULTS_shedding.md` | ~ 2 of 3 |

`femlib/physics/fsi.py` (~2100 lines), `femlib/verification/shedding.py`.

**The shedding prerequisite was not in the original plan.**  The cylinder was
validated only at Re = 20 *steady* (2D-1), which exercises none of the unsteady
machinery — so a VIV amplitude would have rested on a shedding frequency nobody
had checked.  At h = 0.015 (CFL-consistent): St = 0.3004 (**−0.49%**), C_D max =
3.1982 (**−0.68%**), C_L mean = −0.0169 (**+2.3%**, the asymmetry), C_L max =
0.9210 (−6.6%, and no longer moving under refinement).  Reference values
verified against the FeatFlow page — two of the three originally entered from
memory were wrong.  The solver sheds correctly at the right frequency with the
right peak drag and the right lift asymmetry; only the lift *amplitude* is short.

**BDF2 added** to `solver.transient_momentum_step` (`scheme="bdf2"`, with
`u_nm1`), and an **ALE hook** (`mesh_velocity=w`) that linearises convection
about `u − w`.  Backward Euler remains the default and `w = 0` reproduces the
Eulerian path to exactly 0.0, so nothing previously gated is disturbed.

**Four harness errors, one theme.**  A non-shedding wake was blamed on BE
damping, on SUPG diffusion, and on mesh resolution — each with correct
supporting arithmetic, all three wrong; the cause was an unseeded, too-short
test.  Then a mistuned sweep centred on the textbook U_r ≈ 5–6 when lock-in
actually sits at U_r = 1/St = 3.6 for this blockage.  Then a reference-convention
error (c_Dmax vs mean).  Then reference values remembered wrong.  A believable
mechanism with a correct calculation behind it is still not evidence that the
mechanism is the one operating; and a gate is only as good as its reference data.

### Porous media — ✔ done

`femlib/physics/porous.py`. Darcy–Brinkman–Forchheimer momentum sink, gated
against the exact Brinkman channel solution.

| check | result |
|---|---|
| Darcy assembly vs closed form `(mu/K)·u·V` | **0.0e+00** (exact, 3 permeabilities) |
| Forchheimer quadratic scaling (double `u` → quadruple `F`) | **0.0e+00** deviation from 4.0 |
| Poiseuille limit at Da = 1e4 | 4.2e-05 |
| Darcy-plug limit at Da = 1e-6 | 4.5e-05 |
| zero-sink limit `K → inf` | 1.1e-303 |

Two design points worth recording. The Darcy term is linear with a scalar
coefficient, so its weak form **is** a mass matrix weighted by `mu/K` — it reuses
`assembly.mass_matrix` rather than adding an element routine. And the reference
formula itself needed fixing before it could judge anything: evaluated literally,
`cosh(y/L)/cosh(h/L)` overflows to `inf/inf = nan` precisely in the Darcy limit
it is most needed for. Rewritten with non-positive exponents it is stable across
14 decades of Darcy number, with `u(wall) = 0.00e+00` exactly at every one.

### MHD — ✔ done

`femlib/physics/mhd.py`. Quasi-static Lorentz braking (Rm ≪ 1, imposed field),
gated against the exact Hartmann solution.

| check | result |
|---|---|
| assembled force vs `sigma·M·u·V` | **1.2e-16** |
| flow along **B** feels no force | **4.4e-18** |
| braking tensor rank-1 / symmetric / PSD | exact, 4 field orientations |
| `M` annihilates **B**'s direction | 5.2e-17 |
| Poiseuille limit at Ha = 0.01 | 4.2e-05 |
| Hartmann-plug limit at Ha = 1000 | 4.5e-05 |
| zero field, zero conductivity | 0.0 |

The physics point worth recording: `J × B = -sigma·M·u` with
`M = [[By², −BxBy], [−BxBy, Bx²]]`, which is **rank 1** — `sigma|B|²` times the
projector onto the direction *perpendicular* to **B**. So the Lorentz term is
anisotropic and populates the off-diagonal component blocks for an oblique
field, unlike the isotropic Darcy sink. Implementing it as a scalar drag would
still produce a plausible flattened profile while being wrong by a factor of 2
in dissipation, so the gate checks the tensor's rank and null direction directly.

Mathematically the transverse-field Hartmann ODE is identical to Brinkman with
`sigma·B0² ↔ mu/K`, i.e. `Ha ↔ h/L_B` — a useful cross-check between the two
modules, and the same `cosh` overflow rewrite was needed in both.

### Adjoint sensitivity — ✔ done

`femlib/physics/adjoint.py`. Discrete adjoint of Stokes–Brinkman with per-element
solidity as the design variable — the standard fluid topology-optimisation
parameterisation, reusing the Darcy sink from the porous module.

| check | result |
|---|---|
| gradient vs central FD | **3.7e-08** |
| FD convergence order on the clean branch | **2.00** (deviation 1.4e-04) |
| boundary-adjacent elements | 3.8e-08 |
| interior elements | 1.6e-08 |
| control: drop `dJ/da|explicit` → must fail | 2.2e+14 |
| cost for all 64 variables | 2 solves vs 128 (**64×**) |

Stokes is deliberate: the state equation is linear, so `A^T` is unambiguous and
the duality relation holds to round-off. That makes the FD comparison an
*identity* check rather than a consistency check. The Navier–Stokes extension
needs `solver.newton_jacobian` transposed, and the caveat recorded there bites
harder here — with SUPG active the Jacobian omits the stabilisation derivative,
so the discrete adjoint would be inconsistent with the discrete state. The gate
runs at `tau_scale = 0` for that reason.

**Two things this gate got right only after getting them wrong.** The order was
first measured across the whole ε sweep, reading 1.25; then up to the curve's
minimum, reading 1.55. Both are averages across the crossover between truncation
error (`~eps^2`, falling) and evaluation noise (`~delta/eps`, rising) — mixing the two
regimes gives a number that means nothing. The clean-branch order is 2.00. The
branch is now selected from the data (points a decade clear of the observed
floor) rather than assumed, because the floor sits at **4e-8, not 1e-16**:
the objective is evaluated through a sparse direct solve accurate to ~1e-12, so
cancellation bites at ε ≈ 1e-3 instead of the textbook `(eps_machine)^(1/3)` ≈ 6e-6.

The objective includes Brinkman dissipation specifically so it depends on the
design *both* implicitly and explicitly — the explicit term is the one an
implementation is most likely to drop, and the control confirms it carries weight.

### Remaining

| Model | Verification target |
|---|---|
| **VIV lock-in sweep** | amplitude/frequency response vs U_r; [Placzek09] laminar Re = 100 |

---

## Phase 7 — infrastructure

### Data export — ✔ done

`femlib/export.py`. Three formats: `.npz` (lossless archive), CSV (point data),
legacy ASCII VTK (ParaView/VisIt). Fields written: `u`, `v`, `speed`, `p`,
`vorticity`, plus any extras; boundary sets and metadata travel with the archive.

| check | result |
|---|---|
| `.npz` round-trip — coords, connectivity, solution, fields, sets | **0.0e+00** (bit-exact) |
| CSV agreement, relative to its `%.10e` format | 4.9e-11 (format allows 1e-9) |
| VTK structure and cell type | POINTS/CELLS/POINT_DATA consistent; type 22 |
| ordering guard rejects a permuted element | raises, naming the offending node |
| ordering guard accepts P1→5, P2→22, Q1→9, Q2→28 | all accepted |

**The failure mode this module exists to prevent is silent.** VTK defines its own
node order per cell type; a mismatch still loads, still renders, and produces
scrambled cells with no error anywhere. This project's P2 and Q2 happen to match
VTK exactly — but that is a fact about the current elements, not a guarantee, so
`_check_vtk_ordering` *verifies* it from the reference coordinates at call time
rather than trusting a comment. A new element with a different order raises
instead of writing a corrupt file.

### Configuration front end — ✔ done

`femlib/cli.py`. Exposes the full option space and puts the validity oracle at
the entry point, so an inadmissible combination is refused before any mesh is
built.

```bash
python -m femlib.cli --list                    # every available choice
python -m femlib.cli --check --element P2/P1   # validate, do not run
python -m femlib.cli --explain added-mass      # which rules apply, and why
python -m femlib.cli --gates                   # run the eight fast gates
```

`--check` returns exit 1 on a rejected configuration, so it composes in scripts.
`--explain` normalises hyphens and underscores, because a rule is named
`_rule_fsi_added_mass` but reported as `fsi/added-mass` and a user will type
whichever they last saw — without that, `--explain added-mass` silently found
nothing while the help text advertised exactly that term.

**Two modules gained a callable gate in the process**, and the reason is worth
recording. `--gates` initially reported three of eight modules as "no gate" and
still exited 0: the function names had been guessed, `elements` actually exposes
`verify_all`, and `references`/`config` had no callable gate at all — only
import-time guards and printed demos. An aggregator that treats a missing check
as a neutral note conceals exactly the gap it exists to reveal, so absence is now
a failure, and:

- `references._self_test` — 92 entries well-formed, every key resolvable,
  `cite()` strict on unknown keys, no orphans
- `config._self_test` — **7 configurations that must be rejected and 5 that must
  be accepted**. Testing only rejection is the classic mistake: a rule that
  rejects everything passes every rejection test and is worthless.

### Generalised-α — ✔ done

`solver.transient_momentum_step(scheme="galpha", rho_inf=...)`, plus
`generalized_alpha_coefficients` and `consistent_initial_acceleration`.
Second-order with a **tunable** high-frequency damping dial — the property BDF2
cannot offer, and the reason this is the right scheme for LES.

| check | result |
|---|---|
| `\|A\|` at infinite frequency, rho_inf = 0.5 | **0.50000** |
| `\|A\|` at infinite frequency, rho_inf = 1.0 | **1.00000** (energy-conserving) |
| coefficient relations `gamma = 1/2 + am − af` | exact, 5 values of rho_inf |
| temporal order, warm-started | **1.972, 1.989, 1.998** |
| temporal order, impulsive start | 1.19 — see below |

The unknown is the intermediate level `v = u_{n+alpha_f}`, which is what lets all
three schemes share one code path: only the mass coefficient and history vector
differ, exactly as for BDF2.

**The order read 1.18 three times, for three different reasons**, and every wrong
version ran stably and produced smooth plausible fields:

1. **Wrong history coefficient** — `(am − af·gam)/(af·gam)` instead of
   `(am − gam)/gam`. The scalar *amplification* test passed either way, because
   it checks the coefficient relations rather than the history vector; caught by
   reproducing the solver's algebra on a 20-line scalar ODE.
2. **Extrapolation broke the boundary condition** — `bc` is applied to `v`, so
   `v` already carries the prescribed value; extrapolating a *constrained* dof
   put the inlet at exactly `1/alpha_f = 1.5×` its prescribed peak.
3. **The real one: an impulsive start has no consistent initial acceleration.**
   Warm-started, the same code gave 1.972/1.989/1.998. `du/dt` at t = 0 is a
   delta function — probing across four decades, `|a_0|` scaled exactly as
   `1/dt_probe` (6.3230e+04 → 6.3233e+07).

The attempted fix for (3) was worse than the problem: feeding the probe's finite
answer to the integrator gave error **7.9e+01** where `a_0 = 0` gave **5.7e-04**.
So `consistent_initial_acceleration` probes at two step sizes and **raises** when
the ratio exceeds 3 (measured 10.00 impulsive, ~1.0 developed) rather than
returning a number for a quantity that does not exist.

### Gate registry, consolidated — ✔ done

`femlib/gates.py`. The registry now lives in the library and both front ends read
it. It had existed in **two** places: `run.py` with 21 entries and
`femlib/cli.py` with a hand-written 8, the shorter one silently omitting thirteen
modules — both finite-volume modules, the entire front end, every multiphase and
turbulence module — while printing a confident "8 of 8 gates passed". `run.py`
already stated the rule that broke, about the benchmark numbers it declined to
duplicate: *"duplicating them here would create two places for a number to live"*.

| check | result |
|---|---|
| every module registered, benchmarked, or declared ungated with a reason | 30 of 30 |
| coverage refuses a gate nothing runs / a new ungated module / a stale declaration / a double category / a ghost entry / an unparseable file | **6 of 6 refused** |
| both drivers, full suite | **24 of 24 PASS** |

**`slow` is now derived from a measured `secs`, because the hand-set flag was
wrong in both directions.** `vof` was marked fast and measures **207 s**; `fsi`
was the only gate marked slow, annotated "~2 min", and measures **1.9 s**. So
`gates --fast` skipped a two-second gate and ran a three-and-a-half-minute one —
saving 1.9 s of 284 s while reporting that it had economised. Three modules that
had gates and appeared in no registry at all are now in it: `wizard`, and via new
gates `registry` and `scalar`. Two gates that raised `TypeError` when called by an
aggregator (`mesh`, `shocktube` took no `verbose`) now follow the convention.

### Scalar transport Jacobian — ✔ done, and it found a bug

`scalar.verify_jacobian` and `verify_two_field_jacobian` — ~400 lines of
directional-derivative checking — **had no caller anywhere in the tree**. Both
need a mesh, maps and a coefficient callback, so they cannot run without a
harness and none existed. The closest thing to a test of that module is the MMS
scalar study, whose own comment says its coefficients depend on position *only*,
deliberately. So the whole coefficient-derivative apparatus — nine finite
differences per quadrature point — was exercised by nothing.

`scalar._self_test` now runs both, on P1 and P2, with coefficients where
Gamma, sigma and the source each depend on the field **and both gradient
components**, plus a control at `tau_scale = 1` where the SUPG derivative is
knowingly omitted and the check therefore *must* fail.

| check | before | after |
|---|---|---|
| single-field Jacobian, P1 | **8.5e-05 FAIL** | 7.1e-10 |
| 2×2 block Jacobian, P1 | **2.8e-03 FAIL** | 9.1e-10 |
| single-field / block, P2 | 1.2e-08 / 1.7e-09 | 1.3e-09 / 1.7e-09 |
| control, `tau_scale = 1` (must be detected) | — | 5.5e-03 **DETECTED** |
| SA / k-ε / SST channel closure gates | κ = 0.4072 / 0.4275 / 0.4084 | **unchanged** |

**The bug: an absolute floor on a finite-difference step.** The coefficient
derivatives used `1e-6 * max(|q|, 1e-8)` (`1e-10` in the two-field block), which
collapses the step to ~1e-14 wherever `q` vanishes — and gradient components
vanish *exactly*, not approximately: a 1-D channel has `d/dx ≡ 0` everywhere, and
10.8% of the P1 quadrature-point gradients in the gate's own state are exactly
`0.0` by mesh symmetry. At that step size any coefficient term **linear** in the
perturbed quantity is annihilated, its increment landing below the ulp of the
coefficient's own magnitude. A **quadratic** term escapes untouched, because both
perturbed values round to the same float and the difference is exactly 0 — which
is the right answer at `g = 0`. That asymmetry is why Spalart-Allmaras
(`|grad nu~|²`) never showed it and the SST cross-diffusion term
`grad k · grad omega` is fully exposed.

**Diagnosis came from the shape, not the magnitude.** The error sat at 8.523e-05
across *six decades* of probe step — a plateau, the signature of a wrong
Jacobian. A noise floor is a V, which is what P2 showed.

**The first fix was worse than the bug.** Flooring at `1e-3 × rms(|grad|)` over
the mesh fixed the test and took k-ε from `|R| = 9.0e-14` in 4 iterations to
`7.0e-02` in 60, **non-converged**: `grad(epsilon)` spans eight orders across a
wall-bounded channel (~2.4e+08 at the first node off the wall, ~2.4 at the
centreline), so a *global* scale inflates the step by four orders in the outer
region. The scale must be **local** — the magnitude of the gradient vector at
that quadrature point, floored by `1e-3 |phi|/h` to cover a stationary point
where both components vanish together. The value-step floors were left absolute:
no failure was ever observed there, and changing them is what caused the
regression.

### Balanced-force surface tension — ✔ done, and it relocated the bottleneck

`levelset.surface_tension_force(balanced=True)`, verified by
`run_bubble.py --balanced`. The identity that makes the two forms comparable is
`kappa |grad phi| n == kappa grad phi`, so they discretise the same continuous
force and differ only in *which* discrete gradient of `phi` they use — and that
choice decides whether the force can be balanced at all. For a static drop the
exact solution is `u = 0` with `p = sigma kappa phi`, reachable discretely only
if the assembled force is the gradient of a pressure the pressure space can
represent. Taking the gradient in the velocity space makes the implied pressure
P2 while `Q_h` is P1; interpolating `phi` into the pressure space first makes a
constant curvature exactly balanceable.

| static drop, h = 0.04, curvature fixed at 1/R | max &#124;u&#124; | Δp error |
|---|---|---|
| unbalanced (CSF) | 1.44e-03 | 0.08% |
| **balanced** | **3.33e-14** | 0.00% |

An 11-order separation, with σ/R reproduced in *both* — which is what proves the
balanced force is balanced rather than absent, the one alternative that would
also give `u = 0`. The balanced case settles in the minimum 5 steps; there is
nothing to relax.

**Two harness errors had to be fixed before any of this could be measured.**

1. **The test never reached steady state.** It ran a fixed 5 steps from rest,
   and from rest the artefact *grows*: 1.1e-03, 2.0e-03, 4.0e-03, 5.5e-03,
   6.3e-03, 6.5e-03, 6.6e-03 at 1, 2, 5, 10, 20, 40, 80 steps. At 5 it read 61%
   of the settled value, and the fraction differed per mesh — so a refinement
   study of the artefact produced orders of −2.02, +3.10, +8.91 on a quantity
   that was simply still developing. The pressure jump was unaffected: it settles
   by step 5 and moves 0.03% after. The loop now watches the current itself.
2. **The steady test could not converge on an exact answer.** A purely relative
   criterion can never be met at round-off, where values jitter; the balanced
   case ran all 300 steps and reported NOT STEADY while being the most converged
   result in the study. An absolute floor fixes it.

**And with the harness fixed, the artefact still looked like a plateau — but the
harness was not yet fixed enough.** The values below were superseded within the
day; they are kept because the *way* they were wrong is the lesson.

| h | 0.05 | 0.04 | 0.03 | 0.025 | 0.02 |
|---|---|---|---|---|---|
| Δp error | 2.78% | 1.61% | 0.96% | 0.51% | **0.31%** |
| spurious max &#124;u&#124; *(superseded)* | 5.86e-03 | 6.46e-03 | 6.34e-03 | 5.53e-03 | 6.20e-03 |

### The criterion was fixed; the budget it ran in was not

**The spurious current relaxes on the DOMAIN viscous time, not the band's.** Two
timescales are in play and the earlier work implicitly assumed the short one:

| scale | formula | value | steps at dt = 1e-3 |
|---|---|---|---|
| interface band | `rho eps^2/mu` | 0.04 s | 40 |
| **domain** | `rho L^2/mu` | **16.8 s** | **16,800** |

Surface tension drives a flow that must diffuse across the whole box before it
settles, so `max_steps = 300` at `dt = 1e-3` reached `t = 0.3` — **1.8%** of the
time required. The per-step trace is unambiguous: `max|u|` rises monotonically
1.25e-03 → 7.0e-03 (step 30) → 8.51e-03 (step 100) → **8.79e-03 and still
climbing at step 120**, while the residual falls only ~0.6% per step. The old
velocity-change criterion tripped near step 30, at 80% of the step-120 value.
`steady=False` was being returned correctly and the table was tabulated anyway.

**So the fix is not to march further — it is not to march at all.** The exact
answer here is `u = 0` for all time, so the target is the fixed point and the
transient is pure overhead. `laplace_test` now solves the steady momentum
equation directly (`_steady_with_load`); `march=True` keeps the transient path
because its trace is what diagnosed this. Cross-validated: the steady solve gives
1.0381e-02 against the 400-step march's 1.0343e-02, agreeing to 0.4% in 5 Picard
passes instead of 400 steps, with the residual at round-off (2e-12) rather than
6e-05.

**Two incidental defects surfaced by watching the iteration instead of its
verdict**, both in code that reported success:

1. **A null mode read as non-convergence.** No pressure Dirichlet condition
   exists in this test, so the pressure is fixed only up to a constant and
   `spsolve` pins it arbitrarily per pass: `|p|` swung 1.0e+03 ↔ 4.4e+04 and the
   whole-vector Picard increment *oscillated* at O(1) — 1.0, 10.4, 1.0, 12.9,
   3.2 — while `max|u|` was already correct to seven digits by pass 3 and the
   velocity increment fell 1.8e-01 → 2.1e-11. Measuring the increment with the
   constant mode removed makes the pressure part fall 9.5e+02 → 6.4e-09.
2. **A tolerance below the round-off floor.** `tol = 1e-11` could never be met:
   the increment floors at 2e-11–4e-10 and then jitters with no trend, so the
   loop always burned `max_sub` and reported 12 passes for an answer converged at
   2. Deriving `sqrt(n_dofs)*eps` gave 2.3e-12 — still 100× *below* the measured
   floor, so writing down a derivation changed nothing; the missing factor is
   `cond(A)` for a stiff saddle-point system. Fixing the coefficient to the
   measurement takes 12 passes → 2. A derivation that is not checked against a
   measurement is only a better-looking guess.

### Re-measured: the plateau is real, but "balanced is worse" is not

Equally converged, at `eps = 0.5 h`, computed curvature, velocity-space kappa:

| h | 0.05 | 0.04 | 0.03 | 0.025 | 0.02 |
|---|---|---|---|---|---|
| Δp error | 2.78% | 1.62% | 0.96% | 0.52% | **0.31%** |
| spurious max &#124;u&#124; | 8.71e-03 | 1.04e-02 | 9.21e-03 | 9.48e-03 | 8.62e-03 |

Δp converges at about second order (orders 2.43, 1.80, 3.41, 2.31); the current
does not converge at all (−0.79, +0.42, −0.16, +0.43). **The plateau survives
re-measurement** — the magnitudes were ~45% low, but refinement genuinely cannot
buy the current back. The original claim was right for the wrong reason.

**Δp is unchanged to three decimals at every band**, which is the control proving
the steady solve reproduces the same physics and that only the *current* had been
mismeasured.

**What does NOT survive is the negative result about balanced force.** The claim
was that with a computed curvature balanced is *worse* than CSF. Equally
converged, that largely evaporates:

| eps/h | CSF, old → new | balanced, old → new | ratio bal/CSF, old → new |
|---|---|---|---|
| 0.5 | 6.46e-03 → 1.04e-02 | 9.34e-03 → 1.20e-02 | 1.45 → **1.16** |
| 1.0 | 5.37e-04 → 8.40e-04 | 6.56e-04 → 8.35e-04 | 1.22 → **0.99** |
| 1.5 | 2.14e-03 → 2.18e-03 | 1.53e-03 → 1.65e-03 | 0.71 → 0.75 |
| 2.0 | 3.92e-03 → 3.99e-03 | 2.60e-03 → 2.81e-03 | 0.66 → 0.70 |

The error was largest exactly where the old runs were least converged — +57–61%
at `eps/h` = 0.5 and 1.0 (170 and 112 steps) against +2% at 1.5 and 2.0 (84 and
87 steps). The bias tracked the step count, which is the signature of the defect.

### Pressure-space curvature — the plateau breaks

`kappa_space="pressure"` (`levelset.curvature_pressure_space`) computes the
curvature entirely in `Q_h` and evaluates it with the P1 basis, so under
`balanced=True` *both* factors of `kappa grad(phi)` come from the same operator —
the consistency the exact-cancellation argument needs to extend past a constant
curvature. Verified two ways before being measured: with a constant curvature the
two spaces give an identical force vector (1.1e-16 relative), and with a computed
one they differ by 21%, so the option is neither inconsistent nor dead code.

The curvature itself is 3–4× more accurate at every mesh (median in band against
an exact +4.0): 1.56 / 1.05 / 1.15 / 0.10 / 3.46 % at h = 0.05 → 0.02, against
4.84 / 4.79 / 4.38 / 1.71 / 4.55 % for the P2 curvature.

**And the plateau breaks** — the current now falls under refinement, at
`eps = 0.5 h`:

| h | 0.05 | 0.04 | 0.03 | 0.025 | 0.02 |
|---|---|---|---|---|---|
| CSF max &#124;u&#124; | 7.58e-03 | 4.30e-03 | 3.34e-03 | 2.34e-03 | 2.69e-03 |
| **balanced** max &#124;u&#124; | 5.39e-03 | 2.61e-03 | 1.72e-03 | **6.28e-04** | 1.18e-03 |

Orders +2.54, +0.88, +1.94, −0.61 (CSF) and +3.26, +1.44, +5.54, −2.82
(balanced), against a flat ~9e-03 before. **Balanced now beats CSF at every
mesh** (1.4–3.7×), where with the P2 curvature it had been worse — which confirms
the earlier prediction that balanced force only pays off once the curvature is
consistent with it. The pairing was the requirement, exactly as recorded.

**It is not a free win, and the remaining defect is now identified.** Pressure-
space curvature helps 4.6× at `eps/h = 0.5` but *hurts* 5.7× at 1.0 and 1.5, and
makes Δp consistently worse (1.62% → 2.67% at h = 0.04). Both series turn up at
h = 0.02, and the cause is structural:

**`eps ∝ h` freezes the band resolution.** With `eps = 0.5 h` the band is
`2 eps = h` wide while the P1 node spacing is also `h` — about **one pressure
node across the band at every mesh**. Refinement shrinks the band exactly as fast
as the spacing, so the resolution of the quantity being differentiated never
improves and the curvature error jitters by a factor of 35 (1.56 → 0.10 → 3.46%)
according to where nodes fall relative to the interface. The 0.10% at h = 0.025
is a phase alignment, not accuracy, and quoting it would be cherry-picking.

A quantity whose error is set by band resolution cannot converge while band
resolution is held fixed. Two ways out: let `eps/h` grow under refinement, which
converges the curvature but smears the interface and trades one error for
another; or use a curvature that does not read the band at all. **That is the
argument for a curvature that does not read the band, and it is now evidenced
rather than assumed.**

**CORRECTION.** This section previously named *height-function* curvature as the
remedy. That is not implementable on this discretisation: height functions are column
sums over cells in a preferred direction [Popinet09] and require a STRUCTURED grid,
whereas the primary mesh is unstructured P2 triangles with no columns. The diagnosis
stands; only the proposed method was wrong. The two viable replacements are
**Laplace-Beltrami semi-implicit surface tension** (needs interface *position* rather
than curvature, and removes the capillary timestep limit) and an **interface-polyline
curvature fit** (unstructured-compatible, and the marching-triangles phi = 0.5
reconstruction it needs already exists and is verified to 0.99992 on a circle).

### Remaining

| Item | Contents |
|---|---|
| **curvature accuracy** | ✔ residual criterion (now a direct steady solve); ✔ pressure-space curvature, which broke the plateau and made balanced beat CSF at every mesh. Left: a curvature that does not read the band — `eps ∝ h` freezes band resolution, so no band-reading curvature can converge. **NOT height functions** (structured-grid only; see the correction above): either an interface-polyline fit, or Laplace-Beltrami surface tension, which needs interface position rather than curvature. `balanced=True` defaults once the current converges monotonically; it is 1.4–3.7× better than CSF today but both series still turn up at h = 0.02 |
| **microfluidic geometries** | T-junction, flow-focusing, co-flow — no droplet-generator domain exists in the `Geometry` enum |
| **multi-region level set** | 2 fields + no-overlap; core-shell is 3 phases / 2 interfaces, while VOF and level set each track one |
| **turbulence statistics** | time-averaging, Reynolds stresses, TKE budget, spectra — a turbulence run currently yields fields but no quotable statistics, and the same machinery gives droplet-size distributions |
| **documentation PDF** | deferred by decision: `docs/` source is kept current, the rebuild is batched until the models are all in |

---

## Known constraints and risks

**`spsolve` will become the bottleneck** in Phases 3–4. A transient LES or bubble
run is thousands of steps × several sub-iterations, and direct factorisation
scales superlinearly. The GMRES+ILU path exists but is **untested on a real run**
— worth exercising during Phase 1.5 rather than discovering under load.

**Turbulence is the long pole**, roughly as large as Phases 2, 4 and 5 combined.

**Scale**: 20,000–30,000 lines at completion.

**Standing constraints**: NumPy/SciPy/Matplotlib only; two-dimensional; the older
solvers in this project stay untouched.
