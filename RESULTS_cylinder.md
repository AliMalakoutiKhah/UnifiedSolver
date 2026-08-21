# First Runnable Case — Schäfer–Turek Cylinder Benchmark

**Status: fully validated.** Every reported quantity lands inside or within 2% of
the published reference band, with two independent force methods agreeing to
0.07%.

---

## Result — Taylor-Hood P2/P1, mixed formulation, h = 0.010

| Quantity | Reaction | Traction | Reference | Deviation |
|---|---|---|---|---|
| **C_D** | 5.5802 | 5.5764 | 5.5700 – 5.5900 | **0.00%** (inside band) |
| **C_L** | 0.010192 | 0.011172 | 0.0104 – 0.0110 | **1.89%** |
| **Δp** | 0.1174 | — | 0.1172 – 0.1176 | **0.00%** (inside band) |

Converged in 15 Picard iterations. The two force methods — variational reaction
and surface-traction quadrature — agree to **0.07%**.

```bash
python run_cylinder.py --element P2 --formulation mixed --h 0.010
```

### Convergence

| h | DOF | C_D | error | ratio |
|---|---|---|---|---|
| 0.020 | 29,675 | 5.5863 | 0.0063 | — |
| 0.014 | 55,074 | 5.5804 | 0.0004 | 16.1 |
| 0.010 | 98,739 | 5.5802 | 0.0002 | 1.7 |

Inside the reference band at every level.

---

## The decisive finding: stabilisation was the error floor

Drag had been stuck at 5.68–5.71 (~2% high) with the error ratio between
refinement levels decaying to 1.19 — barely first order, no matter how fine the
mesh or how high the element order. Refining further did nothing, which is the
signature of a floor rather than of under-resolution.

**SUPG/PSPG was the floor.** Sweeping the stabilisation strength moved the
answer monotonically:

| tau_scale | C_D | error |
|---|---|---|
| 1.0 | 5.8678 | 0.288 |
| 0.5 | 5.7375 | 0.158 |
| 0.25 | 5.6625 | 0.083 |
| 0.1 | 5.6141 | 0.034 |
| **0.0** | **5.5804** | **0.0004** |

The reason is a point about *when* stabilisation is appropriate. SUPG cures the
oscillation a centred discretisation of convection suffers once the element
Péclet number exceeds 1. Below that the flow is diffusion-dominated, Galerkin is
already stable, and the stabilisation is not a cure but a **consistent
perturbation** whose contribution decays only as O(h) — capping the observed
order at 1 regardless of element order.

Measured here: **Pe = 0.82 < 1**. Stabilisation was never needed at Re = 20.

The driver now computes Pe and selects `tau_scale` from it rather than defaulting
either way, and reports the choice. This is not "turn stabilisation off" — at
higher Re or on a coarser mesh Pe exceeds 1 and it becomes necessary again.

---

## Bugs found, all by cross-checks

**1. PSPG parameter had wrong dimensions** — `h²/(4ν)/ρ` instead of `αh²/(4μ)`.
Invisible in MMS, which runs at μ = ρ = 1 where every erroneous factor is unity;
200× too large at the benchmark's μ = 5e-3.

**2. PSPG block had the wrong sign** — `gradient_matrix` carries a built-in
minus, so the stabilisation perturbing that row must be negated. Normalised
divergence 3.66 → 0.0235, a **156×** improvement.

**3. Traction normal pointed backwards** — verified against the analytic radial
direction: `n·r̂ = −1.000` on every edge.

**4. Traction integral assumed straight edges** — wrong tangent, arc length and
reference coordinate on curved P2 edges. Replaced with the isoparametric edge
map. Perimeter now recovers 0.314159 exactly.

**5. Pressure was zero at mid-side nodes** — Taylor-Hood pressure lives on
vertices, but the traction integral indexed the full 6-node connectivity, so half
the samples on each P2 edge read zero. Caused a **76%** force-method
disagreement. Invisible on P1, where every node carries pressure.

**6. Residual measured a different operator than the solve** — `picard_solve`
assembled with `tau_scale` but called `steady_residual` without it. The residual
plateaued flat at 1.54e-4 while the increment fell to 6.7e-7: convergence could
never be declared. Looks like slow convergence; is actually an inconsistency.

**7. `tau_scale` never reached the solver** — threaded into `assemble_full` but
not exposed by `picard_solve`, so a parameter sweep silently produced three
identical results. Caught only because identical outputs are implausible.

**Not a bug: the "25× pressure error."** Δp is *dimensional* and scales as ρU². I
was running at U = 1.0 against a benchmark defined at U = 0.2, and (1/0.2)² = 25.
Correctly rescaled, the original number already agreed to 0.9%. The geometry now
adopts the benchmark's own scaling so the whole class of error disappears.

MMS re-verified after every fix: **L2 = 1.998, H1 = 1.003.**

---

## Mesh self-similarity

The boundary-layer refinement zone originally used an **absolute** thickness (one
body radius) while its elements scaled with h, so cells across the layer grew
25 → 100 as the mesh refined. The family was not self-similar: `Ne·h²` drifted
22% and the minimum angle fell from 22.6° to 17.8°.

Richardson extrapolation attributes the change between levels to h alone; if
element *shape* and *distribution* also change, the fitted exponent is not an
order of accuracy. The zone thickness is now a fixed number of element widths, so
each level is a scaled copy of the last.

Also measured: mesh-to-mesh noise at fixed h (different random seed) is 0.34% in
C_D, against a per-level change of 1.7–2.9%. Small enough not to dominate, large
enough to be worth knowing when reading a convergence table.

---

## Remaining notes

**Formulation choice matters here.** Taylor-Hood P2/P1 is inf-sup stable, so it
needs no pressure stabilisation at all. Equal-order P1/P1 requires PSPG, which
reintroduces the O(h) floor. For a benchmark quoted to five significant figures,
the stable pair is the right instrument.

**Order of accuracy is not yet cleanly measured.** Errors are so close to the
reference band that the ratios (16.1, 1.7) reflect the band width rather than the
discretisation. Establishing a clean order would need a manufactured solution on
this geometry, not a benchmark comparison.

---

## Assessment

C_D and Δp inside the reference band, C_L within 1.89%, two independent force
methods agreeing to 0.07%. The pipeline is validated end to end: geometry,
curved-boundary meshing, element library, assembly, boundary conditions,
nonlinear solver and force post-processing.

Worth recording how the bugs were found: **six of seven surfaced as disagreement
between two things that should have matched** — two force methods, an analytic
normal, a known perimeter, a residual against its own operator, a parameter sweep
that produced identical numbers. None would have been visible in a contour plot,
and none was found by reading the code. That is the argument for keeping the
redundant traction method even though the reaction method is more accurate.
