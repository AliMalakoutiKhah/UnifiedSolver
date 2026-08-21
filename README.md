# UnifiedSolver

A multi-method finite element solver for two-dimensional incompressible flow,
built so that the *choice* of method is a first-class object rather than a
hard-coded assumption. The user selects the formulation, the element pair, the
mesh type, the geometry, the turbulence closure and the physics modules; the
solver checks that the combination is admissible and explains itself when it is
not.

This supersedes the clone-per-variant pattern of the earlier solvers in this
project (~67,000 lines across ~20 near-duplicate files, each a full copy with
one physics module added). Here there is one kernel and many registered modules.

---

## Status

**Phases 0–7 complete.** Roughly 39,000 lines: ~31,000 in `femlib/`, ~2,600 in the
run drivers, ~5,600 in the documentation generator. Every module carries its own
verification and is runnable directly.

No gate count is written here on purpose. It read "24 gates, 24 passing" while the
registry held 28, for the same reason the bibliography gate's description once
claimed 115 entries against 121: a number typed into prose has no mechanism to
follow the thing it describes. `python run.py gates` counts and prints; `python
run.py gates --list` is the authoritative catalogue.

Both **FEM and FVM are first-class**, and every choice is exposed rather than
hard-coded — `python -m femlib.cli --list` marks each option implemented,
PLANNED, or not-applicable per method, read from `femlib/capabilities.py` rather
than restated.

**Current work: the turbulence coupling.** The frozen-velocity closure gates all
pass; the *coupled* path is where the open items are. Mixing length passes
(κ = 0.4048, force balance 1.7e-4). Spalart-Allmaras reaches κ = 0.3847 and
B = 4.975, both in tolerance, but does not converge. k-ω SST relaminarises, and
the cause is traced to ω's dynamic range. See ROADMAP.md for the measurements and
what remains.

| Phase | Contents | Headline evidence |
|---|---|---|
| 0–1 | kernel, validity oracle, elements, meshing, assembly, MMS | Schäfer–Turek cylinder Re=20: C_D 5.5802 (**0.00%**), Δp 0.1174 (**0.00%**) |
| 1.5 | y⁺ diagnostic, Newton, MINI, GMRES | Newton order 2.02/2.79/1.99; checkerboard falls 8.4× P1/P1 → MINI |
| 2 | scalar transport — heat, species, reaction, conjugate | one advection–diffusion–reaction interface, four instantiations |
| 3 | turbulence — mixing length → SA → k-ε → k-ω SST; LES | κ recovered on a **frozen** velocity: SA 0.7%, k-ε 1.2%, SST 0.4%. Coupled: mixing length passes, SA 6.2% and not converged, SST relaminarises |
| 4 | multiphase — level set, VOF, FEM-FCT | Hysing bubble: rise velocity 2.7%, CoM 1.2% |
| 5 | compressible — artificial compressibility, Euler core | Sod: conservation 2.6e-15, L1(ρ) order 0.82 |
| 6 | FSI/VIV, porous, MHD, adjoint | see below |

### Phase 6 gates

| gate | evidence |
|---|---|
| FSI structure | Newmark order 1.99–2.00; energy drift 1.2e-14 over 100 periods |
| FSI ALE / GCL | volume change = boundary flux to **8.5e-15**; endpoint error matches closed form at ratio 1.00000 |
| FSI added mass | explicit amplification = `m_a/lhs` to **2.2e-16**; threshold bracketed at m\*=1.01/0.99 |
| vortex shedding | St −0.49%, C_D max −0.68%, C_L mean +2.3% vs FeatFlow; C_L max −1.68% at 4× surface resolution (extrapolates to −0.38%) |
| porous | Darcy assembly and Forchheimer scaling exact to **0.0e+00** |
| MHD | Lorentz force vs closed form **1.2e-16**; flow along **B** feels no force to 4.4e-18 |
| adjoint | gradient vs FD **3.7e-08** at order **2.00**; 64× fewer solves |

Run any module directly to see its own verification:

```bash
python -m femlib.references          # annotated bibliography (92 entries)
python -m femlib.config              # oracle demo, including deliberate errors
python -m femlib.elements            # element + quadrature verification
python -m femlib.mesh                # mesh self-test + independence study
python -m femlib.physics.fsi         # FSI gates 1-3, with a falsification test
python -m femlib.physics.porous      # Darcy-Brinkman-Forchheimer
python -m femlib.physics.mhd         # Lorentz braking vs Hartmann flow
python -m femlib.physics.adjoint     # gradient vs finite differences
python -m femlib.export              # round-trip fidelity + VTK ordering guard
python -m femlib.cli --gates         # every gate from the shared registry
python -m femlib.cli --gates --fast  # ... minus the ones measured slow
python -m femlib.cli --check ...     # validate a configuration without running
python -m femlib.cli --explain TOPIC # which oracle rules apply, and why
python -m femlib.verification.shedding   # Schafer-Turek 2D-2 (slow: ~50 min)
```

Fields can be written to `.npz` (lossless), CSV, or legacy VTK for ParaView:

```python
from femlib import export
export.save_all("results/run", mesh, maps, u_sol, meta={"Re": 100.0})
```

Results write-ups: `RESULTS_cylinder.md`, `RESULTS_bubble.md`,
`RESULTS_compressible.md`, `RESULTS_shedding.md`, `RESULTS_viv.md`,
`RESULTS_adjoint.md`.

**Open:** the VIV peak amplitude (lock-in demonstrated — A/D peaks at ≥0.239 with
`f/f_n` crossing 1.0 and C_D up 17%, but the peak point is still growing at 14
periods and the domain is the 24%-blockage benchmark channel, so no quantitative
comparison against open-domain published data is claimed); making cylinder
surface spacing a parameter (`h_wall` is hard-coded to `0.25·h_target`, which is
what caused the lift deficit — changing it alters every recorded mesh, so it
needs its own verification pass); and the documentation PDF.

---

## The two ideas the architecture rests on

### 1. The validity oracle

Multiplied out, the options give roughly 9,000 configurations. Most are not
merely inaccurate but **mathematically inadmissible**. The oracle encodes 30
rules, each carrying a reason and a citation, and classifies a configuration as
valid, valid-with-warnings, or rejected.

Some rejections it makes, and why:

| Request | Verdict |
|---|---|
| penalty + Taylor-Hood | **rejected** — penalty eliminates pressure; Taylor-Hood exists to interpolate it |
| unstabilised mixed Q1/Q1 | **rejected** — inf-sup violation; chequerboard pressure |
| steady LES | **rejected** — LES resolves time-dependent eddies; a steady LES is a category error |
| steady VOF / level-set / FSI | **rejected** — interface transport and an equation of motion are evolution problems |
| structured quad mesh on the cylinder | **rejected** — a tensor-product mesh cannot conform to a curved boundary |
| loose FSI coupling at m\* < 1 | **rejected** — unconditionally unstable; no time step rescues it |
| MHD at Rm > 1 | **rejected** — the quasi-static model treats **B** as imposed |
| an unimplemented time scheme | **rejected** — the enum documents five, the solver implements four |
| generalised-α with rho_inf outside [0,1] | **rejected** — it is a spectral radius; >1 amplifies what it should damp |
| any LES in 2-D | **warned** — see below |
| turbulence model at Re < 1000 | **warned** — adds eddy viscosity to a laminar flow |
| backward Euler for a limit cycle | **warned** — its damping can cancel the instability outright |
| loose FSI coupling at m\* > 1 | **warned** — stable, but 5.35% low on amplitude |
| adjoint with SUPG active | **warned** — the Jacobian omits the SUPG derivative, so the adjoint is inconsistent |
| cylinder at Re ≥ 47 with mesh_size > 0.03 | **warned** — too coarse to sustain shedding; reports a silent null result |
| generalised-α at rho_inf = 1 with LES | **warned** — no high-frequency damping, so unresolved scales alias back |
| GMRES tolerance ≥ nonlinear tolerance | **rejected** — the outer iteration would stall on linear-solver error |

Every rule reports *why*, not merely *that*. Errors are refused; warnings run
but are recorded. The distinction is deliberate: refusing a warned case would be
paternalistic, running an errored case would be dishonest.

**The Phase-6 rules each encode a measurement**, and quote it in the message —
the m\* = 1 threshold, backward Euler's −2π²/N damping, the h = 0.03 shedding
floor. A rule that cannot cite a measurement or a theorem is a preference, and
preferences that refuse configurations are just obstacles.

**The 2-D LES warning matters most**, because the failure is invisible in the
output. Three-dimensional turbulence cascades energy from large scales to small;
two-dimensional turbulence has an *inverse* cascade (Kraichnan 1967). Every
subgrid-scale model assumes the forward cascade, so a 2-D LES applies a model
against its own premise. It will converge and produce plausible pictures. Those
pictures are a numerics demonstration, not a turbulence prediction, and the
solver says so at run time rather than leaving it to a footnote.

### 2. Verification before physics

Every physics extension and both turbulence models in the *earlier* solvers in
this project carry zero quantitative verification. Building the verification
infrastructure first is what stops this becoming 25,000 more unverified lines.

Each module verifies itself against properties it must satisfy *identically*, so
a failure is unambiguous rather than a matter of judgement:

- **elements** — partition of unity, cardinality, gradient partition, linear
  reproduction; quadrature against exact monomial integrals (the triangle rules
  use the closed-form Dirichlet integral `i! j! / (i+j+2)!`)
- **mesh** — total element area against the analytic domain area, for every
  geometry × mesh type × element combination

That area check has already earned its place: it caught three real bugs during
development — a backward-step hole placed entirely outside the domain, triangles
spanning the block's corners, and an inverted tolerance sign that admitted mesh
nodes 0.35*h* *inside* the obstacle. None would have been visible in a contour
plot.

---

## Geometries

Several are necessary, not optional: each credible verification needs the domain
for which its reference answer exists.

| Geometry | Purpose | Reference |
|---|---|---|
| **cylinder_channel** | **primary** — drag, lift, Strouhal | Schäfer & Turek (1996) |
| block_channel | secondary; continuity with earlier solvers | Ateshian et al. (2018) |
| lid_cavity | isolates convection–diffusion–pressure coupling | Ghia et al. (1982) |
| backward_step | reattachment; a genuine test of the outflow condition | Gartling (1990) |
| plane_channel | Poiseuille (exact); turbulent channel / log law | — |
| unit_square | manufactured solutions | Roache (2002) |
| bubble_channel | circularity, centre of mass, rise velocity | Hysing et al. (2009) |

### Why the cylinder is primary

Two reasons, both of which make the solver's options *matter* rather than being
decorative.

**A curved boundary makes the element order consequential.** Because the
isoparametric map interpolates geometry with the same basis as the solution, a
straight-sided element turns the circle into a polygon. This is measurable, and
the mesh self-test already shows it:

```
unstructured_tri P1 : area 0.894500     (exact: 0.894146)
unstructured_tri P2 : area 0.894147
```

P2 curves the element edge by projecting mid-side nodes onto the true arc, and
recovers the exact area to six digits. On a square block both are exact, so the
choice would be invisible.

**Separation is predicted, not pinned.** A sharp corner fixes the separation
point regardless of the turbulence model, so every model gives nearly the same
answer — which defeats the purpose of offering a choice. On a smooth cylinder
the separation angle is model-dependent.

---

## Mesh independence is built in

A result that has not been shown to be mesh-independent is not a result. Every
generator takes one `refine` factor that scales the target element size
consistently, and `mesh_independence_study()` runs the nested family and applies
Richardson extrapolation:

```
p       = ln|(f1 − f2)/(f2 − f3)| / ln(r)
f_exact = f3 + (f3 − f2)/(r^p − 1)
```

A constant ratio `r` is enforced because the formula assumes one; feeding it
levels with drifting ratios produces a number that looks like an order of
accuracy and is not one. Non-monotonic triples are **reported as such** rather
than being pushed through the formula — non-monotonicity usually means the
meshes are not yet in the asymptotic range, which is itself informative.

The refinement sequence brackets the production mesh rather than only refining
away from it, so the study demonstrates the production mesh is adequate.

---

## Commenting convention

The aim is that the code be readable as a text on the method, not merely as an
implementation.

1. **Section headers** — a theory block with the governing mathematics and the
   reasoning for the approach taken
2. **Every function** — a docstring giving the equation it implements, argument
   shapes, and a citation key
3. **Inline** — a comment on every non-obvious line: each term identified, every
   constant justified or cited, and an explicit note wherever the code departs
   from a textbook form
4. **`references.py`** — one central bibliography; code cites `[ZTN14]` rather
   than scattering ad-hoc mentions

Where a choice has no textbook basis — the adaptive relaxation schedule, for
instance — the code says so and calls it an engineering choice. Silently
presenting an invention as standard practice is the failure mode this convention
exists to prevent.

---

## Planned

Phases 0–6 are done (see Status above). What remains:

| Item | Contents |
|---|---|
| **VIV sweep** | complete the reduced-velocity curve; compare against [Placzek09] laminar Re = 100 |
| **lift amplitude** | close or explain the 6.6% converged C_L deficit — candidates: `tau_scale`, cylinder-surface resolution rather than global `h` |
| **Phase 7** | interactive front end driving the validity oracle; generalised-α; `.npz`/CSV export; documentation PDF in the house ReportLab style |
| **Navier–Stokes adjoint** | transpose `newton_jacobian`; requires the SUPG derivative or an explicit statement of the inconsistency |

A recurring lesson from Phase 6, recorded because it cost the most time: four
separate "physics failures" turned out to be test-harness or reference errors —
a non-shedding wake blamed in turn on Backward-Euler damping, SUPG diffusion and
mesh resolution (each with *correct* supporting arithmetic, all three wrong; the
cause was an unseeded, too-short run); a sweep centred on the textbook lock-in
band when blockage had moved it; a drag convention (`c_Dmax` vs period mean); and
reference values entered from memory, two of three wrong. None of these errored.
Each produced a plausible number. **A believable mechanism with a correct
calculation behind it is still not evidence that the mechanism is the one
operating**, and a gate is only as good as its reference data.

---

## Constraints

- NumPy, SciPy, Matplotlib only — no external FEM or CFD library
- Two-dimensional
- `spsolve` by default; GMRES+ILU available for long transient runs where
  repeated direct factorisation dominates the cost
- The earlier solvers in this project are left untouched; this is a new tree
"# UnifiedSolver" 
"# UnifiedSolver" 
"# UnifiedSolver" 
"# UnifiedSolver" 
