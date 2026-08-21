# Phase 5 — compressible flow: results

Two independent pieces, verified separately because they solve different
problems: **artificial compressibility** relaxes the incompressible constraint,
and the **conservative Euler core** solves genuinely compressible flow with
shocks.

Modules: `femlib/physics/euler.py`, `femlib/verification/compressible.py`,
`femlib/verification/shocktube.py`, plus `Formulation.ARTIFICIAL_COMPRESSIBILITY`
in `solver.assemble_full` and `assembly.pressure_mass_matrix`.

---

## 1. Artificial compressibility

Replaces `div(u) = 0` with `(1/β)·∂p/∂t + div(u) = 0`, putting `M_p/(β·dt)` on the
pressure–pressure block that MIXED leaves exactly zero. Verified on Taylor–Green
Stokes flow against the **exact** solution.

| claim | evidence |
|---|---|
| recovers the incompressible answer | err_u 4.000e-05, err_p 1.197e-02 — matches MIXED to four digits at β = 1e4 |
| constraint recovered in the limit | max\|div u\| = 1.4e-08, 1.4e-10, 1.4e-12, 1.4e-14 across four decades of β |
| **no pressure pin required** | unpinned err_u 3.998e-05, identical to pinned; MIXED needs a pin to be solvable |

The `1/(β·dt)` scaling of the divergence is visible over four decades, which is
what distinguishes a correctly implemented relaxation from an approximation that
merely happens to be small.

### It does NOT cure inf-sup — the tempting wrong conclusion

A non-zero (2,2) block looks like it should do what PSPG does. It does not, and
the difference only appears under refinement. On equal-order **P1/P1**:

| h | err_u | err_p |
|---|---|---|
| 0.120 | 1.855e-02 | 1.26e+06 |
| 0.060 | 9.470e-03 | **14.83** |
| 0.030 | 2.544e-03 | **14.39** |
| *SUPG_PSPG at h = 0.06* | *2.911e-03* | ***0.174*** |

The velocity converges normally while the pressure error **stalls at O(10)**. A
pressure error that does not converge under refinement is the definition of an
inf-sup violation, not of under-resolution. PSPG on the same element pair is
~85× better.

What makes this a trap worth recording: MIXED on P1/P1 is *exactly singular*
(`spsolve` fails), while AC **solves successfully and returns a plausible
velocity**. On a single mesh it looks like a fix. Only the refinement sequence
tells the truth — the same lesson as the level-set reinitialisation, where a
range clip made an unstable scheme look bounded.

The validity oracle now **rejects** equal-order pairs with this formulation,
citing the measurement rather than the theory alone.

---

## 2. Conservative Euler core — Sod's shock tube

`U = [ρ, ρu, ρv, ρE]`, weak-divergence flux assembly, pressure-sensor artificial
viscosity, SSP-RK2 in time, lumped mass, acoustic-CFL stepping.

### Gate 0 — the measuring instrument, calibrated first

The exact Riemann solution is what judges everything else, so it is verified
against published values **before** being used. [Toro09 Table 4.1]

| quantity | computed | published | error |
|---|---|---|---|
| p\* | 0.30313 | 0.30313 | 0.0001% |
| u\* | 0.92745 | 0.92745 | 0.0003% |
| ρ\*_L | 0.42632 | 0.42632 | 0.0001% |
| ρ\*_R | 0.26557 | 0.26557 | 0.0014% |
| pressure continuous across contact | — | exact | **0.00e+00** |
| velocity continuous across contact | — | exact | **0.00e+00** |

### Gate 1 — conservation and convergence

| h | nodes | L1(ρ) | L1(u) | L1(p) | shock err | contact err | mass drift |
|---|---|---|---|---|---|---|---|
| 0.040 | 676 | 0.0642 | 0.2014 | 0.0772 | 0.0105 | 0.0455 | 6.66e-05 |
| 0.020 | 2601 | 0.0440 | 0.1081 | 0.0447 | 0.0105 | 0.0255 | 2.55e-09 |
| 0.010 | 10201 | 0.0249 | 0.0595 | 0.0249 | 0.0105 | 0.0255 | **2.59e-15** |

Observed L1(ρ) order **0.55 → 0.82**, and 0.86 for both u and p. First order is
the **Godunov ceiling** at a discontinuity, so this is the expected result, not a
shortfall — a scheme reporting second order here would be reporting an error.

### Gate 2 — structural identities on the finest mesh

| check | result | why it is exact |
|---|---|---|
| mass drift | 2.59e-15 | conservative form; interior fluxes telescope |
| energy drift | 5.05e-15 | same |
| x-momentum vs exact impulse (p_L−p_R)·t | 3.33e-14 | momentum is *not* conserved — the fixed end states do work on the domain |
| max\|v\| | **0.00e+00** | nothing breaks y-symmetry |
| min ρ / min p | 0.1250 / 0.1000 | both strictly positive — SSP-RK2 preserves the forward-Euler bound |

Conservation is checked **first** and gates the rest, because Rankine–Hugoniot
fixes the shock *speed* from the jump in conserved variables: a leaking scheme
puts the shock in the wrong place and no refinement repairs it.

### The asymmetry between shock and contact is the sensor working

Shock error 0.0105 (≈½ cell) against contact error 0.0255 (≈1.3 cells). The
sensor keys on **pressure**, and a contact has a density jump at *constant
pressure* — so the viscosity deliberately stays off there and only Galerkin
dissipation acts. A density-based sensor would smear contacts as hard as shocks,
which is worse: contacts are linearly degenerate and do not steepen, so
dissipating them is pure loss. This is the same sharp-interface trade-off the
level-set/VOF work made explicit.

---

## 3. Measurement bugs found (all mine, not the solver's)

Three in a row, all caught by cross-checking one diagnostic against another:

1. **Momentum "drift 1.8e+29."** Divided by an initial momentum of *exactly
   zero*. Momentum is genuinely not conserved here (net pressure force on the
   fixed ends), so the meaningful check is against the exact impulse — which then
   passed at 3.3e-14.
2. **NaN wave positions.** `np.gradient` on the 2-D strip saw many nodes sharing
   each `x`, so `dx = 0`. Fixed by column-averaging to a true 1-D profile, which
   also yields `y_spread` as a free transverse-error measure.
3. **"Shock at x = 0.30, exact 0.85."** The rarefaction **fan** has a *steeper*
   pressure gradient (2.749) than the shock, because the shock is smeared over
   ~3 cells. A global `argmax` locked onto the fan. What exposed it as a
   measurement error rather than a solver failure: **L1(ρ) was 0.044** — a shock
   0.55 out of position would give L1 near 50%. The finder now searches only
   right of the contact for a *negative* pressure gradient, and is calibrated on
   the exact solution (locating both waves to 1e-05) before being applied.

Item 3 is the pattern this project keeps re-encountering: when two measurements
disagree, one of them is broken, and it is not automatically the solver.
