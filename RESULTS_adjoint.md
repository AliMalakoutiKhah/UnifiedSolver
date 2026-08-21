# RESULTS -- adjoint sensitivity

Discrete adjoint of the Stokes-Brinkman system, with per-element solidity as the
design variable.  `femlib/physics/adjoint.py`, gated by `verify_adjoint()`.

---

## 1. What is computed, and why it is worth the machinery

For a state equation `A(a) u = f` and objective `J(u, a)`, the direct approach
differentiates the state and needs **one linear solve per design variable**.
With a few thousand element permeabilities that is unusable.

The adjoint identity removes the dependence on the variable count.  Solving the
transposed system once,

    A^T lambda = dJ/du

gives every sensitivity at once:

    dJ/da_i = dJ/da_i|explicit  -  lambda^T (dA/da_i) u

One state solve, one adjoint solve, then a cheap element-local inner product per
variable  [Jameson88], [Giles00].

**Measured cost on the gate's mesh (64 design variables):**

| method | solves |
|---|---|
| adjoint | **2** |
| central differences | 128 |
| ratio | **64x** |

The ratio grows linearly with the number of design variables; the adjoint cost
does not move.

---

## 2. Verification

The duality relation is an **identity**, so the adjoint gradient must match a
finite-difference gradient to the accuracy of the finite difference itself --
not to a chosen tolerance.

| check | result | tolerance |
|---|---|---|
| gradient vs central FD | **3.7e-08** | 1e-06 |
| FD convergence order, clean branch | **2.00** (deviation 1.4e-04) | 0.4 |
| boundary-adjacent elements | 3.8e-08 | 1e-05 |
| interior elements | 1.6e-08 | 1e-05 |
| control: `dJ/da|explicit` dropped -> must FAIL | 2.2e+14 | -- |

**Gate: PASSED.**

### Why the state equation is Stokes, deliberately

The adjoint of a nonlinear state equation needs the Jacobian transposed at the
converged state, and an error there is easy to mistake for an error in the
adjoint machinery.  Stokes is linear, so `A^T` is unambiguous and the identity
holds to round-off.  That makes this an identity check rather than a consistency
check -- the same reasoning that made Stokes the first target in
`assembly.assemble_stokes`.

The Navier-Stokes extension transposes `solver.newton_jacobian` at the converged
iterate; nothing else changes.  The caveat recorded there matters more here:
**with SUPG active the Jacobian omits the stabilisation derivative**, so the
discrete adjoint would be inconsistent with the discrete state and the identity
would hold only approximately.  The gate runs at `tau_scale = 0` for that reason,
and a Navier-Stokes adjoint should either include that derivative or state the
inconsistency.

### Boundary elements are checked separately, on purpose

`DirichletBC.apply` eliminates constrained rows and columns symmetrically.  For
the identity to hold discretely the adjoint must be solved on the **same**
eliminated operator, with the constrained entries of `dJ/du` zeroed -- those
degrees of freedom cannot move, so no objective change can be attributed to them.

Getting this wrong does not crash.  It produces a gradient that is correct in the
interior and wrong near every wall, which on a channel averages into something
resembling finite-difference noise.  So the probes are drawn deliberately from
both populations, and the agreement is comparable (3.8e-08 wall against 1.6e-08
interior) rather than being reported as a single mixed number.

### The control matters as much as the check

The objective is viscous **plus Brinkman** dissipation, chosen so that it depends
on the design *both* implicitly (through `u`) and *explicitly*.  An objective with
no explicit dependence would leave `dJ/da|explicit` untested -- and that is the
term an implementation is most likely to drop.

Forcing it to zero moves the discrepancy from 1.6e-08 to **2.2e+14**.  That is
the evidence the agreement above is not accidental.

---

## 3. The measurement error this gate made three times

The convergence order was read three different ways from the same, correct,
gradient:

| window used | order reported |
|---|---|
| the whole eps sweep | 1.25 |
| up to the curve's minimum | 1.55 |
| **a decade clear of the noise floor** | **2.00** |

The measured curve:

```
      eps    max rel err    order
  1.0e-01      2.869e-04      --
  3.0e-02      2.581e-05     2.00
  1.0e-02      2.868e-06     2.00
  3.0e-03      2.546e-07     2.01   (noise floor)
  1.0e-03      3.781e-08     1.74   (noise floor)
  3.0e-04      3.713e-08     0.02   (noise floor)
  1.0e-04      1.221e-07    -1.08   (noise floor)
```

A central difference carries truncation error `~C eps^2` (falling) **plus**
evaluation noise `~delta/eps` (rising).  The measured curve is their sum, so it
shows order 2 only while truncation dominates, flattens through the crossover,
and then rises.  Any window spanning the turning point averages two regimes and
describes neither.

**The floor is set by the evaluation, not by machine epsilon.**  It sits at
**4e-8**, not 1e-16, because the objective is computed through a sparse direct
solve accurate to ~1e-12 -- so cancellation bites at `eps ~ 1e-3` instead of the
textbook `(eps_machine)^(1/3) ~ 6e-6`.  Assuming the textbook crossover would put
the window in the wrong place, so the branch is now selected **from the data**
(points a decade above the observed minimum) and the excluded points are printed
with a flag rather than silently dropped.

Two related habits this reinforces: never report a single-eps agreement as
verification -- any two smooth functions agree at some step size, and only the
ORDER separates a correct gradient from a nearly correct one; and derive the
acceptance criterion from the method's own error structure rather than choosing
a tolerance, which on this project has now failed correct code three times.

---

## 4. The design parameterisation

Each element carries a solidity `a_e` entering the momentum equation as a Darcy
sink -- literally `physics.porous.darcy_matrix` with a per-element coefficient:

    A(a) = A_fluid + sum_e alpha(a_e) M_e ,     alpha large => solid
                                                alpha = 0   => open fluid

This is the standard fluid topology-optimisation parameterisation  [Othmer08]:
a discrete layout problem is made differentiable by letting solidity vary
continuously.  Its virtue here is that `dA/da_e` is available in closed form and
is **local** -- it touches only element `e` -- so the full gradient is one einsum
over elements.

The interpolation is deliberately **linear**, `alpha = alpha_max * a`, not the
RAMP form usual in optimisation.  A nonlinear interpolation would place a second
differentiable object between the gradient and the answer, so a failure could be
either one.  `BrinkmanDesign.dalpha` is exposed so a ramp can be substituted
without touching the sensitivity code.

---

## 5. Status

The machinery is verified; **no optimisation has been run**.  A gradient that
passes a duality check is a correct derivative, which is a different claim from
"this produces good designs" -- that needs an optimiser, a volume constraint, and
a mesh-independence filter, none of which are implemented.
