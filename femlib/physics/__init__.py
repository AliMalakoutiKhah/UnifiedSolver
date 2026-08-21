# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.physics -- PHYSICS MODULES LAYERED ON A DISCRETISATION
================================================================================

Each module here adds one physical effect on top of ``femlib.fem``.  None of
them reimplements an element, a mesh or an assembly loop, which is the whole
point: in the older solvers in this project each of these was a full clone of the
base solver, so the same bug existed in twenty places and a fix reached one.

    scalar.py     advection-diffusion-reaction, and the module that most
                  justifies the design: heat, species, chemical reaction and
                  conjugate heat transfer are the SAME discrete equation with
                  three coefficients changed.  One interface, instantiated four
                  ways, so an MMS verification of one is evidence for all four.
                  It also carries the Newton drive the turbulence closures use.
    levelset.py   the conservative level set (Olsson-Kreiss): smooth curvature
                  with the mass loss repaired.
    vof.py        volume of fluid: mass-conservative by construction, needing
                  interface compression to stay sharp.  The complementary
                  trade-off to the level set, kept so the trade-off is visible.
    euler.py      compressible flux and equation of state.
    fsi.py        fluid-structure interaction and vortex-induced vibration:
                  the Newmark structure, ALE mesh motion and the geometric
                  conservation law, with Aitken-relaxed coupling.
    porous.py     Darcy-Brinkman-Forchheimer flow in porous media.
    mhd.py        the low-magnetic-Reynolds-number Lorentz force.
    adjoint.py    discrete adjoint sensitivity, verified against finite
                  differences.

TWO INTERFACES, NOT ONE
-----------------------
A module either contributes a matrix and a load to the momentum system (porous,
mhd, levelset's surface tension) or solves its own transported field (scalar,
levelset, vof).  Nothing here owns the time loop; the drivers do.  That keeps a
physics module testable in isolation, which is why each has a gate with an exact
answer rather than only a benchmark comparison.

WHERE THE SHARP RESULTS LIVE
----------------------------
The gates in these modules deliberately favour quantities with EXACT answers
over agreement with published values: the Laplace pressure jump is sigma/R
exactly, an enclosed area under a divergence-free velocity is constant exactly, a
flow along a magnetic field is unforced exactly, and a Jacobian must match a
directional finite difference.  A plausible-looking benchmark number cannot
distinguish a correct implementation from a subtly wrong one; these can.

Author: Ali Malakouti Khah
================================================================================
"""
