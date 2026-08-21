# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.verification -- THE CASES WITH KNOWN ANSWERS
================================================================================

This subpackage exists because of what its absence cost.  The older solvers in
this project accumulated roughly 67,000 lines, and not one physics extension or
turbulence closure in them carried a quantitative check.  Building the
manufactured-solution harness BEFORE the physics is what stopped this becoming
another twenty thousand unverified lines.

    mms.py           manufactured solutions: choose the answer, derive the source
                     term that makes it exact, and measure the observed order of
                     convergence.  The only method here that verifies the
                     discretisation itself rather than a particular flow.
    operators.py     which VISCOUS OPERATOR, measured.  With a constant
                     viscosity the Laplacian and stress-divergence forms are
                     algebraically identical for a divergence-free field, so
                     every case in mms.py is structurally unable to tell them
                     apart.  A variable-viscosity manufactured solution shows
                     both at full order against their own source, and the
                     Laplacian form STALLING at order -0.04 against the physical
                     one.
    channel.py       the turbulent channel log law against DNS, and the
                     frozen-velocity closure gate that asks whether a model
                     recovers the von Karman constant.
    shocktube.py     Sod's problem against the exact Riemann solution -- a
                     rarefaction, a contact and a shock in one test, each
                     discriminating in a different way.
    shedding.py      unsteady vortex shedding behind a cylinder, against the
                     FeatFlow 2D-2 reference: Strouhal number, drag and lift.
    compressible.py  the artificial-compressibility limit, and two things it must
                     NOT do -- pin the pressure, or cure the inf-sup condition.

VERIFICATION IS NOT VALIDATION, AND THE ORDER MATTERS
-----------------------------------------------------
Verification asks whether the equations are solved correctly; validation asks
whether they are the right equations.  Only the first has an exact answer, so it
comes first, and everything here is arranged so that a check with a known answer
gates a comparison with published data.  A benchmark number within a few percent
of a reference is weak evidence on its own -- it cannot separate a correct
implementation from a subtly wrong one with a compensating error.

WHAT REPEATEDLY WENT WRONG, AND IT WAS USUALLY THE HARNESS
----------------------------------------------------------
The recurring lesson of this subpackage is that a failing verification is more
often the test's fault than the solver's.  All three turbulence closures once
appeared broken and all three were harness errors.  A convergence order has been
misread three separate ways by averaging across a crossover between truncation
error and evaluation noise, when the honest reading requires selecting the clean
branch FROM the data.  A measurement taken before a transient had finished
produced refinement orders of -2.02, +3.10 and +8.91 on a quantity that was
simply still developing.

So the working rules are: measure the SHAPE of an error curve, not one number --
a plateau under refinement means a wrong operator while a V means a noise floor;
derive a tolerance from the mechanism that sets it rather than picking one; and
test that a check can FAIL, because a check that cannot fail certifies anything.

Author: Ali Malakouti Khah
================================================================================
"""
