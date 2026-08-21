# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.turbulence -- THE CLOSURE LADDER
================================================================================

Closures in increasing order of what they resolve rather than of complexity, so
that each rung's failure is what motivates the next:

    rans.py    the algebraic mixing length, then Spalart-Allmaras (with the
               negative-nu~ variant) -- one transport equation, no wall damping
               functions to tune.
    twoeq.py   k-epsilon and k-omega SST.  Two equations that cannot be solved
               one at a time: the eddy viscosity couples them nonlinearly in both
               directions, so freezing one while solving the other is Picard on
               the DOMINANT term.  These use the coupled two-field Newton in
               ``physics.scalar``.
    les.py     large eddy simulation: Smagorinsky (constant and dynamic), WALE,
               and VMS-LES as the flagship.

HOW THESE ARE VERIFIED, AND WHY NOT BY EYE
------------------------------------------
Every closure here is checked on properties with exact answers before any
comparison with data: the closure constants must satisfy their own defining
relations, a uniform flow must produce exactly zero eddy viscosity, the model
must be Galilean invariant, and WALE must show the correct wall scaling.  Then
the frozen-log-law channel gate asks whether the closure recovers the von Karman
constant from a prescribed velocity profile -- a test with a known answer that
does not require a full turbulent simulation.

That order exists because of what happened without it.  All three closures once
appeared to fail on the channel; all three "failures" turned out to be errors in
the test harness rather than in the models -- a boundary condition inconsistent
with the profile being imposed, and a Jacobian missing the term that made Newton
degenerate quietly into a fixed-point iteration while still converging.  The
lesson recorded across this package is that convergence is not evidence of
correctness; the observed ORDER of convergence is.

A NOTE ON TWO DIMENSIONS
------------------------
Two-dimensional LES violates its own cascade assumption -- 2-D turbulence
transfers energy to LARGER scales, so a subgrid model built on a forward cascade
is a category error there.  The validity oracle rejects the combination and says
so with a citation, rather than letting it run and produce plausible fields.  The
honest fix is quasi-3D via spanwise Fourier modes, which is planned.

Author: Ali Malakouti Khah
================================================================================
"""
