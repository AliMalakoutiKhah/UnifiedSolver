# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.fem -- THE FINITE ELEMENT DISCRETISATION
================================================================================

The four modules every finite element computation in this package rests on, in
dependency order:

    elements.py   shape functions, their gradients, and quadrature rules.
                  Five element families (P1, P1b/MINI, P2, Q1, Q2) verified on
                  four properties each, and eight quadrature rules checked
                  against exact monomial integrals.
    mesh.py       geometry definitions and mesh generation for each domain,
                  with grading, quality metrics and boundary sets.  Verified by
                  the strongest cheap check available: the total element area
                  must equal the analytic domain area, for every combination of
                  geometry, mesh type and element.
    assembly.py   the dof maps and the element-to-global assembly kernel,
                  verified against eleven algebraic identities.
    solver.py     the linear and nonlinear drive -- Picard, Newton, the time
                  integrators (backward Euler, BDF2, generalised-alpha), and the
                  direct and Krylov linear solvers.

WHY THIS IS A SUBPACKAGE, AND WHERE THE BOUNDARY FALLS
------------------------------------------------------
Grouping these four separates the DISCRETISATION from what is discretised.
Everything in ``physics/``, ``turbulence/`` and ``verification/`` is written
against this interface and none of it reimplements an element or an assembly
loop -- which is the property the older single-file solvers lacked, and the
reason a bug fixed in the SUPG treatment of one equation is fixed for all of
them.

``mesh.py`` sits here rather than at the top level even though ``fvm`` uses it,
and that placement is the honest one: it generates FEM node and element
connectivity for P1/P2/Q1/Q2 and imports ``elements``.  The finite volume side
reuses the triangulation and builds its own face structure on top, so the
dependency genuinely runs fvm -> fem and is written that way rather than hidden
behind a neutral shared module.

WHAT IS NOT HERE
----------------
``config.py`` (the validity oracle), ``references.py`` and ``gates.py`` stay at
the package root: they describe and check the whole library, including the
finite volume path, and are not part of any one discretisation.

Author: Ali Malakouti Khah
================================================================================
"""
