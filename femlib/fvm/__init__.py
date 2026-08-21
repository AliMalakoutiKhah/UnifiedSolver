# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.fvm -- THE FINITE VOLUME DISCRETISATION
================================================================================

The second discretisation, kept beside the finite element one rather than
grafted into it, so the two can be compared on the same geometry and the same
mesh:

    mesh.py   the face-based connectivity built from a generated mesh: face
              areas and normals, owner/neighbour lists, the vector between cell
              centres, and boundary face tagging.  Verified on the properties
              that make the rest possible -- every cell's face-area vectors must
              sum to zero (a closed control volume) and the cell volumes must sum
              to the analytic domain area.
    core.py   the SIMPLE pressure-velocity coupling with Rhie-Chow face
              interpolation, verified against exact Poiseuille flow.

WHY A FINITE VOLUME PATH AT ALL
-------------------------------
It is what most production CFD actually uses, and having both under one roof
makes the comparison concrete rather than rhetorical: the same benchmark, the
same mesh, two discretisations.  It also makes the finite element method's
properties visible by contrast -- the inf-sup condition is a statement about
mixed FE spaces, whereas the collocated finite volume method needs Rhie-Chow
interpolation to avoid checkerboard pressure for the same underlying reason.

THIS SUBPACKAGE DEPENDS ON fem/, AND THAT IS DELIBERATE
-------------------------------------------------------
``mesh.py`` here builds its face structure from ``femlib.fem.mesh``, reusing the
geometry definitions, the triangulation and the boundary sets rather than
duplicating them.  Two mesh generators would be two places for a domain
definition to live, and they would drift.  The cost is a real fvm -> fem
dependency, which is written plainly rather than disguised behind a
neutral-sounding shared module.

WHAT BIT, AND WHAT THE SIGNATURES WERE
--------------------------------------
Both modules exist in their current form because of bugs whose signatures are
worth remembering.  A sign error in the pressure-correction term doubled the
continuity defect exactly.  Two diffusion-flux errors on triangles made the
error GROW under refinement -- the signature of an inconsistent operator rather
than an inaccurate one, and the reason the non-orthogonal correction is not
optional on an unstructured mesh.  Both gates check convergence under
refinement, not just a single error, because a single number cannot tell those
two failure modes apart.

Author: Ali Malakouti Khah
================================================================================
"""
