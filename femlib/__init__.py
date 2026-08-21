# -*- coding: utf-8 -*-
"""
================================================================================
 femlib -- A MULTI-METHOD FINITE ELEMENT AND FINITE VOLUME CFD LIBRARY
================================================================================

One kernel, many registered modules.  This package replaces the pattern it grew
out of: roughly 67,000 lines across some twenty near-duplicate single-file
solvers, each a full clone of the base solver with one physics extension bolted
on.  Twenty copies of an assembly routine means twenty places for the same bug,
and none of those extensions carried quantitative verification.

HOW THE PACKAGE IS ORGANISED
----------------------------
The top level holds what every method needs; the two discretisations sit in
their own subpackages; physics, turbulence and verification are layered on top.

    fem/            the finite element discretisation
                    elements, assembly, meshing, and the linear/nonlinear drive
    fvm/            the finite volume discretisation
                    face connectivity, and SIMPLE with Rhie-Chow coupling
    physics/        modules layered on a discretisation: scalar transport,
                    multiphase (level set, VOF), compressible, FSI, MHD,
                    porous media, adjoint sensitivity
    turbulence/     the closure ladder, from mixing length to LES
    verification/   the cases with known answers: MMS, channel log law,
                    shock tube, vortex shedding, the compressible limit

    config.py       the VALIDITY ORACLE -- see below
    references.py   one central bibliography; code cites keys, never ad hoc
    gates.py        the gate registry both front ends read
    cli.py          scripting front end;  wizard.py  guided front end
    explain.py      what a model is and why, with citations
    export.py       npz, CSV and VTK output;  results.py  where output goes

TWO LOAD-BEARING IDEAS
----------------------
1.  THE VALIDITY ORACLE.  The option space is roughly 9,000 nominal
    configurations and most are inadmissible.  ``config.py`` classifies one as
    valid, warned or rejected, each verdict carrying a reason and a citation, and
    the front ends run it BEFORE any mesh is built.  A penalty formulation with
    Taylor-Hood elements is a contradiction; steady LES is a category error.  The
    oracle turns that footgun into the project's best teaching surface.

2.  VERIFICATION BEFORE PHYSICS.  Every phase is gated on its own verification
    passing before the next begins, and ``gates.py`` refuses to report success
    unless every module in this package is registered, verified by a benchmark,
    or explicitly declared ungated with a written reason.  That structure exists
    because its absence is what let the older solvers accumulate unverified
    extensions.

THIS FILE IMPORTS NOTHING, DELIBERATELY
---------------------------------------
No convenience re-exports.  The modules here pull in NumPy, SciPy and each
other, and several gates and drivers want one module without paying for the
rest; re-exporting from the package root would make ``import femlib`` load the
whole library.  Import what you need by its full path.

Author: Ali Malakouti Khah
================================================================================
"""
