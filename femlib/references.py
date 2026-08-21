# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.references -- CENTRAL BIBLIOGRAPHY
================================================================================

WHY THIS MODULE EXISTS
----------------------
Every numerical choice in a finite element solver is either (a) derived from a
published result, (b) an engineering choice with no closed-form justification,
or (c) a bug.  Distinguishing the three is the difference between a solver you
can defend and one you merely hope is right.

This module is the single place where the literature lives.  Code elsewhere
cites a short key -- for example ``[ZTN14]`` or ``[Menter94]`` -- rather than
repeating a full citation inline or, worse, asserting a formula with no source
at all.  Two rules follow from that:

  1.  If a formula came from a book or paper, the code that implements it names
      the key AND the section/equation number.
  2.  If a formula did NOT come from the literature -- an adaptive schedule, a
      numerical floor, a heuristic tolerance -- the code says so explicitly and
      calls it an engineering choice.  Silently presenting an invention as
      textbook practice is the failure mode this module is designed to prevent.

Use ``cite("ZTN14")`` to get a formatted string, or ``bibliography()`` to print
the whole list (the run header does this so every log is self-documenting).

STRUCTURE
---------
Entries are grouped by the part of the solver they support, because that is how
you will look them up:

    FEM_FOUNDATIONS   general finite element method, elements, quadrature
    INCOMPRESSIBLE    weak forms, penalty / mixed methods, inf-sup
    STABILIZATION     SUPG, PSPG, GLS, VMS, discontinuity capturing
    TIME_INTEGRATION  implicit schemes, pseudo-transient continuation
    NONLINEAR         Picard, Newton, relaxation, continuation
    TURBULENCE_RANS   mixing length, Spalart-Allmaras, k-epsilon, k-omega SST
    TURBULENCE_LES    Smagorinsky, dynamic procedure, WALE, VMS-LES, DES
    MULTIPHASE        level-set, VOF, surface tension, rising-bubble benchmark
    COMPRESSIBLE      artificial compressibility, low-Mach, conservative form
    SCALAR_TRANSPORT  heat transfer, species, reaction
    FSI               fluid-structure interaction, vortex-induced vibration
    MHD               magnetohydrodynamics
    ADJOINT           sensitivity analysis, optimisation
    MESHING           Delaunay triangulation, mesh quality
    VERIFICATION      MMS, benchmarks, Richardson extrapolation, V&V practice
    LINEAR_ALGEBRA    sparse direct and iterative solvers, preconditioning

Author: Ali Malakouti Khah
================================================================================
"""

import os
import re

# =============================================================================
#  BIBLIOGRAPHY ENTRIES
# =============================================================================
#  Each entry: key -> (full citation, note on what we actually use it for).
#  The note matters more than the citation: it records WHY the reference is in
#  the solver, so a later reader can check the claim rather than trust it.
# -----------------------------------------------------------------------------

FEM_FOUNDATIONS = {
    "Hutton04": (
        "Hutton, D. V. (2004). Fundamentals of Finite Element Analysis. "
        "McGraw-Hill.",
        "Q1 shape functions, isoparametric mapping, Gauss quadrature, "
        "assembly by superposition, Dirichlet elimination. The notational "
        "backbone of the original solver in this project.",
    ),
    "ZienkiewiczV1": (
        "Zienkiewicz, O. C., Taylor, R. L. & Zhu, J. Z. (2013). The Finite "
        "Element Method: Its Basis and Fundamentals (7th ed.). "
        "Butterworth-Heinemann.",
        "Element families, convergence requirements (completeness and "
        "compatibility), patch test, superconvergent gradient recovery.",
    ),
    "Bathe96": (
        "Bathe, K.-J. (1996). Finite Element Procedures. Prentice-Hall.",
        "Isoparametric element theory, numerical integration orders, and the "
        "distinction between full and reduced integration.",
    ),
    "Reddy19": (
        "Reddy, J. N. (2019). Introduction to the Finite Element Method "
        "(4th ed.). McGraw-Hill.",
        "Weak-form derivations, weighted-residual framework, element "
        "interpolation theory.",
    ),
}

INCOMPRESSIBLE = {
    "ZTN14": (
        "Zienkiewicz, O. C., Taylor, R. L. & Nithiarasu, P. (2014). The Finite "
        "Element Method for Fluid Dynamics (7th ed.). Butterworth-Heinemann.",
        "Primary reference for incompressible FEM. Ch. 4: penalty method with "
        "lambda = (1e7..1e8)*mu (Eq. 4.32), reduced-integration equivalence to "
        "the mixed form, stable velocity-pressure pairs (Fig. 4.20). Ch. 3: the "
        "characteristic-based split (CBS) algorithm.",
    ),
    "ReddyGartling10": (
        "Reddy, J. N. & Gartling, D. K. (2010). The Finite Element Method in "
        "Heat Transfer and Fluid Dynamics (3rd ed.). CRC Press.",
        "Penalty formulation and selective reduced integration (locking and "
        "its cure), pressure recovery at reduced points, drag/lift by "
        "consistent surface traction (Eqs. 4.5.20-4.5.24), wall-shear "
        "reattachment detection, benchmark reference values.",
    ),
    "GreshoSani00": (
        "Gresho, P. M. & Sani, R. L. (2000). Incompressible Flow and the "
        "Finite Element Method. Wiley.",
        "Authoritative treatment of the inf-sup (LBB) condition, spurious "
        "pressure modes and the checkerboard mode, and the outflow "
        "('do-nothing') boundary condition. Cited for WHY Q1/Q1 and Q1/P0 "
        "need stabilisation.",
    ),
    "Brezzi91": (
        "Brezzi, F. & Fortin, M. (1991). Mixed and Hybrid Finite Element "
        "Methods. Springer.",
        "The mathematical statement and proof of the inf-sup condition, and "
        "the abstract theory of mixed methods that says which "
        "velocity-pressure pairs are admissible. The authority behind the "
        "oracle's inf-sup rule.",
    ),
    "Elman14": (
        "Elman, H. C., Silvester, D. J. & Wathen, A. J. (2014). Finite "
        "Elements and Fast Iterative Solvers (2nd ed.). Oxford University "
        "Press.",
        "Saddle-point structure of the mixed problem, inf-sup constants for "
        "specific element pairs, and block preconditioning.",
    ),
    "ArnoldBrezziFortin84": (
        "Arnold, D. N., Brezzi, F. & Fortin, M. (1984). A stable finite "
        "element for the Stokes equations. Calcolo, 21(4), 337-344.",
        "The MINI element: linear velocity enriched with an interior bubble, "
        "linear pressure. The proof that the bubble enrichment restores "
        "inf-sup stability on the cheapest triangular pair, which is why "
        "P1b/P1 is offered alongside Taylor-Hood.",
    ),
    "TaylorHood73": (
        "Taylor, C. & Hood, P. (1973). A numerical solution of the "
        "Navier-Stokes equations using the finite element technique. "
        "Computers & Fluids, 1(1), 73-100.",
        "Original Taylor-Hood Q2/Q1 element pair: the canonical inf-sup-stable "
        "choice, and the alternative recommended wherever the penalty "
        "formulation's pressure is untrustworthy.",
    ),
    "Chorin68": (
        "Chorin, A. J. (1968). Numerical solution of the Navier-Stokes "
        "equations. Mathematics of Computation, 22(104), 745-762.",
        "Projection / fractional-step method: pressure Poisson equation and "
        "the velocity correction step.",
    ),
}

STABILIZATION = {
    "BrooksHughes82": (
        "Brooks, A. N. & Hughes, T. J. R. (1982). Streamline upwind/"
        "Petrov-Galerkin formulations for convection dominated flows with "
        "particular emphasis on the incompressible Navier-Stokes equations. "
        "Computer Methods in Applied Mechanics and Engineering, 32, 199-259.",
        "The origin of SUPG. Weighting function W = N + tau*(u.grad N), "
        "consistency of the method, and the element Peclet number criterion.",
    ),
    "HughesFranca86": (
        "Hughes, T. J. R., Franca, L. P. & Balestra, M. (1986). A new finite "
        "element formulation for computational fluid dynamics: V. Circumventing "
        "the Babuska-Brezzi condition. Computer Methods in Applied Mechanics "
        "and Engineering, 59, 85-99.",
        "PSPG: pressure-stabilising Petrov-Galerkin. This is what legitimises "
        "equal-order Q1/Q1 velocity-pressure interpolation.",
    ),
    "Tezduyar92": (
        "Tezduyar, T. E. (1992). Stabilized finite element formulations for "
        "incompressible flow computations. Advances in Applied Mechanics, "
        "28, 1-44.",
        "The multiscale tau used throughout this project: "
        "tau = [(2|u|/h)^2 + (4 nu/h^2)^2 + (2/dt)^2]^(-1/2), and the "
        "streamline element length h = 2/sum|s.grad N_a|.",
    ),
    "TezduyarOsawa00": (
        "Tezduyar, T. E. & Osawa, Y. (2000). Finite element stabilization "
        "parameters computed from element matrices and vectors. Computer "
        "Methods in Applied Mechanics and Engineering, 190, 411-430.",
        "Alternative tau definitions computed directly from element matrices; "
        "useful when the element is badly stretched and h is ambiguous.",
    ),
    "HughesMallet86": (
        "Hughes, T. J. R. & Mallet, M. (1986). A new finite element "
        "formulation for computational fluid dynamics: III. The generalized "
        "streamline operator for multidimensional advective-diffusive systems. "
        "Computer Methods in Applied Mechanics and Engineering, 58, 305-328.",
        "GLS (Galerkin/least-squares) and the generalised streamline operator.",
    ),
    "Hughes95": (
        "Hughes, T. J. R. (1995). Multiscale phenomena: Green's functions, the "
        "Dirichlet-to-Neumann formulation, subgrid scale models, bubbles and "
        "the origins of stabilized methods. Computer Methods in Applied "
        "Mechanics and Engineering, 127, 387-401.",
        "The variational multiscale (VMS) framework: stabilisation reinterpreted "
        "as a subgrid-scale model. The theoretical basis for VMS-LES.",
    ),
    "Codina93": (
        "Codina, R. (1993). A discontinuity-capturing crosswind-dissipation for "
        "the finite element solution of the convection-diffusion equation. "
        "Computer Methods in Applied Mechanics and Engineering, 110, 325-342.",
        "Discontinuity-capturing (crosswind) operator, used for sharp scalar "
        "fronts in the species-transport and level-set modules.",
    ),
    "DoneaHuerta03": (
        "Donea, J. & Huerta, A. (2003). Finite Element Methods for Flow "
        "Problems. Wiley.",
        "Comprehensive treatment of stabilised methods, time integration for "
        "flow problems, and the ALE formulation used by the FSI module.",
    ),
    "OlshanskiiReusken04": (
        "Olshanskii, M. A. & Reusken, A. (2004). Grad-div stabilization for "
        "Stokes equations. Mathematics of Computation, 73(248), 1699-1718.",
        "The analysis of gamma*(div u, div v) as a stabilisation rather than a "
        "penalty: it is consistent (the term vanishes on the exact "
        "divergence-free solution) and it improves the constant multiplying the "
        "pressure error in the velocity estimate. Cited by "
        "assembly.grad_div_matrix, which measures both properties.",
    ),
    "John17": (
        "John, V., Linke, A., Merdon, C., Neilan, M. & Rebholz, L. G. (2017). "
        "On the divergence constraint in mixed finite element methods for "
        "incompressible flows. SIAM Review, 59(3), 492-544.",
        "Why a mixed method's velocity error carries a term proportional to the "
        "pressure error divided by the viscosity -- the pressure-robustness "
        "argument. This is the reason grad-div matters most where a "
        "surface-tension jump meets a small viscosity, i.e. the multiphase case.",
    ),
}

TIME_INTEGRATION = {
    "KellyKeyes98": (
        "Kelley, C. T. & Keyes, D. E. (1998). Convergence analysis of "
        "pseudo-transient continuation. SIAM Journal on Numerical Analysis, "
        "35(2), 508-523.",
        "Pseudo-transient continuation as a globalisation strategy, and the "
        "conditions under which the pseudo-time step may be grown.",
    ),
    "Jansen00": (
        "Jansen, K. E., Whiting, C. H. & Hulbert, G. M. (2000). A generalized-"
        "alpha method for integrating the filtered Navier-Stokes equations with "
        "a stabilized finite element method. Computer Methods in Applied "
        "Mechanics and Engineering, 190, 305-319.",
        "Generalised-alpha time integration: second-order accurate with "
        "controllable high-frequency damping, the preferred scheme for LES.",
    ),
    "Gresho90": (
        "Gresho, P. M. (1990). On the theory of semi-implicit projection "
        "methods for viscous incompressible flow. International Journal for "
        "Numerical Methods in Fluids, 11, 587-620.",
        "Consistent versus lumped mass in transient flow, and why lumping "
        "damps the vortex shedding an unsteady computation exists to capture.",
    ),
    "Newmark59": (
        "Newmark, N. M. (1959). A method of computation for structural "
        "dynamics. Journal of the Engineering Mechanics Division, ASCE, "
        "85(EM3), 67-94.",
        "The Newmark-beta family for second-order structural dynamics; the "
        "average-acceleration member (beta=1/4, gamma=1/2) integrates the "
        "spring-mounted cylinder in the FSI module.",
    ),
    "ChungHulbert93": (
        "Chung, J. & Hulbert, G. M. (1993). A time integration algorithm for "
        "structural dynamics with improved numerical dissipation: the "
        "generalized-alpha method. Journal of Applied Mechanics, 60, 371-375.",
        "Generalised-alpha for STRUCTURES (as distinct from [Jansen00] for the "
        "filtered flow equations): second-order with a user-set spectral radius "
        "controlling high-frequency dissipation.",
    ),
}

NONLINEAR = {
    "Kelley95": (
        "Kelley, C. T. (1995). Iterative Methods for Linear and Nonlinear "
        "Equations. SIAM.",
        "Newton and inexact-Newton methods, line search, and the theoretical "
        "contrast with fixed-point (Picard) iteration.",
    ),
    "Deuflhard11": (
        "Deuflhard, P. (2011). Newton Methods for Nonlinear Problems: Affine "
        "Invariance and Adaptive Algorithms. Springer.",
        "Affine-invariant damping strategies; the rigorous counterpart to the "
        "heuristic adaptive relaxation used here.",
    ),
}

TURBULENCE_RANS = {
    "Prandtl25": (
        "Prandtl, L. (1925). Uber die ausgebildete Turbulenz. Zeitschrift fur "
        "Angewandte Mathematik und Mechanik, 5, 136-139.",
        "The mixing-length hypothesis: the original algebraic eddy-viscosity "
        "model, included here as the pedagogical starting point.",
    ),
    "SpalartAllmaras94": (
        "Spalart, P. R. & Allmaras, S. R. (1994). A one-equation turbulence "
        "model for aerodynamic flows. La Recherche Aerospatiale, 1, 5-21.",
        "The SA model: transport equation for nu_tilde, the f_v1/f_v2/f_w "
        "functions, and the closure constants including "
        "c_w1 = c_b1/kappa^2 + (1+c_b2)/sigma -- an identity that must hold "
        "exactly for the model to reproduce the log layer.",
    ),
    "Allmaras12": (
        "Allmaras, S. R., Johnson, F. T. & Spalart, P. R. (2012). "
        "Modifications and clarifications for the implementation of the "
        "Spalart-Allmaras turbulence model. ICCFD7-1902.",
        "The SA-neg variant: robust behaviour when nu_tilde undershoots to "
        "negative values, plus implementation clarifications.",
    ),
    "LaunderSpalding74": (
        "Launder, B. E. & Spalding, D. B. (1974). The numerical computation of "
        "turbulent flows. Computer Methods in Applied Mechanics and "
        "Engineering, 3, 269-289.",
        "Standard k-epsilon model and its constants; also the source of the "
        "classical wall-function treatment.",
    ),
    "Wilcox88": (
        "Wilcox, D. C. (1988). Reassessment of the scale-determining equation "
        "for advanced turbulence models. AIAA Journal, 26(11), 1299-1310.",
        "The k-omega model: accurate near walls and integrable to the wall, "
        "but sensitive to the free-stream omega -- the flaw SST repairs.",
    ),
    "Menter94": (
        "Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models "
        "for engineering applications. AIAA Journal, 32(8), 1598-1605.",
        "The k-omega SST model: F1 blending of the inner k-omega and outer "
        "k-epsilon constant sets, the F2 shear-stress limiter, the "
        "cross-diffusion term, and the mesh-dependent wall condition "
        "omega_wall = 60 nu/(beta1 d1^2).",
    ),
    "Menter03": (
        "Menter, F. R., Kuntz, M. & Langtry, R. (2003). Ten years of "
        "industrial experience with the SST turbulence model. In Turbulence, "
        "Heat and Mass Transfer 4, Begell House, 625-632.",
        "The revised SST formulation, the production limiter "
        "P_k <= 10 beta* k omega, and practical implementation guidance.",
    ),
    "Wilcox06": (
        "Wilcox, D. C. (2006). Turbulence Modeling for CFD (3rd ed.). "
        "DCW Industries.",
        "Standard textbook treatment of RANS closures, wall functions, and "
        "the log law u+ = (1/kappa) ln y+ + B with kappa ~ 0.41, B ~ 5.2.",
    ),
    "Pope00": (
        "Pope, S. B. (2000). Turbulent Flows. Cambridge University Press.",
        "Turbulence theory: Reynolds averaging and the closure problem, the "
        "Boussinesq hypothesis and its limits, the law of the wall, and the "
        "energy cascade.",
    ),
    "NASA_TMR": (
        "NASA Langley Research Center. Turbulence Modeling Resource. "
        "https://turbmodels.larc.nasa.gov",
        "Authoritative model specifications and verification cases; used to "
        "cross-check the SA and SST constants term by term.",
    ),
}

TURBULENCE_LES = {
    "Smagorinsky63": (
        "Smagorinsky, J. (1963). General circulation experiments with the "
        "primitive equations: I. The basic experiment. Monthly Weather Review, "
        "91(3), 99-164.",
        "The original subgrid-scale eddy-viscosity model: "
        "nu_sgs = (C_s Delta)^2 |S|.",
    ),
    "Germano91": (
        "Germano, M., Piomelli, U., Moin, P. & Cabot, W. H. (1991). A dynamic "
        "subgrid-scale eddy viscosity model. Physics of Fluids A, 3(7), "
        "1760-1765.",
        "The dynamic procedure: C_s computed from the resolved field by a test "
        "filter and the Germano identity, removing the tuned constant.",
    ),
    "Lilly92": (
        "Lilly, D. K. (1992). A proposed modification of the Germano subgrid-"
        "scale closure method. Physics of Fluids A, 4(3), 633-635.",
        "Least-squares contraction of the Germano identity, the form actually "
        "used in practice.",
    ),
    #  Lilly67, VanDriest56 and Vreman04 were cited by turbulence/les.py before
    #  they existed here: the LES module implements all three and the citations
    #  resolved to nothing.
    "Lilly67": (
        "Lilly, D. K. (1967). The representation of small-scale turbulence in "
        "numerical simulation experiments. In Proceedings of the IBM "
        "Scientific Computing Symposium on Environmental Sciences, 195-210.",
        "The C_s = 0.17 calibration of the Smagorinsky constant from the "
        "inertial-range spectrum of isotropic turbulence. This solver uses "
        "0.17 as the default and documents the reduction to ~0.1 that shear "
        "flows usually require, rather than applying it silently.",
    ),
    "VanDriest56": (
        "van Driest, E. R. (1956). On turbulent flow near a wall. Journal of "
        "the Aeronautical Sciences, 23(11), 1007-1011.",
        "The exponential near-wall damping function 1 - exp(-y+/A+) with "
        "A+ = 26, used both by the algebraic mixing-length closure and by the "
        "damped Smagorinsky variant. Needed because Smagorinsky's eddy "
        "viscosity does not vanish at a wall on its own.",
    ),
    "Vreman04": (
        "Vreman, A. W. (2004). An eddy-viscosity subgrid-scale model for "
        "turbulent shear flow: algebraic theory and applications. Physics of "
        "Fluids, 16(10), 3670-3681.",
        "The Vreman model implemented here: built from the invariants of the "
        "gradient tensor so that it vanishes in many laminar flows, which "
        "Smagorinsky does not. Default constant C = 2.5 C_s^2.",
    ),
    "NicoudDucros99": (
        "Nicoud, F. & Ducros, F. (1999). Subgrid-scale stress modelling based "
        "on the square of the velocity gradient tensor. Flow, Turbulence and "
        "Combustion, 62, 183-200.",
        "The WALE model: correct O(y^3) near-wall asymptotics for the eddy "
        "viscosity with no dynamic procedure and no wall damping function.",
    ),
    "Bazilevs07": (
        "Bazilevs, Y., Calo, V. M., Cottrell, J. A., Hughes, T. J. R., Reali, "
        "A. & Scovazzi, G. (2007). Variational multiscale residual-based "
        "turbulence modeling for large eddy simulation of incompressible flows. "
        "Computer Methods in Applied Mechanics and Engineering, 197, 173-201.",
        "Residual-based VMS-LES: the subgrid model derived from the same "
        "variational principle as the stabilisation. The recommended LES route "
        "for a stabilised finite element solver.",
    ),
    "Spalart97": (
        "Spalart, P. R., Jou, W.-H., Strelets, M. & Allmaras, S. R. (1997). "
        "Comments on the feasibility of LES for wings, and on a hybrid "
        "RANS/LES approach. In Advances in DNS/LES, Greyden Press.",
        "The original detached-eddy simulation concept: RANS near walls, LES "
        "away from them, switched by the local grid spacing.",
    ),
    "Spalart06": (
        "Spalart, P. R., Deck, S., Shur, M. L., Squires, K. D., Strelets, M. K. "
        "& Travin, A. (2006). A new version of detached-eddy simulation, "
        "resistant to ambiguous grid densities. Theoretical and Computational "
        "Fluid Dynamics, 20, 181-195.",
        "DDES: the shielding function that prevents grid-induced separation, "
        "which is the defect of the original DES formulation.",
    ),
    "Sagaut06": (
        "Sagaut, P. (2006). Large Eddy Simulation for Incompressible Flows "
        "(3rd ed.). Springer.",
        "Systematic treatment of LES filtering, subgrid modelling, and "
        "numerical/modelling error interaction.",
    ),
    "Kraichnan67": (
        "Kraichnan, R. H. (1967). Inertial ranges in two-dimensional "
        "turbulence. Physics of Fluids, 10(7), 1417-1423.",
        "CRITICAL CAVEAT for this solver: two-dimensional turbulence has an "
        "INVERSE energy cascade (energy to large scales, enstrophy to small), "
        "opposite to the three-dimensional forward cascade that every SGS model "
        "above assumes. A 2-D LES computation is therefore a numerics "
        "demonstration, NOT a turbulence prediction. The solver states this at "
        "run time rather than leaving it to a footnote.",
    ),
}

MULTIPHASE = {
    "OsherSethian88": (
        "Osher, S. & Sethian, J. A. (1988). Fronts propagating with "
        "curvature-dependent speed: algorithms based on Hamilton-Jacobi "
        "formulations. Journal of Computational Physics, 79, 12-49.",
        "The level-set method: interface as the zero contour of a smooth "
        "signed-distance function.",
    ),
    "Sussman94": (
        "Sussman, M., Smereka, P. & Osher, S. (1994). A level set approach for "
        "computing solutions to incompressible two-phase flow. Journal of "
        "Computational Physics, 114, 146-159.",
        "Level-set for two-phase flow, and the reinitialisation procedure that "
        "restores the signed-distance property.",
    ),
    #  Ubbink99 and Rusche02 were cited by physics/vof.py before they existed
    #  here.  The interface-compression term this solver implements -- and
    #  measures as unstable, defaulting c_alpha to 0 -- comes from them.
    "Ubbink99": (
        "Ubbink, O. & Issa, R. I. (1999). A method for capturing sharp fluid "
        "interfaces on arbitrary meshes. Journal of Computational Physics, "
        "153(1), 26-50.",
        "Compressive differencing for sharp interfaces on unstructured meshes "
        "(the CICSAM family), the algebraic alternative to geometric "
        "reconstruction that this module follows.",
    ),
    "Rusche02": (
        "Rusche, H. (2002). Computational fluid dynamics of dispersed two-"
        "phase flows at high phase fractions. PhD thesis, Imperial College "
        "London.",
        "The interface-compression form div[alpha(1-alpha) c_alpha |u| n] used "
        "here. NOTE that this solver measures c_alpha > 0 as unstable in its "
        "discretisation and therefore defaults it to zero -- the reference is "
        "the source of the term, not a warrant that it works here.",
    ),
    #  These three were cited by physics/vof.py before they existed here.  The
    #  flux-corrected-transport implementation rests on them entirely, so the
    #  citations mattered and resolved to nothing.
    "Zalesak79": (
        "Zalesak, S. T. (1979). Fully multidimensional flux-corrected "
        "transport algorithms for fluids. Journal of Computational Physics, "
        "31(3), 335-362.",
        "The limiter this solver implements: the node-wise P+/P-/Q+/Q-/R+/R- "
        "construction that bounds the corrected solution, and the rotating "
        "slotted-disk test used as the VOF benchmark. Zalesak states the "
        "bounds over BOTH the low-order and the old solution -- taking them "
        "over one level alone is provably bounded per step yet drifts.",
    ),
    "Kuzmin04": (
        "Kuzmin, D. & Turek, S. (2004). High-resolution FEM-TVD schemes based "
        "on a fully multidimensional flux limiter. Journal of Computational "
        "Physics, 198(1), 131-158.",
        "Algebraic flux correction for finite elements: the discrete "
        "upwinding operator d_ij = max(0, -k_ij, -k_ji), the antidiffusive "
        "flux decomposition, and why the low-order predictor must use a "
        "lumped mass matrix.",
    ),
    "BorisBook73": (
        "Boris, J. P. & Book, D. L. (1973). Flux-corrected transport I: "
        "SHASTA, a fluid transport algorithm that works. Journal of "
        "Computational Physics, 11(1), 38-69.",
        "The original flux-corrected transport idea: blend a bounded "
        "low-order flux with a high-order one, limited so that no new extrema "
        "are created. The ancestor of the FEM-FCT step in physics/vof.py.",
    ),
    "Olsson05": (
        "Olsson, E. & Kreiss, G. (2005). A conservative level set method for "
        "two phase flow. Journal of Computational Physics, 210, 225-246.",
        "Conservative level set: a hyperbolic-tangent profile with a "
        "compressive flux, which fixes the mass loss of the classical method.",
    ),
    "BankRose85": (
        "Bank, R. E., Coughran, W. M., Fichtner, W., Grosse, E. H., Rose, D. J. "
        "& Smith, R. K. (1985). Transient simulation of silicon devices and "
        "circuits. IEEE Transactions on Electron Devices, 32(10), 1992-2007.",
        "The origin of TR-BDF2: a trapezoidal step to t + gamma*dt composed with "
        "a BDF2 step to t + dt, with gamma = 2 - sqrt(2) chosen so that both "
        "implicit stages share a diagonal coefficient and therefore ONE matrix "
        "factorisation. Implemented in femlib/timestep.py as the adaptive scheme "
        "for droplet runs, where pinch-off is a violent transient inside a slow "
        "run.",
    ),
    "HoseaShampine96": (
        "Hosea, M. E. & Shampine, L. F. (1996). Analysis and implementation of "
        "TR-BDF2. Applied Numerical Mathematics, 20(1-2), 21-37.",
        "TR-BDF2 recast as a stiffly-accurate ESDIRK, with the embedded "
        "third-order estimator this project uses for step control, and the "
        "FILTER applied to that estimate. The filter is not optional: MEASURED on "
        "u' = z u at z = -1e12, the raw estimate reads 4.7e+11 against a true "
        "local error of 4.8e-12, while the filtered one saturates at 1.609. An "
        "unfiltered controller would reject every step of a stiff problem.",
    ),
    "HairerWanner96": (
        "Hairer, E. & Wanner, G. (1996). Solving Ordinary Differential "
        "Equations II: Stiff and Differential-Algebraic Problems (2nd ed.). "
        "Springer.",
        "Order conditions for implicit Runge-Kutta schemes, the definitions of "
        "A- and L-stability, and the theory of step-size control. The reference "
        "for why L-stability (R(inf) = 0) rather than mere A-stability is what a "
        "surface-tension-driven problem needs: the stiff capillary modes must be "
        "annihilated, not just left bounded.",
    ),
    "Soderlind03": (
        "Soderlind, G. (2003). Digital filters in adaptive time-stepping. ACM "
        "Transactions on Mathematical Software, 29(1), 1-26.",
        "Step-size selection treated as a control problem. The source of the PI "
        "controller in femlib/timestep.py and of the argument that the classical "
        "purely proportional law RINGS. Note what this project measured rather "
        "than assumed: on its own test problems the integral term is smoother in "
        "most cases but costs a comparable number of rejections, so PI is kept on "
        "the theoretical argument and that is labelled as a reason, not a result.",
    ),
    "Dziuk91": (
        "Dziuk, G. (1991). An algorithm for evolutionary surfaces. Numerische "
        "Mathematik, 58(1), 603-611.",
        "The identity this project's Laplace-Beltrami surface tension rests on: "
        "Delta_Gamma id = kappa n, so the mean-curvature vector is obtained by "
        "differentiating the IDENTITY MAP on the interface rather than by "
        "computing a curvature. Integrating the weak form by parts then needs "
        "only the interface position and the test function's arclength "
        "derivative -- which is what removes curvature error from the force.",
    ),
    "Bansch01": (
        "Baensch, E. (2001). Finite element discretization of the Navier-Stokes "
        "equations with a free capillary surface. Numerische Mathematik, 88(2), "
        "203-235.",
        "The SEMI-IMPLICIT form: substituting id^{n+1} = id^n + dt u^{n+1} into "
        "the Laplace-Beltrami force yields a symmetric positive-definite "
        "stiffness on the interface, added to the momentum matrix scaled by dt. "
        "Note it is NOT the Hessian of the surface energy -- freezing the metric "
        "at t_n retains a tangential term the Hessian omits, and that term is "
        "what makes the operator definite rather than merely semi-definite. "
        "Verified as an identity in physics/surface_tension.py gate 4.",
    ),
    "Hysing06": (
        "Hysing, S. (2006). A new implicit surface tension implementation for "
        "interfacial flows. International Journal for Numerical Methods in "
        "Fluids, 51(6), 659-672.",
        "The implicit treatment argued from the TIME STEP: an explicit surface "
        "force is restricted by the capillary wave limit "
        "dt < sqrt(rho h^3/(2 pi sigma)), which tightens as h^{3/2} and is what "
        "makes a refined droplet run unaffordable. Same author as the rising "
        "bubble benchmark [Hysing09], different problem.",
    ),
    "GrossReusken11": (
        "Gross, S. & Reusken, A. (2011). Numerical Methods for Two-Phase "
        "Incompressible Flows. Springer Series in Computational Mathematics 40.",
        "The systematic treatment of two-phase finite elements: Laplace-Beltrami "
        "surface tension, and the reason a standard pressure space leaves a "
        "residual spurious current -- P1 cannot be discontinuous across a line "
        "cutting an element interior, so the force cannot be balanced there. The "
        "cure is an ENRICHED (XFEM / ghost-fluid) pressure space, not a better "
        "curvature. This is the reference for the next multiphase item.",
    ),
    "Ausas10": (
        "Ausas, R. F., Sousa, F. S. & Buscaglia, G. C. (2010). An improved "
        "finite element space for discontinuous pressures. Computer Methods in "
        "Applied Mechanics and Engineering, 199(17-20), 1019-1031.",
        "The SHIFTED NODAL enrichment psi_a = N_a (H - H_a) used in "
        "physics/cutfem.py, and the argument for it over one constant per cut "
        "element: the enrichment must vanish at the nodes so the unenriched "
        "nodal interpolation is untouched, while still being able to hold a "
        "constant jump exactly. An element-constant enrichment cannot -- it "
        "would force every node of a cut element to carry the outside value "
        "while nodes shared with an interior element need the inside one.",
    ),
    "Burman15": (
        "Burman, E., Claus, S., Hansbo, P., Larson, M. G. & Massing, A. (2015). "
        "CutFEM: discretizing geometry and partial differential equations. "
        "International Journal for Numerical Methods in Engineering, 104(7), "
        "472-501.",
        "The unfitted-interface framework, and specifically the SMALL-CUT "
        "conditioning problem that physics/cutfem.py guards against: when an "
        "element is sliced so that almost all its area lies on one side, the "
        "enrichment degree of freedom has almost no support and the augmented "
        "saddle system is arbitrarily ill-conditioned depending on where the "
        "interface happens to fall relative to the mesh. The remedies are a "
        "ghost-penalty term or dropping the offending unknowns; this project "
        "takes the second because it introduces no new parameter beyond a "
        "threshold. Measured necessity: without the guard the static drop "
        "returns NaN at h = 0.05 while solving cleanly at h = 0.04 and 0.03.",
    ),
    "Rudman97": (
        "Rudman, M. (1997). A volume-tracking method for incompressible "
        "multifluid flows with large density variations. International Journal "
        "for Numerical Methods in Fluids, 28(2), 357-378.",
        "The original demonstration that an inconsistent mass-momentum pair "
        "fails at large density ratio: if the density advanced for the mass "
        "equation is not the density the momentum flux uses, momentum is created "
        "at the interface. Cited in physics/mass_momentum.py -- and note the "
        "mechanism there is a FINITE-VOLUME one (mass and momentum reconstructed "
        "on different control volumes). This project MEASURED the ratio "
        "dependence on its mixed finite element discretisation and found it "
        "absent: the free-stream error moves 1.04x across a 1000x ratio, because "
        "the residual and the inverse mass matrix carry the same factor of rho "
        "and it cancels. The argument for consistency here is convergence, not "
        "the density ratio.",
    ),
    "GhodsHerrmann13": (
        "Ghods, S. & Herrmann, M. (2013). A consistent rescaled momentum "
        "transport method for simulating large density ratio incompressible "
        "multiphase flows using level set methods. Physica Scripta, 88, 018003.",
        "Consistent mass and momentum fluxes on a staggered grid: the momentum "
        "control volume is rescaled so that the mass flux entering it is exactly "
        "the one used to advance the density. The staggered arrangement is what "
        "makes the construction natural there and is not available on the "
        "unstructured triangulation used here, where the equivalent statement is "
        "an operator identity between the density transport and the "
        "divergence-form convection -- verified in physics/mass_momentum.py "
        "gate 2.",
    ),
    "OwkesDesjardins17": (
        "Owkes, M. & Desjardins, O. (2017). A mass and momentum conserving "
        "unsplit semi-Lagrangian framework for simulating multiphase flows. "
        "Journal of Computational Physics, 332, 21-46.",
        "Discrete conservation and consistency achieved together, by "
        "constructing the momentum flux from the same geometric transport used "
        "for the volume fraction. The reason this project cannot simply follow "
        "it: that construction relies on a discretely divergence-free cell "
        "velocity, whereas Taylor-Hood is divergence-free tested against the "
        "PRESSURE space only. That gap is exactly the residual defect measured "
        "as invariant (C).",
    ),
    "Nangia19": (
        "Nangia, N., Griffith, B. E., Patankar, N. A. & Bhalla, A. P. S. (2019). "
        "A robust incompressible Navier-Stokes solver for high density ratio "
        "multiphase flows. Journal of Computational Physics, 390, 548-594.",
        "States the consistency requirement in the direction this project "
        "follows: the density used by the momentum equation must be advanced by "
        "the discrete mass equation IMPLIED BY THE MOMENTUM OPERATOR, rather "
        "than the momentum operator being fitted to an independently advected "
        "interface. That is what physics/mass_momentum.density_step does, and it "
        "is why the consistent scheme's density is deliberately NOT the level "
        "set's density.",
    ),
    "Fedkiw99": (
        "Fedkiw, R. P., Aslam, T., Merriman, B. & Osher, S. (1999). A "
        "non-oscillatory Eulerian approach to interfaces in multimaterial flows "
        "(the ghost fluid method). Journal of Computational Physics, 152(2), "
        "457-492.",
        "The GHOST-FLUID alternative to an enriched space, cited in "
        "physics/cutfem.py for contrast. Instead of adding unknowns that can "
        "hold the jump, it populates each side with extrapolated ghost values "
        "that carry the jump condition, so the discretisation on either side "
        "never sees a discontinuity. It is the natural choice on a structured "
        "finite-difference grid, where extrapolation along a coordinate "
        "direction is cheap; on an unstructured triangulation the enrichment is "
        "the easier construction, which is why this project takes that route.",
    ),
    "CliftGraceWeber78": (
        "Clift, R., Grace, J. R. & Weber, M. E. (1978). Bubbles, Drops, and "
        "Particles. Academic Press.",
        "Drag correlations and terminal-velocity data for bubbles, drops and "
        "rigid particles across regimes, plus the shape regime map. The "
        "reference for the drag law a Lagrangian particle tracker would need, "
        "and the source of the independent terminal-velocity check on a rising "
        "bubble.",
    ),
    "StoneLeal90": (
        "Stone, H. A. & Leal, L. G. (1990). The effects of surfactants on drop "
        "deformation and breakup. Journal of Fluid Mechanics, 220, 161-186.",
        "Surfactant transport on a deforming drop, and the regimes in which the "
        "Marangoni stress rather than the reduced mean surface tension controls "
        "the deformation. The physical motivation for physics/surfactant.py: a "
        "surfactant does two things, and a solver that only lowered sigma "
        "uniformly would capture the weaker of them.",
    ),
    "Stone90": (
        "Stone, H. A. (1990). A simple derivation of the time-dependent "
        "convective-diffusion equation for surfactant transport along a "
        "deforming interface. Physics of Fluids A, 2(1), 111-112.",
        "The interface transport equation in the form used here, including the "
        "STRETCHING term: a surfactant concentrates where the interface is "
        "compressed, so the conserved quantity is INT Gamma ds and not Gamma "
        "itself. physics/surfactant.py verifies that conservation as an identity "
        "(1^T K = 0 to 8e-17, hence total surfactant conserved to 1e-15 under "
        "diffusion) rather than as a convergent quantity.",
    ),
    "Xu06": (
        "Xu, J.-J., Li, Z., Lowengrub, J. & Zhao, H. (2006). A level-set method "
        "for interfacial flows with surfactant. Journal of Computational "
        "Physics, 212(2), 590-616.",
        "A level-set treatment of surfactant, with the equation of state and the "
        "coupling into the surface force -- the same combination "
        "physics/surfactant.py implements, but reached differently: here the "
        "surfactant lives on the reconstructed contour as an ordinary P1 field on "
        "a 1-D mesh, so the surface mass and stiffness matrices are the closed "
        "forms for a straight chord and carry NO quadrature error, leaving the "
        "O(h^2) polygonal approximation of the curve as the only geometric error.",
    ),
    "MuradogluTryggvason08": (
        "Muradoglu, M. & Tryggvason, G. (2008). A front-tracking method for "
        "computation of interfacial flows with soluble surfactants. Journal of "
        "Computational Physics, 227(4), 2238-2262.",
        "Front tracking with soluble surfactant, and the numerical difficulty of "
        "the stretching term at high surface Peclet number. Also the reference "
        "for the ADSORPTION KINETICS that physics/surfactant.py deliberately does "
        "NOT implement: exchange with a bulk concentration needs a Robin "
        "condition on an INTERNAL moving boundary, which is a different problem "
        "from the domain-boundary Robin condition of physics/wetting.py.",
    ),
    "Langmuir1918": (
        "Langmuir, I. (1918). The adsorption of gases on plane surfaces of "
        "glass, mica and platinum. Journal of the American Chemical Society, "
        "40(9), 1361-1403.",
        "The adsorption isotherm behind the nonlinear equation of state "
        "sigma = sigma_0 + R T Gamma_inf ln(1 - Gamma/Gamma_inf), and its "
        "saturation limit Gamma -> Gamma_inf. physics/surfactant.py offers it "
        "alongside the linear (small-coverage) law and REFUSES a non-positive "
        "sigma from either: beyond sigma = 0 the interface is unstable to "
        "arbitrary corrugation and the momentum operator loses its sign, so a "
        "solve would still return a field and it would be meaningless. The linear "
        "law is used for the gate because it makes dsigma/dGamma constant and so "
        "separates the equation of state from the Marangoni discretisation.",
    ),
    "Dziuk88": (
        "Dziuk, G. (1988). Finite elements for the Beltrami operator on "
        "arbitrary surfaces. In S. Hildebrandt & R. Leis (eds.), Partial "
        "Differential Equations and Calculus of Variations, Lecture Notes in "
        "Mathematics 1357, Springer, 142-155.",
        "Finite elements for the Laplace-Beltrami operator on a DISCRETISED "
        "surface, and the order the polygonal approximation permits. The "
        "companion to [Dziuk91], which this project already cites for the "
        "surface-tension force: there the operator acts on the identity map to "
        "give the mean-curvature vector, here on a scalar to give surface "
        "diffusion. Verified in physics/surfactant.py against the exact circle "
        "eigenvalue k^2/R^2, recovered at order 2.9-3.0.",
    ),
    "Young1805": (
        "Young, T. (1805). An essay on the cohesion of fluids. Philosophical "
        "Transactions of the Royal Society of London, 95, 65-87.",
        "The equilibrium contact angle from the balance of the three interfacial "
        "tensions, cos(theta) = (sigma_sv - sigma_sl)/sigma_lv. The angle is an "
        "INPUT to physics/wetting.py rather than something it derives -- the "
        "solid-fluid tensions are material data a flow solver does not have -- "
        "and what is verified is that the prescribed angle is imposed and that "
        "the resulting capillary pressure is 2 sigma cos(theta)/W.",
    ),
    "Navier1823": (
        "Navier, C. L. M. H. (1823). Memoire sur les lois du mouvement des "
        "fluides. Memoires de l'Academie Royale des Sciences de l'Institut de "
        "France, 6, 389-440.",
        "The linear slip law u_t = -lambda d(u_t)/dn. Implemented in "
        "physics/wetting.py as a Robin condition whose weak form is a boundary "
        "mass matrix projected onto the tangent, with beta = mu/lambda -- "
        "verified symmetric to 2.8e-17 and positive semi-definite, which is what "
        "the weak form predicts and what makes no-slip the lambda -> 0 limit "
        "rather than a separate condition. Both limits are measured: lambda -> 0 "
        "reproduces the Dirichlet no-slip solution to 4e-06, lambda -> infinity "
        "gives plug flow to 2e-04.",
    ),
    "Huh71": (
        "Huh, C. & Scriven, L. E. (1971). Hydrodynamic model of steady movement "
        "of a solid/liquid/fluid contact line. Journal of Colloid and Interface "
        "Science, 35(1), 85-101.",
        "The moving-contact-line stress singularity: with no-slip the fluid "
        "cannot move at the wall, yet the contact line must advance, and the "
        "viscous DISSIPATION INTEGRAL diverges logarithmically. This is the "
        "reason a slip length is a necessity and not a refinement. Verified in "
        "physics/wetting.py gate 3 by the signature rather than the magnitude: "
        "the no-slip dissipation gains a CONSTANT amount per mesh halving "
        "(+1.55, +1.52), which is what logarithmic divergence looks like, while "
        "the Navier increments halve (+0.106, +0.050) and the sequence "
        "converges. Two earlier versions of that gate measured a POINT shear "
        "instead and found both schemes growing 6-7x, because a change of "
        "boundary-condition type gives an unbounded pointwise stress with or "
        "without slip -- it is the integral that slip regularises.",
    ),
    "Voinov76": (
        "Voinov, O. V. (1976). Hydrodynamics of wetting. Fluid Dynamics, 11(5), "
        "714-721.",
        "The theta^3 law for the dynamic contact angle, theta_d^3 = theta_e^3 + "
        "9 Ca ln(L/lambda). Deliberately NOT gated in physics/wetting.py: the "
        "macroscopic cutoff L is not fixed by the theory, so the prefactor "
        "encodes a modelling choice and a gate asserting a number would be "
        "asserting that choice rather than verifying the solver.",
    ),
    "Cox86": (
        "Cox, R. G. (1986). The dynamics of the spreading of liquids on a solid "
        "surface. Part 1. Viscous flow. Journal of Fluid Mechanics, 168, "
        "169-194.",
        "The matched-asymptotic derivation of the dynamic contact angle, valid "
        "for arbitrary viscosity ratio, and the explicit source of the cutoff "
        "ambiguity that is why physics/wetting.py gates the slip length and the "
        "static angle but not the dynamic prefactor. The inner region is where "
        "the slip length acts and the outer is the observable angle; the "
        "matching leaves a logarithm whose argument is a modelling input.",
    ),
    "Kistler93": (
        "Kistler, S. F. (1993). Hydrodynamics of wetting. In J. C. Berg (ed.), "
        "Wettability, Marcel Dekker, 311-429.",
        "Empirical dynamic-contact-angle correlations, and the review that makes "
        "clear how much scatter there is between experiments at the same "
        "capillary number. Cited in physics/wetting.py as the reason an "
        "empirical correlation is not a verification target: a solver that "
        "matched one correlation would disagree with another.",
    ),
    "Spelt05": (
        "Spelt, P. D. M. (2005). A level-set approach for simulations of flows "
        "with multiple moving contact lines with hysteresis. Journal of "
        "Computational Physics, 207(2), 389-404.",
        "Contact-angle treatment inside a level-set method: the angle enters as "
        "a condition on the level-set normal at the wall, which is the form "
        "physics/wetting.py implements as n_G . n_w = -cos(theta) with the "
        "closed-form consequence grad(phi).n_w = |grad phi_t| cot(theta). Also "
        "the reference for how sensitive the computed contact-line motion is to "
        "the slip length -- which is why that length is an explicit parameter "
        "here rather than an implicit consequence of the mesh.",
    ),
    "Youngs82": (
        "Youngs, D. L. (1982). Time-dependent multi-material flow with large "
        "fluid distortion. In K. W. Morton & M. J. Baines (eds.), Numerical "
        "Methods for Fluid Dynamics, Academic Press, 273-285.",
        "The original piecewise-linear interface calculation (PLIC): keep one "
        "volume fraction per cell and reconstruct an explicit straight interface "
        "inside it, positioned so the fluid area it cuts off equals alpha*V "
        "exactly. The normal comes from a finite-difference gradient of alpha. "
        "fvm/plic.py implements the unstructured analogues of that gradient "
        "(Green-Gauss and least-squares) and MEASURES their central weakness: "
        "neither reproduces a straight interface, with RMS normal errors of 0.69 "
        "and 0.31 rad against LVIRA's 8e-09 on the same mesh. The failure is not "
        "gradient accuracy -- least-squares is exact for a linear field -- but "
        "that alpha is the clipped-area fraction and so not a linear function of "
        "position.",
    ),
    "PilliodPuckett04": (
        "Pilliod, J. E. & Puckett, E. G. (2004). Second-order accurate "
        "volume-of-fluid algorithms for tracking material interfaces. Journal of "
        "Computational Physics, 199(2), 465-502.",
        "LVIRA and ELVIRA: choose the interface normal that minimises the error "
        "in the reconstructed volume fractions OF THE NEIGHBOURS, with the cell's "
        "own alpha matched exactly by the offset solve. For a straight interface "
        "that error is exactly zero at the true normal, so the true normal is the "
        "minimiser and the reconstruction is exact -- which is the property a "
        "piecewise-linear method exists to have and gradient normals do not "
        "deliver. Verified in fvm/plic.py at 8.5e-09 rad. The insight the method "
        "rests on is that the cell's own alpha carries NO directional "
        "information once the offset is solved for, so all of it is in the "
        "neighbours.",
    ),
    "Rider98": (
        "Rider, W. J. & Kothe, D. B. (1998). Reconstructing volume tracking. "
        "Journal of Computational Physics, 141(2), 112-152.",
        "What makes a geometric VOF method accurate, and the standard battery of "
        "test problems (translation, solid-body rotation, shear). The source of "
        "the discipline fvm/plic.py's gate follows: separate the reconstruction "
        "error from the transport error, and test the reconstruction against "
        "exactly-known volume fractions before advecting anything.",
    ),
    "OwkesDesjardins14": (
        "Owkes, M. & Desjardins, O. (2014). A computational framework for "
        "conservative, three-dimensional, unsplit, geometric transport with "
        "application to the volume-of-fluid (VOF) method. Journal of "
        "Computational Physics, 270, 587-612.",
        "Unsplit geometric transport that is conservative AND bounded, by "
        "constructing swept regions that tile without overlap. Named in "
        "fvm/plic.py as what it does NOT do: the donating regions of a "
        "triangle's three faces can overlap, so fluid can be counted twice "
        "within a step. That overshoot is measured (8.8e-03 at CFL 0.2) rather "
        "than assumed small, and it is what sets the usable CFL and what forces "
        "the clip to [0,1] whose discarded volume the gate reports.",
    ),
    "SussmanPuckett00": (
        "Sussman, M. & Puckett, E. G. (2000). A coupled level set and "
        "volume-of-fluid method for computing 3D and axisymmetric incompressible "
        "two-phase flows. Journal of Computational Physics, 162(2), 301-337.",
        "CLSVOF: use the volume fraction for conservation and the level set for "
        "the smooth normal and curvature the volume fraction cannot supply. The "
        "natural way to combine this project's two multiphase paths -- the FEM "
        "level set (physics/levelset.py, with the Laplace-Beltrami force that "
        "needs a continuous contour) and the FVM geometric VOF (fvm/plic.py, "
        "sharp and exactly conservative but with a per-cell discontinuous "
        "interface that has no curvature). Recorded as the route to surface "
        "tension on the FVM path.",
    ),
    "HirtNichols81": (
        "Hirt, C. W. & Nichols, B. D. (1981). Volume of fluid (VOF) method for "
        "the dynamics of free boundaries. Journal of Computational Physics, "
        "39, 201-225.",
        "The VOF method: transport of a volume fraction; mass-conservative by "
        "construction but requiring interface compression to stay sharp.",
    ),
    "Brackbill92": (
        "Brackbill, J. U., Kothe, D. B. & Zemach, C. (1992). A continuum method "
        "for modeling surface tension. Journal of Computational Physics, 100, "
        "335-354.",
        "The continuum surface force model: surface tension as a volumetric "
        "body force sigma*kappa*delta(phi)*n rather than a singular interface "
        "condition.",
    ),
    "Francois06": (
        "Francois, M. M., Cummins, S. J., Dendy, E. D., Kothe, D. B., "
        "Sicilian, J. M. & Williams, M. W. (2006). A balanced-force algorithm "
        "for continuous and sharp interfacial surface tension models within a "
        "volume tracking framework. Journal of Computational Physics, 213, "
        "141-173.",
        "The BALANCED-FORCE algorithm: spurious currents persist not because "
        "the curvature is inaccurate but because the discrete surface force is "
        "not in the range of the discrete pressure gradient, so nothing can "
        "cancel it. Computing both from the same discrete operator makes a "
        "static drop exact. Measured here: with the curvature set to 1/R the "
        "static-drop velocity falls from 1.4e-03 to 3.3e-14, while the "
        "unbalanced form's artefact sits on a plateau that refinement does not "
        "move.",
    ),
    "Cummins05": (
        "Cummins, S. J., Francois, M. M. & Kothe, D. B. (2005). Estimating "
        "curvature from volume fractions. Computers & Structures, 83, "
        "425-434.",
        "The HEIGHT-FUNCTION curvature: integrate the phase indicator along "
        "grid columns to get the interface position, then difference THAT. "
        "Second-order and, unlike a curvature differenced from the smoothed "
        "field itself, it does not read the interface band -- which is why it "
        "escapes the band-resolution limit measured in this solver, where "
        "eps proportional to h freezes the number of nodes across the band and "
        "no band-reading curvature can converge.",
    ),
    "Popinet09": (
        "Popinet, S. (2009). An accurate adaptive solver for surface-tension-"
        "driven interfacial flows. Journal of Computational Physics, 228, "
        "5838-5866.",
        "Height-function curvature on an adaptive grid, with the direction "
        "chosen per interface point from the dominant normal component -- the "
        "fix for the columns that fail near a 45-degree interface. Also the "
        "standard reference for how far spurious currents fall once curvature "
        "and balanced force are BOTH consistent.",
    ),
    "Hysing09": (
        "Hysing, S., Turek, S., Kuzmin, D., Parolini, N., Burman, E., "
        "Ganesan, S. & Tobiska, L. (2009). Quantitative benchmark computations "
        "of two-dimensional bubble dynamics. International Journal for "
        "Numerical Methods in Fluids, 60, 1259-1288.",
        "THE rising-bubble benchmark for this solver's multiphase module. "
        "Provides reference values for circularity, centre of mass and rise "
        "velocity for two test cases, so the module can be validated "
        "quantitatively rather than by eye.",
    ),
    "OsherFedkiw03": (
        "Osher, S. & Fedkiw, R. (2003). Level Set Methods and Dynamic Implicit "
        "Surfaces. Springer, Applied Mathematical Sciences 153.",
        "The implicit-surface viewpoint shared by the level set and the CSG "
        "geometry layer: both describe a region by the sign of a function, so "
        "the same primitives serve a moving interface and a fixed wall. Cited "
        "by femlib.fem.csg for that correspondence.",
    ),
}

COMPRESSIBLE = {
    "Chorin67": (
        "Chorin, A. J. (1967). A numerical method for solving incompressible "
        "viscous flow problems. Journal of Computational Physics, 2, 12-26.",
        "Artificial compressibility: an artificial equation of state relaxes "
        "the divergence constraint, giving the low-Mach path that shares almost "
        "all of the incompressible machinery.",
    ),
    "Turkel87": (
        "Turkel, E. (1987). Preconditioned methods for solving the "
        "incompressible and low speed compressible equations. Journal of "
        "Computational Physics, 72, 277-298.",
        "Low-Mach preconditioning and the stiffness of the compressible "
        "equations as the Mach number tends to zero.",
    ),
    "Hughes10": (
        "Hughes, T. J. R., Scovazzi, G. & Tezduyar, T. E. (2010). Stabilized "
        "methods for compressible flows. Journal of Scientific Computing, 43, "
        "343-368.",
        "Stabilised finite element methods for compressible flow in "
        "conservative variables, with shock capturing.",
    ),
    #  Sod78 and Toro09 were cited by physics/euler.py and
    #  verification/shocktube.py in six places before they existed here -- the
    #  citations resolved to nothing, which is precisely the rot this module
    #  exists to prevent.  Added when the manual's citation checker refused an
    #  unknown key.
    "Sod78": (
        "Sod, G. A. (1978). A survey of several finite difference methods for "
        "systems of nonlinear hyperbolic conservation laws. Journal of "
        "Computational Physics, 27(1), 1-31.",
        "The shock-tube problem itself: the initial states "
        "(rho, u, p) = (1, 0, 1) and (0.125, 0, 0.1) that define the standard "
        "test, and the original survey of schemes against it. The reference "
        "star-state values quoted in the literature are for THESE numbers.",
    ),
    "Toro09": (
        "Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid "
        "Dynamics: A Practical Introduction (3rd ed.). Springer.",
        "The exact Riemann solver: the pressure function with its separate "
        "shock and rarefaction branches, the Newton iteration on p_star, and "
        "the self-similar sampling of the solution. Table 4.1 supplies the "
        "star-state values this solver's Gate 0 calibrates against BEFORE the "
        "solver is judged by them.",
    ),
    "vonNeumann50": (
        "von Neumann, J. & Richtmyer, R. D. (1950). A method for the numerical "
        "calculation of hydrodynamic shocks. Journal of Applied Physics, "
        "21(3), 232-237.",
        "The original artificial-viscosity approach to shock capturing, which "
        "this solver's pressure-keyed sensor follows. Artificial viscosity is "
        "what limits the Euler core to first order at a discontinuity -- the "
        "Godunov ceiling, not an implementation defect.",
    ),
    "LeVeque02": (
        "LeVeque, R. J. (2002). Finite Volume Methods for Hyperbolic Problems. "
        "Cambridge University Press.",
        "Why conservative form matters: the Rankine-Hugoniot conditions, and "
        "the result that a non-conservative discretisation converges to the "
        "wrong shock speed. The reason this solver's Euler core transports "
        "[rho, rho u, rho v, rho E] rather than primitive variables.",
    ),
}

SCALAR_TRANSPORT = {
    "Patankar80": (
        "Patankar, S. V. (1980). Numerical Heat Transfer and Fluid Flow. "
        "Hemisphere.",
        "Convection-diffusion discretisation, the treatment of source and sink "
        "terms, and why sinks are made implicit while sources stay explicit.",
    ),
    "Incropera11": (
        "Incropera, F. P., DeWitt, D. P., Bergman, T. L. & Lavine, A. S. "
        "(2011). Fundamentals of Heat and Mass Transfer (7th ed.). Wiley.",
        "Nusselt-number definitions and correlations used to sanity-check the "
        "heat-transfer module.",
    ),
    "BirdStewart07": (
        "Bird, R. B., Stewart, W. E. & Lightfoot, E. N. (2007). Transport "
        "Phenomena (rev. 2nd ed.). Wiley.",
        "Species transport, Schmidt and Sherwood numbers, and reaction source "
        "terms.",
    ),
}

FSI = {
    "TurekHron06": (
        "Turek, S. & Hron, J. (2006). Proposal for numerical benchmarking of "
        "fluid-structure interaction between an elastic object and laminar "
        "incompressible flow. In Fluid-Structure Interaction, Springer, 371-385.",
        "The FSI benchmark suite (FSI1/2/3) with published reference values; "
        "the target for the FSI module.",
    ),
    "Williamson04": (
        "Williamson, C. H. K. & Govardhan, R. (2004). Vortex-induced "
        "vibrations. Annual Review of Fluid Mechanics, 36, 413-455.",
        "Vortex-induced vibration: lock-in, response branches, and the "
        "reduced-velocity parameterisation for the spring-mounted cylinder.",
    ),
    "Donea82": (
        "Donea, J., Giuliani, S. & Halleux, J. P. (1982). An arbitrary "
        "Lagrangian-Eulerian finite element method for transient dynamic "
        "fluid-structure interactions. Computer Methods in Applied Mechanics "
        "and Engineering, 33, 689-723.",
        "The ALE formulation: how to move the mesh with a deforming boundary "
        "while keeping the convective term consistent.",
    ),
    "Lesoinne96": (
        "Lesoinne, M. & Farhat, C. (1996). Geometric conservation laws for "
        "flow problems with moving boundaries and deformable meshes, and their "
        "impact on aeroelastic computations. Computer Methods in Applied "
        "Mechanics and Engineering, 134, 71-90.",
        "The geometric conservation law: a moving-mesh scheme must preserve a "
        "uniform flow exactly.  This is the ALE gate -- an identity, so any "
        "deviation is error rather than a matter of judgement.",
    ),
    "Causin05": (
        "Causin, P., Gerbeau, J. F. & Nobile, F. (2005). Added-mass effect in "
        "the design of partitioned algorithms for fluid-structure problems. "
        "Computer Methods in Applied Mechanics and Engineering, 194, 4506-4527.",
        "Proves that loosely-coupled partitioned schemes are UNCONDITIONALLY "
        "unstable below a critical structure-to-fluid density ratio, however "
        "small the time step.  The added-mass instability demonstrated here.",
    ),
    "Kuttler08": (
        "Kuttler, U. & Wall, W. A. (2008). Fixed-point fluid-structure "
        "interaction solvers with dynamic relaxation. Computational Mechanics, "
        "43, 61-72.",
        "Aitken dynamic relaxation for the FSI fixed-point iteration: a "
        "per-iteration relaxation factor from the two most recent residuals, "
        "which is what makes strong coupling converge at added-mass ratios "
        "where a fixed factor cannot.",
    ),
    "Khalak99": (
        "Khalak, A. & Williamson, C. H. K. (1999). Motions, forces and mode "
        "transitions in vortex-induced vibrations at low mass-damping. Journal "
        "of Fluids and Structures, 13, 813-851.",
        "The amplitude-response branches and the mass-damping parameterisation "
        "for VIV; the qualitative target for the lock-in sweep.",
    ),
    "Anagnostopoulos92": (
        "Anagnostopoulos, P. & Bearman, P. W. (1992). Response "
        "characteristics of a vortex-excited cylinder at low Reynolds numbers. "
        "Journal of Fluids and Structures, 6, 39-50.",
        "LAMINAR vortex-induced vibration at Re ~ 90-150 -- the regime a "
        "two-dimensional solver can legitimately claim to predict, unlike the "
        "high-Re response branches.",
    ),
    "Placzek09": (
        "Placzek, A., Sigrist, J. F. & Hamdouni, A. (2009). Numerical "
        "simulation of an oscillating cylinder in a cross-flow at low Reynolds "
        "number: forced and free oscillations. Computers & Fluids, 38, 80-100.",
        "Published 2-D laminar VIV computations at Re = 100 including the "
        "lock-in amplitude and frequency response; the quantitative comparison "
        "for the sweep.",
    ),
}

POROUS = {
    "Darcy1856": (
        "Darcy, H. (1856). Les Fontaines Publiques de la Ville de Dijon. "
        "Victor Dalmont, Paris.",
        "The original permeability law, u = -(K/mu) grad p: the linear drag "
        "that the Brinkman equation reduces to when the viscous term is "
        "negligible.",
    ),
    "Brinkman49": (
        "Brinkman, H. C. (1949). A calculation of the viscous force exerted "
        "by a flowing fluid on a dense swarm of particles. Applied Scientific "
        "Research, A1, 27-34.",
        "Adds a viscous (Laplacian) term to Darcy's law so that a NO-SLIP "
        "condition can be imposed at a solid wall -- Darcy alone is first "
        "order and admits only the normal component.  This is what makes the "
        "porous momentum sink compatible with the existing viscous operator, "
        "and it has a closed-form channel solution used as the gate.",
    ),
    "Forchheimer1901": (
        "Forchheimer, P. (1901). Wasserbewegung durch Boden. Zeitschrift des "
        "Vereines Deutscher Ingenieure, 45, 1782-1788.",
        "The quadratic (inertial) correction c_F rho |u| u / sqrt(K), which "
        "dominates Darcy drag once the pore Reynolds number exceeds ~1.",
    ),
    "Nield13": (
        "Nield, D. A. & Bejan, A. (2013). Convection in Porous Media "
        "(4th ed.). Springer.",
        "Standard reference for the Darcy-Brinkman-Forchheimer model, the "
        "Darcy number scaling, and the analytical Brinkman channel profile "
        "used to verify the implementation.",
    ),
    "Vafai81": (
        "Vafai, K. & Tien, C. L. (1981). Boundary and inertia effects on flow "
        "and heat transfer in porous media. International Journal of Heat and "
        "Mass Transfer, 24, 195-203.",
        "Quantifies when the Brinkman (boundary) and Forchheimer (inertia) "
        "corrections matter relative to pure Darcy -- the regime map the "
        "validity oracle needs.",
    ),
}

MHD = {
    "Davidson01": (
        "Davidson, P. A. (2001). An Introduction to Magnetohydrodynamics. "
        "Cambridge University Press.",
        "MHD fundamentals: the Lorentz force, the Hartmann number, and "
        "Hartmann-layer scaling.",
    ),
    "Shercliff53": (
        "Shercliff, J. A. (1953). Steady motion of conducting fluids in pipes "
        "under transverse magnetic fields. Mathematical Proceedings of the "
        "Cambridge Philosophical Society, 49, 136-144.",
        "Analytical MHD duct-flow solution: an exact case for verifying the "
        "Lorentz-force coupling.",
    ),
    "MullerBuhler01": (
        "Muller, U. & Buhler, L. (2001). Magnetofluiddynamics in Channels and "
        "Containers. Springer.",
        "MHD channel flow, Hartmann profiles, and the numerical treatment of "
        "the electric potential formulation.",
    ),
}

ADJOINT = {    "Jameson88": (
        "Jameson, A. (1988). Aerodynamic design via control theory. Journal of "
        "Scientific Computing, 3, 233-260.",
        "The adjoint method for aerodynamic optimisation: gradients at a cost "
        "independent of the number of design variables.",
    ),
    "Giles00": (
        "Giles, M. B. & Pierce, N. A. (2000). An introduction to the adjoint "
        "approach to design. Flow, Turbulence and Combustion, 65, 393-415.",
        "Clear derivation of continuous and discrete adjoints, and the duality "
        "relation used to verify an adjoint gradient against a finite "
        "difference.",
    ),
    "Othmer08": (
        "Othmer, C. (2008). A continuous adjoint formulation for the "
        "computation of topological and surface sensitivities of ducted flows. "
        "International Journal for Numerical Methods in Fluids, 58, 861-877.",
        "Continuous adjoint for incompressible flow, including the adjoint "
        "boundary conditions for a drag objective.",
    ),
}

MESHING = {
    "Delaunay34": (
        "Delaunay, B. (1934). Sur la sphere vide. Izvestia Akademii Nauk SSSR, "
        "Otdelenie Matematicheskikh i Estestvennykh Nauk, 7, 793-800.",
        "The Delaunay triangulation and its empty-circumcircle property, which "
        "maximises the minimum angle -- the basis of the unstructured "
        "triangular mesh generator (via scipy.spatial.Delaunay).",
    ),
    "Bank83": (
        "Bank, R. E., Sherman, A. H. & Weiser, A. (1983). Refinement algorithms "
        "and data structures for regular local mesh refinement. In R. "
        "Stepleman (ed.), Scientific Computing, IMACS/North-Holland, 3-17.",
        "Red-green refinement and its closure, the scheme fem/refine.py "
        "implements: a marked triangle is split into four similar children (RED) "
        "and a neighbour left with a single bisected edge is split into two "
        "(GREEN) so that no hanging node survives. The closure is not optional -- "
        "a hanging node means the two elements sharing that edge no longer agree "
        "on the finite element space along it. Measured here: dropping the "
        "closure leaves 34 hanging nodes on a 200-element mesh, while every edge "
        "is still shared exactly twice, so a purely topological conformity check "
        "passes it.",
    ),
    "Rivara84": (
        "Rivara, M.-C. (1984). Mesh refinement processes based on the "
        "generalized bisection of simplices. SIAM Journal on Numerical "
        "Analysis, 21(3), 604-613.",
        "Longest-edge bisection: refine by bisecting the longest edge and "
        "propagate to neighbours for conformity. Its value is a proven angle "
        "bound under UNLIMITED recursion, which red-green closure does not carry "
        "as a theorem. Named in fem/refine.py as the principled alternative -- "
        "though the measurement there found red-green's degradation saturates in "
        "practice (45.00 -> 18.43 deg, then unchanged over two further levels), "
        "so the theorem was not the binding constraint it was expected to be.",
    ),
    "Binev04": (
        "Binev, P., Dahmen, W. & DeVore, R. (2004). Adaptive finite element "
        "methods with convergence rates. Numerische Mathematik, 97(2), 219-268.",
        "Newest-vertex bisection, and the reason it is the modern default: each "
        "triangle carries a designated refinement edge and bisecting it "
        "designates the new edges for the children, so the whole refinement tree "
        "visits only finitely many similarity classes and angles are bounded for "
        "any number of levels. The successor named in fem/refine.py for "
        "multi-level adaptation.",
    ),
    "Verfurth96": (
        "Verfuerth, R. (1996). A Review of A Posteriori Error Estimation and "
        "Adaptive Mesh-Refinement Techniques. Wiley-Teubner.",
        "The marking side of adaptivity: where to refine, given an error "
        "indicator. Cited in fem/refine.py for context, and the contrast is "
        "deliberate -- the marking there is GEOMETRIC (elements cut by the "
        "interface, dilated by a stated number of node rings) rather than "
        "error-driven, because the quantity being resolved is a known curve. An "
        "error indicator would be the right choice for goal-oriented adaptivity, "
        "which is a separate roadmap item and would reuse the adjoint.",
    ),
    "Shewchuk02": (
        "Shewchuk, J. R. (2002). Delaunay refinement algorithms for triangular "
        "mesh generation. Computational Geometry, 22, 21-74.",
        "Quality guarantees for Delaunay refinement, boundary conformity, and "
        "angle bounds.",
    ),
    "Persson04": (
        "Persson, P.-O. & Strang, G. (2004). A simple mesh generator in MATLAB. "
        "SIAM Review, 46(2), 329-345.",
        "The distmesh force-equilibrium approach to graded unstructured "
        "meshing, adapted here for size-function-driven point placement.",
    ),
    "Knupp01": (
        "Knupp, P. M. (2001). Algebraic mesh quality metrics. SIAM Journal on "
        "Scientific Computing, 23(1), 193-218.",
        "Mesh-quality metrics: aspect ratio, skew, and the Jacobian-based "
        "measures reported before any solve is trusted.",
    ),
    "Ricci73": (
        "Ricci, A. (1973). A constructive geometry for computer graphics. The "
        "Computer Journal, 16(2), 157-160.",
        "The origin of min/max as the set operations on implicit solids, which "
        "is the CSG algebra in femlib.fem.csg (union = min, intersection = max). "
        "Cited there rather than a modern web tutorial because the caveat that "
        "matters -- min/max bounds the true distance instead of equalling it "
        "inside a join -- is a property of this construction.",
    ),
}

VERIFICATION = {
    "Roache98": (
        "Roache, P. J. (1998). Verification and Validation in Computational "
        "Science and Engineering. Hermosa.",
        "The verification/validation distinction, grid-convergence index, and "
        "Richardson extrapolation: p = ln|(f1-f2)/(f2-f3)|/ln(r).",
    ),
    "Roache02": (
        "Roache, P. J. (2002). Code verification by the method of manufactured "
        "solutions. Journal of Fluids Engineering, 124(1), 4-10.",
        "THE reference for the MMS harness. Choose an exact solution, "
        "substitute it into the PDE to obtain a source term, then measure the "
        "observed order of accuracy. This is what makes verification possible "
        "for arbitrary physics combinations where no analytical solution exists.",
    ),
    "Salari00": (
        "Salari, K. & Knupp, P. (2000). Code verification by the method of "
        "manufactured solutions. SAND2000-1444, Sandia National Laboratories.",
        "Practical MMS methodology, including how to choose manufactured "
        "solutions that exercise every term of the equations.",
    ),
    "Oberkampf10": (
        "Oberkampf, W. L. & Roy, C. J. (2010). Verification and Validation in "
        "Scientific Computing. Cambridge University Press.",
        "Systematic V&V: code verification, solution verification, validation "
        "hierarchies, and uncertainty quantification.",
    ),
    "SchaferTurek96": (
        "Schafer, M. & Turek, S. (1996). Benchmark computations of laminar flow "
        "around a cylinder. In Flow Simulation with High-Performance Computers "
        "II, Vieweg, 547-566.",
        "THE primary benchmark geometry for this solver: channel 2.2 x 0.41 "
        "with a cylinder of diameter 0.1 centred at (0.2, 0.2). Published "
        "reference values for drag, lift and Strouhal number at Re = 20 "
        "(steady) and Re = 100 (periodic).",
    ),
    "Ghia82": (
        "Ghia, U., Ghia, K. N. & Shin, C. T. (1982). High-Re solutions for "
        "incompressible flow using the Navier-Stokes equations and a multigrid "
        "method. Journal of Computational Physics, 48, 387-411.",
        "Lid-driven cavity reference data: tabulated centreline velocity "
        "profiles and vortex locations for Re up to 10000.",
    ),
    "Gartling90": (
        "Gartling, D. K. (1990). A test problem for outflow boundary "
        "conditions: flow over a backward-facing step. International Journal "
        "for Numerical Methods in Fluids, 11, 953-967.",
        "Backward-facing step at Re = 800 with reference reattachment lengths; "
        "a test of both separation prediction and the outflow condition.",
    ),
    "MoserKimMansour99": (
        "Moser, R. D., Kim, J. & Mansour, N. N. (1999). Direct numerical "
        "simulation of turbulent channel flow up to Re_tau = 590. Physics of "
        "Fluids, 11(4), 943-945.",
        "DNS channel-flow data for turbulence-model verification: the log-law "
        "recovery test that neither turbulence model in this project has yet "
        "passed.",
    ),
    "Ateshian18": (
        "Ateshian, G. A., Shim, J. J., Maas, S. A. & Weiss, J. A. (2018). "
        "Finite element framework for computational fluid dynamics in FEBio. "
        "Journal of Biomechanical Engineering, 140(2), 021001.",
        "The square-block-in-channel benchmark of the earlier solvers in this "
        "project, retained here as the secondary geometry.",
    ),
}

LINEAR_ALGEBRA = {
    "Saad03": (
        "Saad, Y. (2003). Iterative Methods for Sparse Linear Systems "
        "(2nd ed.). SIAM.",
        "GMRES, ILU preconditioning, and convergence theory for "
        "non-symmetric systems -- the optional iterative path for large "
        "transient runs.",
    ),
    "Davis06": (
        "Davis, T. A. (2006). Direct Methods for Sparse Linear Systems. SIAM.",
        "Sparse LU factorisation and fill-reducing orderings; the theory "
        "behind scipy.sparse.linalg.spsolve.",
    ),
    "Benzi05": (
        "Benzi, M., Golub, G. H. & Liesen, J. (2005). Numerical solution of "
        "saddle point problems. Acta Numerica, 14, 1-137.",
        "Solution strategies for the saddle-point systems produced by mixed "
        "velocity-pressure formulations.",
    ),
}

# =============================================================================
#  FINITE VOLUME METHOD
# =============================================================================
#  The solver's SECOND discretisation.  Added when the finite volume path was
#  built alongside the finite element one, so that the choice of METHOD is a
#  first-class option rather than a fixed assumption.
#
#  Note what is and is not shared with the FEM path.  The two methods face the
#  SAME disease -- checkerboard pressure on a collocated arrangement -- and
#  cure it in completely unrelated ways: FEM by satisfying inf-sup (an element
#  pair), FVM by Rhie-Chow momentum interpolation (a flux reconstruction).
#  Neither cure transfers.  That is the single most instructive comparison the
#  two-method design makes available.
# -----------------------------------------------------------------------------

FVM = {
    "Patankar80_FVM": (
        "Patankar, S. V. (1980). Numerical Heat Transfer and Fluid Flow. "
        "Hemisphere.",
        "The SIMPLE algorithm: the pressure-correction equation derived from "
        "discrete continuity, and the under-relaxation it requires. Also the "
        "source-term linearisation convention (sink implicit, source "
        "explicit) that this project applies on BOTH the FEM and FVM sides.",
    ),
    "RhieChow83": (
        "Rhie, C. M. & Chow, W. L. (1983). Numerical study of the turbulent "
        "flow past an airfoil with trailing edge separation. AIAA Journal, "
        "21(11), 1525-1532.",
        "Momentum interpolation for a COLLOCATED grid: the face velocity is "
        "reconstructed with a pressure-gradient correction, which couples "
        "adjacent pressures and removes the checkerboard mode. The finite "
        "volume analogue of the inf-sup condition -- same disease, unrelated "
        "cure -- and the reason this solver can store u, v and p at the same "
        "cell centres.",
    ),
    "FerzigerPeric02": (
        "Ferziger, J. H. & Peric, M. (2002). Computational Methods for Fluid "
        "Dynamics (3rd ed.). Springer.",
        "The standard reference for the finite volume method: face fluxes, "
        "the discrete Gauss theorem, non-orthogonality correction on "
        "unstructured meshes, and the pressure-velocity coupling algorithms. "
        "The FVM counterpart of [ZTN14] for this project.",
    ),
    "VersteegMalalasekera07": (
        "Versteeg, H. K. & Malalasekera, W. (2007). An Introduction to "
        "Computational Fluid Dynamics: The Finite Volume Method (2nd ed.). "
        "Pearson.",
        "Introductory treatment: control-volume derivation of the transport "
        "equation, the upwind/central/hybrid convection schemes and their "
        "boundedness, and a step-by-step statement of SIMPLE.",
    ),
    "Jasak96": (
        "Jasak, H. (1996). Error analysis and estimation for the finite "
        "volume method with applications to fluid flows. PhD thesis, "
        "Imperial College London.",
        "Unstructured-mesh finite volume in the form OpenFOAM implements: "
        "non-orthogonal correction, the deferred-correction treatment of "
        "higher-order convection, and boundedness analysis. The reference for "
        "the corrections this solver needs on its triangular meshes.",
    ),
    "Issa86": (
        "Issa, R. I. (1986). Solution of the implicitly discretised fluid "
        "flow equations by operator-splitting. Journal of Computational "
        "Physics, 62(1), 40-65.",
        "PISO: the predictor plus two corrector steps that make a transient "
        "step converge without the outer iteration SIMPLE needs. The "
        "transient counterpart of SIMPLE for the unsteady FVM path.",
    ),
    "VanDoormaal84": (
        "Van Doormaal, J. P. & Raithby, G. D. (1984). Enhancements of the "
        "SIMPLE method for predicting incompressible fluid flows. Numerical "
        "Heat Transfer, 7(2), 147-163.",
        "SIMPLEC and SIMPLER. SIMPLEC retains the neighbour-velocity terms "
        "that SIMPLE's correction equation discards, which removes the need "
        "for a separate pressure under-relaxation factor. Cited by "
        "capabilities.py as the specification for the planned FvmCoupling."
        "SIMPLEC, since it is a change to the correction equation alone.",
    ),
    "VanLeer74": (
        "van Leer, B. (1974). Towards the ultimate conservative difference "
        "scheme II: Monotonicity and conservation combined in a second-order "
        "scheme. Journal of Computational Physics, 14(4), 361-370.",
        "The flux limiter used by the FVM scalar and VOF transport: "
        "second-order accurate where the solution is smooth, reverting to "
        "first-order upwind at an extremum so the result stays bounded. The "
        "finite volume analogue of the FEM-FCT limiting in physics/vof.py.",
    ),
    "Sweby84": (
        "Sweby, P. K. (1984). High resolution schemes using flux limiters for "
        "hyperbolic conservation laws. SIAM Journal on Numerical Analysis, "
        "21(5), 995-1011.",
        "The TVD framework and the Sweby diagram: the region a limiter must "
        "lie in to be both second-order and total-variation-diminishing. Used "
        "to justify the limiter choice rather than selecting one by taste.",
    ),
    "Moukalled16": (
        "Moukalled, F., Mangani, L. & Darwish, M. (2016). The Finite Volume "
        "Method in Computational Fluid Dynamics: An Advanced Introduction "
        "with OpenFOAM and Matlab. Springer.",
        "Modern comprehensive treatment, including the algebraic details of "
        "Rhie-Chow that older sources leave implicit, and the "
        "under-relaxation dependence that makes a naive implementation give "
        "slightly different answers at different relaxation factors.",
    ),
    "DarwishMoukalled06": (
        "Darwish, M. & Moukalled, F. (2006). Convective schemes for capturing "
        "interfaces of free-surface flows on unstructured grids. Numerical "
        "Heat Transfer B, 49(1), 19-42.",
        "CICSAM and HRIC on unstructured meshes: the compressive convection "
        "schemes that keep a volume fraction sharp in a finite volume "
        "framework. The FVM alternative to the interface-compression term "
        "this project measured as unstable on the FEM side.",
    ),
}

# =============================================================================
#  AGGREGATE AND ACCESS
# =============================================================================
#  One flat dictionary for lookup, plus the grouping for printing.  Built by
#  merging the category dictionaries so a new entry only has to be added once,
#  in the category where it belongs.
# -----------------------------------------------------------------------------

CATEGORIES = {
    "FEM foundations": FEM_FOUNDATIONS,
    "Finite volume method": FVM,
    "Incompressible flow": INCOMPRESSIBLE,
    "Stabilization": STABILIZATION,
    "Time integration": TIME_INTEGRATION,
    "Nonlinear solution": NONLINEAR,
    "Turbulence -- RANS": TURBULENCE_RANS,
    "Turbulence -- LES/DES": TURBULENCE_LES,
    "Multiphase": MULTIPHASE,
    "Compressible": COMPRESSIBLE,
    "Scalar transport": SCALAR_TRANSPORT,
    "Fluid-structure interaction": FSI,
    "Porous media": POROUS,
    "Magnetohydrodynamics": MHD,
    "Adjoint / optimisation": ADJOINT,
    "Meshing": MESHING,
    "Verification & validation": VERIFICATION,
    "Linear algebra": LINEAR_ALGEBRA,
}

REFS = {}
for _cat, _entries in CATEGORIES.items():
    for _key, _val in _entries.items():
        if _key in REFS:                      # guard against a duplicated key
            raise ValueError(f"duplicate bibliography key: {_key}")
        REFS[_key] = _val


def cite(key, with_note=False):
    """Return the formatted citation for a bibliography key.

    Parameters
    ----------
    key : str
        Short citation key, e.g. ``"Menter94"``.
    with_note : bool
        If True, append the note explaining what the solver uses it for.

    Raises
    ------
    KeyError
        If the key is not in the bibliography.  This is deliberate: a typo in a
        citation should fail loudly rather than silently produce a dangling
        reference.
    """
    if key not in REFS:
        raise KeyError(
            f"unknown citation key '{key}'. Known keys: "
            f"{', '.join(sorted(REFS))}"
        )
    citation, note = REFS[key]
    return f"{citation}\n    Used for: {note}" if with_note else citation


def bibliography(categories=None, with_notes=False):
    """Return the bibliography as a printable string, grouped by category.

    Parameters
    ----------
    categories : list of str, optional
        Restrict output to these category names.  Default: all.
    with_notes : bool
        Include the "used for" note under each entry.
    """
    lines = []
    wanted = categories if categories is not None else list(CATEGORIES)
    for cat in wanted:
        if cat not in CATEGORIES:
            raise KeyError(f"unknown category '{cat}'")
        entries = CATEGORIES[cat]
        if not entries:
            continue
        lines.append("")
        lines.append(cat.upper())
        lines.append("-" * len(cat))
        for key in sorted(entries):
            citation, note = entries[key]
            lines.append(f"  [{key}] {citation}")
            if with_notes:
                lines.append(f"        Used for: {note}")
    return "\n".join(lines)


def keys_for(category):
    """Return the sorted citation keys belonging to one category."""
    if category not in CATEGORIES:
        raise KeyError(f"unknown category '{category}'")
    return sorted(CATEGORIES[category])


def count():
    """Total number of bibliography entries (used in the run header)."""
    return len(REFS)


def _self_test(verbose=True):
    """Callable gate: the bibliography is well formed and ``cite`` is strict.

    The duplicate-key guard already fires at IMPORT time, which is the right
    place for it -- but an import-time check cannot be reported by an aggregator,
    so the remaining invariants are made explicit and callable here.

    Four things:
      1. every entry is a (citation, note) pair of non-empty strings;
      2. every key resolves through ``cite`` -- so no entry is unreachable;
      3. ``cite`` RAISES on an unknown key rather than returning a placeholder,
         because a silent dangling reference is worse than a crash;
      4. the category index covers every entry, so nothing is orphaned.
    """
    problems = []

    for key, val in REFS.items():
        if not (isinstance(val, tuple) and len(val) == 2):
            problems.append(f"{key}: entry is not a (citation, note) pair")
            continue
        citation, note = val
        if not (isinstance(citation, str) and citation.strip()):
            problems.append(f"{key}: empty citation")
        if not (isinstance(note, str) and note.strip()):
            problems.append(f"{key}: empty note (the note records WHY the "
                            f"reference is in the solver)")

    for key in REFS:
        try:
            if not cite(key).strip():
                problems.append(f"{key}: cite() returned empty")
        except Exception as exc:                              # noqa: BLE001
            problems.append(f"{key}: cite() raised {type(exc).__name__}")

    try:
        cite("ThisKeyDoesNotExist2026")
        problems.append("cite() did NOT raise on an unknown key")
    except KeyError:
        pass
    except Exception as exc:                                  # noqa: BLE001
        problems.append(f"cite() raised {type(exc).__name__}, expected KeyError")

    indexed = set()
    for entries in CATEGORIES.values():
        indexed.update(entries)
    orphans = set(REFS) - indexed
    if orphans:
        problems.append(f"{len(orphans)} entr(y/ies) not in any category: "
                        f"{sorted(orphans)[:5]}")

    #  (5) THE OTHER DIRECTION.  Everything above checks that each ENTRY is
    #  well formed and reachable.  None of it can see a citation written in a
    #  source comment that resolves to nothing -- and that is the failure that
    #  actually happened here: fourteen keys ([Sod78], [Toro09], [Zalesak79],
    #  [Kuzmin04], [BorisBook73], [Lilly67], [VanDriest56], [Vreman04],
    #  [Ubbink99], [Rusche02], [Brezzi91], [LeVeque02], [vonNeumann50], plus
    #  four misspellings of existing keys) were cited across six modules while
    #  this gate reported PASSED, because a check that only validates what is
    #  PRESENT cannot detect what is MISSING.
    dangling = _scan_source_citations()
    for path, keys in sorted(dangling.items()):
        problems.append(f"{path}: cites unknown key(s) {keys}")

    #  The BibTeX exporter is checked HERE rather than in its own gate, because
    #  it has no independent subject matter: it is a second view of this same
    #  bibliography, and a view that silently stopped matching would be exactly
    #  the "two places for a citation to live" problem the export exists to avoid.
    #  Its own verdict is folded into this gate's, so it cannot age into
    #  decoration the way closure_gate and coupled_coefficients_logw both did.
    bibtex_ok = verify_bibtex(verbose=False)
    if not bibtex_ok:
        problems.append("BibTeX export failed -- run "
                        "references.verify_bibtex(verbose=True) for detail")

    ok = not problems
    if verbose:
        print("=" * 74)
        print(" BIBLIOGRAPHY GATE")
        print("=" * 74)
        print(f"  entries    : {len(REFS)}")
        print(f"  categories : {len(CATEGORIES)}")
        print(f"  BibTeX export + year cross-check : "
              f"{'yes' if bibtex_ok else 'NO'}")
        print(f"  cite() strict on unknown keys : "
              f"{'yes' if not any('did NOT raise' in p for p in problems) else 'NO'}")
        print(f"  source citations resolve      : "
              f"{'yes' if not dangling else 'NO'}")
        for p in problems:
            print(f"  PROBLEM: {p}")
        print("-" * 74)
        print(f" BIBLIOGRAPHY GATE: {'PASSED' if ok else 'FAILED'}")
        print("=" * 74)
    return dict(passed=ok, n_entries=len(REFS),
                n_categories=len(CATEGORIES), problems=problems)


#  A bracketed key looks like [ZTN14], [Darcy1856], [NASA_TMR].  Requiring a
#  digit (or an explicit whitelist) is what separates a citation from ordinary
#  bracketed prose such as [0], [i], [OK] or a NumPy slice in a docstring.
_CITE_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9_&.]{2,24})\]")
_CITE_EXEMPT = frozenset({"NASA_TMR", "ZienkiewiczV1"})


def _scan_source_citations():
    """Return {relative path: [unknown keys]} for every .py file in the tree.

    Reads the source rather than importing it, so a module with a heavy import
    cost or an import-time failure is still scanned.  Returns an empty dict if
    the tree cannot be located, so this never turns a packaging difference into
    a spurious gate failure.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isdir(os.path.join(root, "femlib")):
        return {}

    found = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in ("__pycache__", ".git", "_eqimgs")]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    text = fh.read()
            except (OSError, UnicodeDecodeError):
                continue
            bad = sorted({
                key for key in _CITE_RE.findall(text)
                if (any(ch.isdigit() for ch in key) or key in _CITE_EXEMPT)
                and key not in REFS
                #  references.py itself contains the exemplar unknown key used
                #  to prove cite() is strict.
                and key != "ThisKeyDoesNotExist2026"
            })
            if bad:
                found[os.path.relpath(path, root).replace(os.sep, "/")] = bad
    return found


if __name__ == "__main__":
    # Running this module directly prints the whole annotated bibliography --
    # a quick way to check that every entry is well formed.
    print("=" * 78)
    print(f"  femlib BIBLIOGRAPHY -- {count()} entries")
    print("=" * 78)
    print(bibliography(with_notes=True))
    _self_test(verbose=True)


# =============================================================================
#  SECTION 4 -- BIBTEX EXPORT
# =============================================================================
#  WHY EXPORT RATHER THAN MAINTAIN A .bib FILE
#  ------------------------------------------
#  The same bibliography has to serve three consumers: the solver's ``cite()``
#  calls, the generated manual, and eventually a paper.  A hand-maintained .bib
#  beside this module would be a second place for a citation to live, and this
#  project has already been bitten twice by exactly that -- a gate description
#  claiming "115 entries" against 121, and a hand-copied bibliography that lost
#  three quarters of its entries.  So the .bib is GENERATED, and the generator is
#  gated.
#
#  THE CITATION STRINGS ARE PARSED, WHICH IS THE RISKY PART
#  -------------------------------------------------------
#  Entries are stored as formatted prose:
#
#      "Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models for
#       engineering applications. AIAA Journal, 32(8), 1598-1605."
#
#  Parsing prose is fragile, and a BibTeX file full of quietly mis-parsed entries
#  is worse than no BibTeX file at all -- it would be confidently wrong in a
#  paper's reference list.  Two things make it checkable instead:
#
#    1. Every entry must yield a non-empty author, year and title, or the export
#       RAISES.  There is no partial success.
#    2. The key itself usually embeds the year (``Menter94``, ``Wilcox88``,
#       ``Hysing09``), so the parsed year is CROSS-CHECKED against it.  That is an
#       independent second source for the one field most likely to be mis-parsed,
#       and it is what turns "the regex looked right" into a test.
#
#  DOIs are held in a SEPARATE, SPARSE map rather than added to every entry.  A
#  DOI cannot be derived from the citation string, so each one is data that has to
#  come from somewhere; adding a third tuple slot would have required touching all
#  121 entries to record that most are unknown.  Entries without a DOI simply
#  export without the field, which is valid BibTeX.
# -----------------------------------------------------------------------------

#  DOIs, where known.  Deliberately sparse: an entry absent here exports without
#  a doi field rather than with a guessed one.  Books are usually cited by ISBN
#  rather than DOI and are mostly absent for that reason.
DOIS = {
    "Menter94": "10.2514/3.12149",
    "LaunderSpalding74": "10.1016/0045-7825(74)90029-2",
    "Wilcox88": "10.2514/3.10041",
    "BrooksHughes82": "10.1016/0045-7825(82)90071-8",
    "HughesFranca86": "10.1016/0045-7825(86)90025-3",
    "Olsson05": "10.1016/j.jcp.2005.04.007",
    "RhieChow83": "10.2514/3.8284",
    "Issa86": "10.1016/0021-9991(86)90099-9",
    "Kraichnan67": "10.1063/1.1762301",
    "Germano91": "10.1063/1.857955",
    "Lilly92": "10.1063/1.858280",
}

#  A four-digit year, in parentheses, is the anchor the parser keys on.
_BIB_YEAR_RE = re.compile(r"\((\d{4})[a-z]?\)")
#  The trailing digits of a key, when it ends in digits -- "Menter94" -> 94.
_KEY_YEAR_RE = re.compile(r"(\d{2,4})$")


def _parse_citation(key, text):
    """Split a formatted citation into BibTeX fields.

    Returns a dict with at least ``author``, ``year`` and ``title``; ``journal``
    or ``publisher`` when one can be identified.

    RAISES on anything it cannot parse, by design.  A silently skipped or
    half-parsed entry is the failure mode this whole section exists to prevent.
    """
    m = _BIB_YEAR_RE.search(text)
    if not m:
        #  A DATELESS entry is legitimate for a standing web resource, and there
        #  is exactly one in this corpus: NASA_TMR, a continuously-updated
        #  turbulence-modelling database with no publication year.  It exports as
        #  @misc with a howpublished URL and no year field, which is valid BibTeX.
        #
        #  The condition is deliberately NARROW -- a URL and no year -- rather than
        #  a general fallback.  A loose parser would swallow a genuinely
        #  malformed entry as @misc and emit a reference list that was confidently
        #  wrong, which is the outcome this whole section exists to prevent.  Any
        #  other unparseable entry still raises.
        if "http" not in text:
            raise ValueError(
                f"bibliography entry {key!r} has no parenthesised four-digit "
                f"year and no URL, so it cannot be exported: {text[:70]}...")
        url = re.search(r"(https?://\S+)", text)
        head = text[:url.start()].strip().rstrip(".").strip() if url else text
        #  "Publisher. Title" for a corporate resource: split on the first period.
        bits = [b.strip() for b in head.split(".", 1)]
        author = bits[0]
        title = bits[1].strip().rstrip(".") if len(bits) > 1 and bits[1] else head
        return dict(author=author, title=title, year="",
                    howpublished=url.group(1) if url else "",
                    entrytype="misc")
    year = m.group(1)
    author = text[:m.start()].strip().rstrip(",").strip()
    rest = text[m.end():].lstrip(". ").strip()
    if not author:
        raise ValueError(f"entry {key!r} has no author before the year")
    if not rest:
        raise ValueError(f"entry {key!r} has nothing after the year")

    #  The title runs to the first sentence-ending period followed by a space and
    #  a capital -- venue names begin capitalised.  Abbreviations such as
    #  "J. Comput. Phys." would fool a naive split, so the title is the FIRST such
    #  segment and the remainder is kept WHOLE as the venue rather than split
    #  further.  Under-parsing the venue is harmless; a wrong title is not.
    parts = re.split(r"\.\s+(?=[A-Z])", rest, maxsplit=1)
    title = parts[0].strip().rstrip(".")
    venue = parts[1].strip().rstrip(".") if len(parts) > 1 else ""
    if not title:
        raise ValueError(f"entry {key!r} yielded an empty title")

    out = dict(author=author, year=year, title=title)
    if venue:
        #  A tail carrying digits and a comma marks a journal (volume, pages);
        #  otherwise treat it as a publisher.  Recorded verbatim -- no attempt is
        #  made to split volume from pages, because a wrong split is worse than a
        #  whole string.
        if re.search(r"\d", venue) and "," in venue:
            out["journal"] = venue
            out["entrytype"] = "article"
        else:
            out["publisher"] = venue
            out["entrytype"] = "book"
    else:
        out["entrytype"] = "misc"
    return out


def _bibtex_escape(s):
    """Protect the few characters BibTeX treats specially."""
    return (s.replace("&", r"\&").replace("%", r"\%")
             .replace("_", r"\_").replace("#", r"\#"))


def to_bibtex(keys=None, with_notes=True):
    """Render the bibliography as BibTeX text.

    ``keys`` selects a subset -- useful for a paper citing part of the solver's
    bibliography -- and defaults to everything.  ``with_notes`` emits the "what
    this solver uses it for" note as an ``annote`` field, which is the genuinely
    unusual part of this bibliography and worth carrying across.
    """
    out = ["% Generated by femlib.references.to_bibtex -- do not edit by hand.",
           "% The source of truth is femlib/references.py; regenerate instead.",
           ""]
    for key in (sorted(REFS) if keys is None else list(keys)):
        if key not in REFS:
            raise KeyError(f"unknown bibliography key {key!r}")
        text, note = REFS[key]
        f = _parse_citation(key, text)
        lines = [f"@{f['entrytype']}{{{key},"]
        lines.append(f"  author    = {{{_bibtex_escape(f['author'])}}},")
        lines.append(f"  title     = {{{_bibtex_escape(f['title'])}}},")
        #  A dateless entry emits no year field rather than an empty one: BibTeX
        #  treats `year = {}` as present-but-blank, which some styles render as
        #  "()" in the reference list.
        if f["year"]:
            lines.append(f"  year      = {{{f['year']}}},")
        for field in ("journal", "publisher", "howpublished"):
            if field in f:
                lines.append(f"  {field:<9} = {{{_bibtex_escape(f[field])}}},")
        if key in DOIS:
            lines.append(f"  doi       = {{{DOIS[key]}}},")
        if with_notes and note:
            lines.append(f"  annote    = {{{_bibtex_escape(note)}}},")
        lines.append("}")
        out.append("\n".join(lines))
        out.append("")
    return "\n".join(out)


def verify_bibtex(verbose=True):
    """Every entry exports, and the parsed year agrees with the key.

    Five checks.  The third is the one that makes this more than a smoke test:

      1. Every key in ``REFS`` produces an entry -- ``to_bibtex`` raises rather
         than skipping, so this is really a check that nothing raises.
      2. Every emitted key is unique.
      3. The parsed year AGREES with the year embedded in the key, wherever the
         key ends in digits.  ``Menter94`` must parse to 1994, ``Hysing09`` to
         2009.  An independent second source for the field most likely to be
         mis-parsed, and what distinguishes a verified parser from a regex that
         looked plausible.
      4. Author, title and year are non-empty for every entry.
      5. Every DOI key actually exists in ``REFS``.  A DOI recorded against a key
         that has since been renamed is a silent orphan -- the same class of error
         as the citation-direction bug this module already guards against.
    """
    text = to_bibtex()
    emitted = re.findall(r"^@\w+\{([^,]+),", text, flags=re.M)
    ok_all = len(emitted) == len(REFS)
    ok_unique = len(set(emitted)) == len(emitted)

    #  ---- year cross-check against the key -----------------------------
    mismatches, checked = [], 0
    for key, (citation, _note) in REFS.items():
        f = _parse_citation(key, citation)
        km = _KEY_YEAR_RE.search(key)
        if not km or not f["year"]:
            continue
        digits = km.group(1)
        checked += 1
        if len(digits) == 4:
            #  Unambiguous: the key states the full year.
            if f["year"] != digits:
                mismatches.append(
                    f"{key}: key states {digits}, parsed {f['year']}")
            continue
        #  TWO DIGITS ARE GENUINELY AMBIGUOUS, and guessing the century is the
        #  wrong instinct here.  A first draft mapped 00-30 to the 2000s on the
        #  assumption that the corpus started in 1925 -- it actually spans
        #  1856-2019, and `Prandtl25` is 1925, so that rule produced a false
        #  MISMATCH on a correctly-parsed entry.  The right check is CONSISTENCY,
        #  not inference: the parsed year must simply END in those two digits.
        #  That still catches a transposition (94 parsed as 1949) or an entry
        #  paired with the wrong key, which is what this cross-check is for,
        #  without pretending to know which century a bare "25" means.
        if not f["year"].endswith(digits):
            mismatches.append(
                f"{key}: key ends in {digits}, parsed {f['year']}")
    ok_year = not mismatches

    #  Author and title are required of EVERY entry; year only of dated ones.
    #  The one dateless entry in this corpus is a standing web resource, and
    #  demanding a year of it would either fail the gate or invite a fabricated
    #  date -- so the exemption is explicit and counted rather than silent.
    dateless = [k for k, v in REFS.items() if not _parse_citation(k, v[0])["year"]]
    ok_fields = all(_parse_citation(k, v[0])[fld]
                    for k, v in REFS.items()
                    for fld in ("author", "title"))
    ok_fields &= all(_parse_citation(k, REFS[k][0])["year"]
                     for k in REFS if k not in dateless)

    orphan_dois = sorted(set(DOIS) - set(REFS))
    ok_dois = not orphan_dois

    if verbose:
        print("  BibTeX export:")
        print(f"    entries emitted            : {len(emitted)} of {len(REFS)}"
              f"   [{'OK' if ok_all else 'FAIL'}]")
        print(f"    keys unique                : "
              f"[{'OK' if ok_unique else 'FAIL'}]")
        print(f"    parsed year vs key's year  : {checked} cross-checked"
              f"   [{'OK' if ok_year else 'FAIL'}]")
        for msg in mismatches[:6]:
            print(f"      MISMATCH {msg}")
        print(f"    author/title non-empty, year where dated: "
              f"[{'OK' if ok_fields else 'FAIL'}]"
              + (f"  ({len(dateless)} dateless: {', '.join(dateless)})"
                 if dateless else ""))
        print(f"    DOIs recorded              : {len(DOIS)}, orphans "
              f"{orphan_dois or 'none'}   [{'OK' if ok_dois else 'FAIL'}]")

    return bool(ok_all and ok_unique and ok_year and ok_fields and ok_dois)
