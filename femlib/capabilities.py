# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.capabilities -- WHAT IS ACTUALLY IMPLEMENTED, PER NUMERICAL METHOD
================================================================================

WHY THIS MODULE EXISTS
----------------------
``config.py`` names every choice the solver offers.  It does NOT say which of
those choices a solver actually exists for, and the two are different questions
that have already diverged three times in this project:

  * ``TimeScheme`` documented five members while ``transient_momentum_step``
    implemented three.  The enum called BDF2 "the default unsteady choice" when
    only backward Euler existed.  Found by reading the solver, not by any error.
    A single hand-written rule (``_rule_time_scheme_implemented``) was added to
    cover that ONE enum.
  * ``TurbulenceModel`` declares ``dynamic_smagorinsky``, ``vms_les``, ``ddes``
    and ``sa_neg``.  None of the four is implemented.  ``turbulence/__init__.py``
    advertises "Smagorinsky (constant and dynamic) ... and VMS-LES as the
    flagship"; ``les.py`` lists DDES under "THE MODELS" and states it is
    "implemented here as a length-scale blend on top of Spalart-Allmaras".  No
    such class exists.  Meanwhile ``VanDriest`` and ``Vreman`` ARE implemented
    and are absent from the enum, so the oracle and the CLI cannot reach them.
    The mismatch runs in BOTH directions.
  * ``ElementPair.Q2_P1DC`` is listed in ``INF_SUP_STABLE_PAIRS`` and documented
    as "biquadratic velocity, discontinuous linear pressure ... element-wise mass
    conservation".  ``elements.PAIR_ELEMENTS`` maps it to ``("Q2", None)`` -- no
    pressure space at all.  MEASURED: ``validate()`` ACCEPTS
    ``MIXED + Q2/P1dc`` with no issue whatsoever, and the resulting assembly
    would carry zero pressure degrees of freedom while the configuration claims a
    mixed formulation.

That last one is the argument for this module.  The validity oracle exists
precisely to refuse configurations that will produce numbers without meaning, and
it waved through a mixed formulation with no pressure unknown -- because the
oracle checks ADMISSIBILITY (is this combination mathematically sound?) and never
checked AVAILABILITY (does a solver for it exist?).  Those are two different
failure modes and each needs its own registry.

``gates.py`` already established the pattern for the analogous problem one level
up: "an aggregator that treats a missing check as a neutral note conceals exactly
the gap it exists to reveal, so absence is now a failure."  The same sentence
applies here with "check" replaced by "implementation".

THE DESIGN, AND THE ONE RULE THAT MAKES IT WORK
-----------------------------------------------
Every member of every user-facing enum must be classified as exactly one of:

    IMPLEMENTED   a solver exists.  The entry names WHERE, as
                  ``"module.path:attribute"``, and the gate RESOLVES it -- so a
                  registry claim cannot outlive the code it points at.
    PLANNED       no solver exists.  The entry must give a reason, and that
                  reason must say what is missing rather than merely that
                  something is.

There is deliberately no third state.  A member that is neither is a gate
FAILURE, not a note -- otherwise adding an enum member silently adds an
unimplemented option, which is the whole class of bug this module closes.

WHY THE CLASSIFICATION IS PER METHOD
------------------------------------
This solver carries two independent discretisations, and the user chooses which:

    FEM   unknowns at nodes, physics inside elements   (``femlib.fem``)
    FVM   unknowns at cell centres, physics across faces  (``femlib.fvm``)

Most options are meaningful for only one of them.  ``ElementPair`` is a
finite-element concept and has no FVM meaning at all; ``FvmCoupling`` (SIMPLE,
PISO) is a pressure-coupling algorithm with no FEM meaning.  Others are shared:
both paths consume the same ``Geometry`` and the same ``MeshType``, because
``fvm.mesh.build`` constructs its face-based view from the SAME
``fem.mesh.generate`` output.  Recording support per method is therefore not
bureaucracy -- it is the difference between "not implemented yet" and "not
applicable", and a user is entitled to be told which.

The distinction is encoded as a set of methods per entry:

    methods = {FEM}         a finite-element notion; FVM does not want it
    methods = {FEM, FVM}    shared, and implemented for both
    methods = {}            PLANNED for every method

An option implemented for one method and planned for the other gets TWO entries,
one per method, because the reason differs.

Author: Ali Malakouti Khah
================================================================================
"""

from dataclasses import dataclass, field
from enum import Enum
from importlib import import_module
from typing import Dict, FrozenSet, Optional, Tuple

from . import config as C
from .config import (
    CouplingStrategy,
    ElementPair,
    Formulation,
    FvmCoupling,
    Geometry,
    LinearSolver,
    MeshType,
    NumericalMethod,
    PhysicsModule,
    TimeScheme,
    TurbulenceModel,
    StreamwiseEnds,
    ViscousOperator,
)

FEM = NumericalMethod.FEM
FVM = NumericalMethod.FVM
BOTH = frozenset({FEM, FVM})
FEM_ONLY = frozenset({FEM})
FVM_ONLY = frozenset({FVM})
NEITHER = frozenset()


# =============================================================================
#  SECTION 1 -- THE CAPABILITY RECORD
# =============================================================================

@dataclass(frozen=True)
class Capability:
    """One enum member's implementation status.

    Attributes
    ----------
    methods : frozenset of NumericalMethod
        The numerical methods for which a solver EXISTS.  Empty means the option
        is planned everywhere.
    where : str or None
        ``"module.path:attribute"`` naming the implementation, resolved by the
        gate.  Required whenever ``methods`` is non-empty: a claim that cannot be
        resolved is indistinguishable from a stale one, and stale registry
        entries are what this module exists to prevent.
    reason : str or None
        For a method NOT in ``methods``: what is missing.  Required whenever
        ``methods`` does not cover every method, and it must name the obstacle.
        "Not implemented" restates the status and says nothing, so the gate
        rejects reasons shorter than ``MIN_REASON_CHARS``.
    citation : str or None
        Bibliography key for the method itself, where one exists.  This is how a
        PLANNED entry stays useful: it records where the implementation should
        come from, so the option is a specification rather than a wish.
    note : str or None
        Anything a user should know about the implementation that is not a
        reason for its absence -- a restriction, a measured limitation, or a
        cross-reference to the oracle rule that constrains it further.
    """

    methods: FrozenSet[NumericalMethod]
    where: Optional[str] = None
    reason: Optional[str] = None
    citation: Optional[str] = None
    note: Optional[str] = None

    #  A reason must name an obstacle.  Eight characters is enough to refuse
    #  "no", "TODO" and "not yet" while admitting any real sentence; the check
    #  exists because the FIRST draft of this registry contained three entries
    #  reading exactly "not implemented", which conveys nothing the status field
    #  did not already convey.
    MIN_REASON_CHARS = 24

    def supports(self, method):
        """True when a solver for this option exists under ``method``."""
        return method in self.methods

    @property
    def implemented_anywhere(self):
        return bool(self.methods)


def implemented(where, methods=BOTH, citation=None, note=None):
    """Shorthand for an implemented capability."""
    return Capability(methods=frozenset(methods), where=where,
                      citation=citation, note=note)


def planned(reason, methods=NEITHER, where=None, citation=None, note=None):
    """Shorthand for a capability that is specified but has no solver.

    ``methods`` is the set for which it IS implemented, so ``planned`` with a
    non-empty ``methods`` describes an option available on one path and pending
    on the other -- the common case once two discretisations are carried.
    """
    return Capability(methods=frozenset(methods), where=where, reason=reason,
                      citation=citation, note=note)


# =============================================================================
#  SECTION 2 -- THE REGISTRY
# =============================================================================
#  Keyed by enum class, then by member.  Every member of every enum listed in
#  ``REGISTERED_ENUMS`` must appear, and the gate checks that -- so extending an
#  enum without extending this table is a test failure rather than a silent new
#  option that does nothing.
# -----------------------------------------------------------------------------

_METHOD: Dict[NumericalMethod, Capability] = {
    NumericalMethod.FEM: implemented(
        "femlib.fem.solver:picard_solve", BOTH,
        note="the primary path; every physics module and every gate except the "
             "FVM Poiseuille gate runs here"),
    NumericalMethod.FVM: implemented(
        "femlib.fvm.core:simple", BOTH,
        citation="FerzigerPeric02",
        note="cell-centred collocated SIMPLE with Rhie-Chow face fluxes, "
             "steady and laminar. Shares mesh generation with the FEM path: "
             "fvm.mesh.build wraps fem.mesh.generate, so all geometries and "
             "both cell shapes are available. Gated on Poiseuille only."),
}


_FORMULATION: Dict[Formulation, Capability] = {
    #  ---- implemented, FEM ------------------------------------------------
    Formulation.MIXED: implemented(
        "femlib.fem.solver:assemble_full", FEM_ONLY, "TaylorHood73",
        note="requires an inf-sup stable pair; see rule inf-sup"),
    Formulation.PENALTY: implemented(
        "femlib.fem.assembly:penalty_matrix", FEM_ONLY, "ZTN14",
        note="eliminates pressure; locks on P1, see rule penalty/locking"),
    Formulation.SUPG_PSPG: implemented(
        "femlib.fem.assembly:pspg_matrices", FEM_ONLY, "HughesFranca86",
        note="the default: legitimises equal-order pairs"),
    Formulation.ARTIFICIAL_COMPRESSIBILITY: implemented(
        "femlib.fem.assembly:pressure_mass_matrix", FEM_ONLY, "Chorin67",
        note="does NOT cure inf-sup -- measured non-convergent pressure on "
             "equal-order pairs; the oracle rejects that combination"),
    #  ---- planned ---------------------------------------------------------
    Formulation.GLS: planned(
        "Galerkin/least-squares adds the full residual least-squares term; the "
        "SUPG and PSPG operators exist but the remaining continuity-residual "
        "cross terms are not assembled.",
        citation="HughesFranca86"),
    Formulation.VMS: planned(
        "Variational multiscale needs the fine-scale residual projection that "
        "would also supply VMS-LES; the two should be built together since "
        "they come from one variational principle.",
        citation="Hughes95"),
    Formulation.PROJECTION: planned(
        "Fractional-step pressure projection needs a pressure-Poisson solve "
        "and its own boundary-condition treatment for the intermediate "
        "velocity, neither of which is assembled.",
        citation="Chorin68"),
}


_STREAMWISE_ENDS: Dict[StreamwiseEnds, Capability] = {
    StreamwiseEnds.INFLOW_OUTFLOW: implemented(
        "femlib.fem.assembly:velocity_bcs", FEM_ONLY, "GreshoSani00",
        note="the do-nothing outlet; correct for a developing flow past an "
             "obstacle, an invented boundary for a fully-developed one"),
    StreamwiseEnds.TRACTION_FREE: implemented(
        "femlib.fem.assembly:DirichletBC", FEM_ONLY, "GreshoSani00",
        note="body-force driven with both ends free. Refused by rule "
             "streamwise_ends/traction_free_stress_div with the "
             "stress-divergence operator, which then imposes zero wall shear "
             "at the ends -- measured 6.5e-2 and non-convergent"),
    StreamwiseEnds.PERIODIC: implemented(
        "femlib.fem.assembly:periodic_pairs_x", FEM_ONLY, "ZTN14",
        note="master-slave dof identification; T^T K T verified EXACTLY against "
             "explicit row/column accumulation, and periodic Poiseuille exact to "
             "2.8e-14 for both viscous operators. FVM would need the same done "
             "to its face connectivity"),
}


_VISCOUS_OPERATOR: Dict[ViscousOperator, Capability] = {
    #  BOTH are implemented and BOTH are verified, which is unusual in this
    #  registry and is the point: with a variable viscosity they are different
    #  equations, so the wrong one is not a degraded answer but an answer to
    #  another question.  ``femlib.verification.operators`` measures both against
    #  their own manufactured source (L2 order 3.04 and 2.99) and the Laplacian
    #  form against the physical one (order -0.04, error not falling under a 4x
    #  refinement).  The oracle refuses the Laplacian form whenever mu varies.
    ViscousOperator.LAPLACIAN: implemented(
        "femlib.fem.assembly:viscous_matrix", FEM_ONLY, "GreshoSani00",
        note="correct ONLY for constant mu; refused by rule "
             "viscous_operator/variable_mu when a closure or an interface is "
             "active"),
    ViscousOperator.STRESS_DIVERGENCE: implemented(
        "femlib.fem.assembly:stress_divergence_matrix", FEM_ONLY,
        "GreshoSani00",
        note="required for turbulence and multiphase; couples the velocity "
             "components, so the vv block is genuinely 2x2"),
}


_FVM_COUPLING: Dict[FvmCoupling, Capability] = {    FvmCoupling.SIMPLE: implemented(
        "femlib.fvm.core:simple", FVM_ONLY, "Patankar80_FVM",
        note="steady, with a V/dt pseudo-time term added because the plain "
             "steady form has a growth eigenvalue above 1 on these meshes"),
    FvmCoupling.PISO: implemented(
        "femlib.fvm.transient:piso_step", FVM_ONLY, "Issa86",
        note="transient, n_outer = 1. The H-operator form: u = H/a_P - D grad p, "
             "with the pressure solved for directly rather than as a correction. "
             "Needs the transient FLUX correction, without which the solution "
             "does not converge as dt -> 0 at all (MEASURED 241x on "
             "self-convergence)"),
    FvmCoupling.PIMPLE: implemented(
        "femlib.fvm.transient:piso_step", FVM_ONLY, "Issa86",
        note="PISO with n_outer > 1, the DEFAULT (n_outer = 3). Not a "
             "refinement: two explicit terms -- the high-order convective flux "
             "and the non-orthogonal diffusive correction -- are evaluated once "
             "per outer pass, and with one pass BDF2 drops from order 1.99 to "
             "1.13 while backward Euler is unaffected"),
    FvmCoupling.SIMPLEC: planned(
        "SIMPLE-Consistent retains the neighbour velocity corrections that "
        "SIMPLE drops, which removes the pressure under-relaxation factor. A "
        "change to the STEADY correction equation only, so it is independent of "
        "the transient work and is the cheapest remaining item here. Not yet "
        "written.",
        citation="VanDoormaal84"),
}


_ELEMENT_PAIR: Dict[ElementPair, Capability] = {
    ElementPair.P1_P1: implemented(
        "femlib.fem.elements:PAIR_ELEMENTS", FEM_ONLY, "HughesFranca86",
        note="equal-order; legal only with pressure stabilisation. MEASURED "
             "chequerboard indicator 1.145 on the cylinder at h = 0.014"),
    ElementPair.P2_P1: implemented(
        "femlib.fem.elements:PAIR_ELEMENTS", FEM_ONLY, "TaylorHood73",
        note="inf-sup stable; the trustworthy-pressure default. Chequerboard "
             "0.042 on the same case"),
    ElementPair.P1B_P1: implemented(
        "femlib.fem.elements:PAIR_ELEMENTS", FEM_ONLY, "ArnoldBrezziFortin84",
        note="MINI; cheapest stable triangular pair. Chequerboard 0.137. The "
             "bubble is a GLOBAL unknown -- static condensation was written and "
             "rejected as circular for a nonlinear iterate"),
    ElementPair.Q1_Q1: implemented(
        "femlib.fem.elements:PAIR_ELEMENTS", FEM_ONLY, "HughesFranca86"),
    ElementPair.Q2_Q1: implemented(
        "femlib.fem.elements:PAIR_ELEMENTS", FEM_ONLY, "TaylorHood73"),
    ElementPair.Q1_Q0: implemented(
        "femlib.fem.elements:PAIR_ELEMENTS", FEM_ONLY, "ZTN14",
        note="pressure is element-wise constant and is NOT carried as an "
             "unknown: PAIR_ELEMENTS maps this to (Q1, None). Usable with "
             "PENALTY, where pressure is recovered in post-processing"),

    #  The entry that motivated this module.
    ElementPair.Q2_P1DC: planned(
        "The discontinuous linear pressure space is NOT built: "
        "elements.PAIR_ELEMENTS maps this pair to ('Q2', None), i.e. no "
        "pressure space at all, so a MIXED formulation would assemble zero "
        "pressure unknowns while reporting a mixed run. A P1dc space needs "
        "element-local pressure degrees of freedom, a discontinuous gradient "
        "operator, and its own pressure-recovery path. Until then this pair is "
        "usable only as Q2 velocity with penalty pressure recovery, which is "
        "Q1_Q0's treatment and not what the pair name promises.",
        citation="GreshoSani00",
        note="listed in config.INF_SUP_STABLE_PAIRS, which is true of the pair "
             "MATHEMATICALLY and false of this implementation -- the reason the "
             "oracle accepted MIXED + Q2/P1dc without complaint"),
}


_MESH_TYPE: Dict[MeshType, Capability] = {
    MeshType.STRUCTURED_TRI: implemented(
        "femlib.fem.mesh:structured_mesh", BOTH),
    MeshType.STRUCTURED_QUAD: implemented(
        "femlib.fem.mesh:structured_mesh", BOTH,
        note="cannot conform to a curved boundary; the oracle refuses it on "
             "the cylinder"),
    MeshType.UNSTRUCTURED_TRI: implemented(
        "femlib.fem.mesh:unstructured_tri_mesh", BOTH,
        citation="Persson04",
        note="the only practical choice for a curved boundary"),
    MeshType.UNSTRUCTURED_QUAD: planned(
        "No generator exists. Unstructured quadrilateral meshing needs either "
        "paving or a tri-to-quad merge with a quality criterion; the mesh "
        "self-test's area check would gate it, but nothing produces the cells.",
        citation="Shewchuk02"),
}


_GEOMETRY: Dict[Geometry, Capability] = {
    Geometry.CYLINDER_CHANNEL: implemented(
        "femlib.fem.mesh:geometry_def", BOTH, "SchaferTurek96",
        note="PRIMARY: curved boundary makes element order consequential, and "
             "separation is predicted rather than pinned by a corner"),
    Geometry.BLOCK_CHANNEL: implemented(
        "femlib.fem.mesh:geometry_def", BOTH, "Ateshian18"),
    Geometry.LID_CAVITY: implemented(
        "femlib.fem.mesh:geometry_def", BOTH, "Ghia82"),
    Geometry.BACKWARD_STEP: implemented(
        "femlib.fem.mesh:geometry_def", BOTH, "Gartling90",
        note="the reattachment length is the classic discriminator between "
             "k-epsilon and SST, and no gate uses it yet"),
    Geometry.PLANE_CHANNEL: implemented(
        "femlib.fem.mesh:geometry_def", BOTH),
    Geometry.UNIT_SQUARE: implemented(
        "femlib.fem.mesh:geometry_def", BOTH, "Roache02"),
    Geometry.BUBBLE_CHANNEL: implemented(
        "femlib.fem.mesh:geometry_def", BOTH, "Hysing09"),
}


_TIME_SCHEME: Dict[TimeScheme, Capability] = {
    TimeScheme.STEADY: implemented(
        "femlib.fem.solver:picard_solve", BOTH, "KellyKeyes98"),
    TimeScheme.BACKWARD_EULER: implemented(
        "femlib.fvm.transient:time_coefficients", BOTH,
        note="FEM: solver.transient_momentum_step. FVM: PISO/PIMPLE in "
             "fvm.transient, MEASURED order 1.04 for the time discretisation "
             "in isolation"),
    TimeScheme.BDF2: implemented(
        "femlib.fvm.transient:time_coefficients", BOTH,
        note="FVM caveat, MEASURED: order 1.99 for the time discretisation in "
             "ISOLATION, but ~0.87 for the fully coupled system, where the "
             "pressure-velocity splitting is the limiting term -- backward "
             "Euler and BDF2 land within 30% of each other there. Requires "
             "n_outer >= 2: with the explicit non-orthogonal correction lagged "
             "at one pass, BDF2 falls to 1.13 and backward Euler is unaffected"),
    TimeScheme.GENERALIZED_ALPHA: planned(
        "The FVM path implements backward Euler and BDF2 only. Generalised-alpha "
        "needs its intermediate-level unknown and a consistent initial "
        "acceleration, and the FEM path's experience is that the latter does not "
        "exist for an impulsive start -- so it should not be added to a second "
        "discretisation before the coupled BDF2 order there is understood.",
        methods=FEM_ONLY, where="femlib.fem.solver:transient_momentum_step",
        citation="Jansen00",
        note="FEM: MEASURED infinite-frequency amplification equals rho_inf "
             "exactly (0.50000 / 1.00000); temporal order 1.972-1.998 "
             "warm-started"),
    TimeScheme.CRANK_NICOLSON: planned(
        "Not assembled on either path. transient_momentum_step branches on "
        "'be', 'bdf2' and 'galpha' only. Generalised-alpha at rho_inf = 1 is "
        "second-order and non-dissipative, so it already covers the reason one "
        "would reach for Crank-Nicolson, which is why this has stayed low "
        "priority.",
        citation="Jansen00"),
}


_TURBULENCE: Dict[TurbulenceModel, Capability] = {
    TurbulenceModel.NONE: implemented(
        "femlib.fem.solver:picard_solve", BOTH,
        note="laminar; correct below roughly Re = 1000 on these geometries"),

    #  ---- RANS, implemented (FEM) ----------------------------------------
    TurbulenceModel.MIXING_LENGTH: implemented(
        "femlib.turbulence.rans:MixingLength", FEM_ONLY, "Prandtl25",
        note="algebraic. Recovering kappa here is a CALIBRATION check, not a "
             "model validation -- kappa is an input to l_m = kappa y"),
    TurbulenceModel.SPALART_ALLMARAS: implemented(
        "femlib.turbulence.rans:SpalartAllmaras", FEM_ONLY,
        "SpalartAllmaras94",
        note="c_w1 DERIVED from the log-layer identity, verified to 5.6e-17. "
             "Passes the FROZEN-velocity gate at 0.7%. On the coupled periodic "
             "channel kappa = 0.3847 and B = 4.975, both in tolerance, but the "
             "outer iteration does not converge and the force balance is 3.3% "
             "against a 2% bar -- not yet quotable. The earlier 0.0815 was a "
             "TRACTION-FREE-ends artefact"),
    TurbulenceModel.K_EPSILON: implemented(
        "femlib.turbulence.twoeq:KEpsilon", FEM_ONLY, "LaunderSpalding74",
        note="its own constants imply kappa = 0.4327, not 0.41. Needs wall "
             "functions, which are NOT implemented -- so it is currently usable "
             "only wall-resolved, the regime it is worst in"),
    TurbulenceModel.K_OMEGA_SST: implemented(
        "femlib.turbulence.twoeq:KOmegaSST", FEM_ONLY, "Menter94",
        note="gamma_i derived, matching Menter's published values to 5e-5. Use "
             "the log(omega) form: the direct form spans 16 to 8e12 across a "
             "channel and the residual is set by a handful of wall nodes"),

    #  ---- LES, implemented (FEM) ------------------------------------------
    TurbulenceModel.SMAGORINSKY: implemented(
        "femlib.turbulence.les:Smagorinsky", FEM_ONLY, "Smagorinsky63",
        note="nu_t is FINITE at a wall (measured exponent 0.000 against the "
             "required 3); needs van Driest damping or use WALE"),
    TurbulenceModel.SMAGORINSKY_VAN_DRIEST: implemented(
        "femlib.turbulence.les:VanDriest", FEM_ONLY, "VanDriest56",
        note="added to the enum by this registry: the class existed and no "
             "enum member reached it, so the option was unselectable"),
    TurbulenceModel.WALE: implemented(
        "femlib.turbulence.les:WALE", FEM_ONLY, "NicoudDucros99",
        note="MEASURED near-wall exponent 3 from the algebra alone, with no "
             "wall distance and no damping function"),
    TurbulenceModel.VREMAN: implemented(
        "femlib.turbulence.les:Vreman", FEM_ONLY, "Vreman04",
        note="added to the enum by this registry, as for van Driest"),

    #  ---- planned ---------------------------------------------------------
    TurbulenceModel.SA_NEG: planned(
        "SpalartAllmaras.__init__ accepts negative_variant and stores "
        "self.negative, which is never read by any method: the flag is dead. "
        "The variant needs the modified production and destruction branches "
        "that apply where nu_tilde < 0, plus a diffusion coefficient f_n.",
        citation="Allmaras12"),
    TurbulenceModel.K_OMEGA: implemented(
        "femlib.turbulence.twoeq:KOmegaWilcox", FEM_ONLY, "Wilcox88",
        note="SST with F1 == 1 and no shear-stress limiter, as a subclass so the "
             "difference IS the code. Verified by reduction: identical to SST "
             "where the limiter is inactive (0.0e+00), larger where it engages. "
             "Uses SST's INNER constant set, not the bit-exact 1988 values, so "
             "that blending and the limiter are the only variables"),
    TurbulenceModel.DYNAMIC_SMAGORINSKY: planned(
        "Needs a test filter. On an unstructured triangular mesh the natural "
        "choice is an element-patch average, which does not exist. The Germano "
        "identity then gives C_s an exact consistency check, so the gate is "
        "clear once the filter is built.",
        citation="Germano91",
        note="advertised as implemented by turbulence/__init__.py"),
    TurbulenceModel.VMS_LES: planned(
        "Requires the fine-scale residual projection that Formulation.VMS also "
        "needs; the two share one variational principle and should be built "
        "together. This is the natural LES for a stabilised finite element "
        "code and the right flagship, but it is a formulation change, not a "
        "closure addition.",
        citation="Bazilevs07",
        note="advertised as 'the flagship' by turbulence/__init__.py"),
    TurbulenceModel.DDES: planned(
        "les.py lists DDES under 'THE MODELS' and states it is implemented as "
        "a length-scale blend on Spalart-Allmaras. No such class exists. It "
        "needs the SA length scale replaced by min(d, C_DES Delta) plus the "
        "shielding function f_d, and it presupposes a coupled SA that works -- "
        "which is the open item above.",
        citation="Spalart06",
        note="in 2-D this hybridises a defensible model with an indefensible "
             "one, so it is low priority regardless of effort"),
}

#  Every RANS and LES closure above is FEM-only, and the reason is one obstacle
#  rather than one per model: the FVM path has no eddy-viscosity hook.  Recording
#  it once, here, keeps twelve entries from repeating the same sentence.
FVM_TURBULENCE_OBSTACLE = (
    "The FVM path has no eddy-viscosity coupling: fvm.core.simple takes a "
    "scalar mu. The pieces needed are small and shared -- fvm.core."
    "transport_system is already a general advection-diffusion solver with "
    "limited convection, which is what k, epsilon, omega and nu_tilde need, so "
    "the work is a face-interpolated mu_eff, wall-distance on the face-based "
    "mesh, and the production term from the cell-gradient reconstruction."
)


_PHYSICS: Dict[PhysicsModule, Capability] = {
    PhysicsModule.HEAT: implemented(
        "femlib.physics.scalar:heat_field", FEM_ONLY, "BirdStewart07"),
    PhysicsModule.SPECIES: implemented(
        "femlib.physics.scalar:species_field", FEM_ONLY, "BirdStewart07"),
    PhysicsModule.CONJUGATE_HEAT: implemented(
        "femlib.physics.scalar:conjugate_heat_field", FEM_ONLY),
    PhysicsModule.LEVEL_SET: implemented(
        "femlib.physics.levelset:advect", FEM_ONLY, "Olsson05",
        note="the SUPPORTED multiphase path. Hysing case 1: rise velocity "
             "2.7%, centre of mass 1.2%, circularity 7.8%. Surface tension has "
             "THREE discretisations: CSF, balanced CSF, and Laplace-Beltrami "
             "(femlib.physics.surface_tension), the last computing no curvature "
             "at all -- dp within 0.07-0.46% against CSF's 0.31-5.52%, but a "
             "spurious current 5-10x LARGER. An ENRICHED pressure space "
             "(femlib.physics.cutfem, shifted-Heaviside XFEM on the pressure "
             "nodes of cut elements, with cut quadrature exact to 2e-15) is "
             "available on top of any of the three: it cuts the dp error from "
             "1.58% to 0.01% and the current by 1.3-3.0x. It does NOT remove the "
             "current, which REFUTES the original diagnosis that the residual "
             "was purely a pressure-representation defect -- the LB force is "
             "exact for the reconstructed POLYGON, whose relaxation toward a "
             "circle is physical. Pick by which error matters: curvature or "
             "force balance. The MASS-MOMENTUM PAIRING is characterised in "
             "femlib.physics.mass_momentum (three forms, verified standalone; "
             "the production driver still uses 'convective' and switching its "
             "default needs the Hysing benchmark re-run, which is a benchmark "
             "not a gate): 'convective' "
             "preserves a free stream and a uniform density exactly "
             "but its convection block's column sums do not vanish -- a "
             "non-monotone momentum defect above 4% that refinement does not "
             "remove; 'consistent' is exact on free stream AND momentum, at the "
             "price of an O(h^2.00) uniform-density defect. No form gets all "
             "three; the density-ratio amplification the literature attributes to "
             "this was MEASURED ABSENT here (1.04x across a 1000x ratio). "
             "INTERFACE-ADAPTED REFINEMENT is available via "
             "femlib.fem.refine.refine_to_band (red-green, narrow band marked "
             "geometrically as the cut elements dilated by n node rings): it "
             "reaches a uniformly-refined mesh's interface accuracy at 66% of the "
             "nodes. It must be followed by levelset.reinitialise -- MEASURED, "
             "prolongation alone leaves the interface error bit-identical, "
             "because exact prolongation means the refined mesh carries no new "
             "information about phi. WETTING: femlib.physics.wetting adds a "
             "prescribed contact angle (n_G.n_w = -cos theta, exact to 6e-12) "
             "and NAVIER SLIP as a genuine Robin boundary condition -- the first "
             "in this project, and it needed boundary-edge topology the FEM side "
             "did not have. The two are inseparable: no-slip makes the "
             "dissipation at a moving contact line diverge LOGARITHMICALLY "
             "(measured: constant increment per mesh halving), so a contact "
             "angle without a slip length is not a well-posed problem. The "
             "DYNAMIC angle is deliberately not gated -- Cox-Voinov's cutoff is "
             "a modelling input, not a solver property. SURFACTANT + MARANGONI: "
             "femlib.physics.surfactant puts an interface-confined scalar on the "
             "reconstructed contour as a P1 field on a 1-D mesh (surface mass and "
             "stiffness are closed forms, so no quadrature error enters; total "
             "surfactant conserved to 1e-15 as an identity). Marangoni needs NO "
             "separate term and NO change to laplace_beltrami: the same form with "
             "a varying sigma already contains the tangential stress alongside "
             "the curvature stress, verified by the weak identity with two test "
             "fields. Adsorption kinetics and surface viscosity are NOT "
             "implemented and are named as omissions"),
    PhysicsModule.VOF: implemented(
        "femlib.physics.vof:fct_step", BOTH, "HirtNichols81",
        note="TWO INDEPENDENT PATHS, one per discretisation. FVM: GEOMETRIC "
             "(PLIC) in femlib.fvm.plic -- the first multiphase capability on "
             "the finite-volume path. Reconstructs an explicit interface segment "
             "per cell with the volume constraint met to 3.7e-14 by direct "
             "quadratic inversion rather than iteration, and LVIRA normals "
             "[PilliodPuckett04] that reproduce a straight interface to 8.5e-09 "
             "rad where gradient normals leave 0.31-0.69. Sharp by construction; "
             "conservation exact by flux antisymmetry; boundedness is NOT "
             "automatic and the measured excursion (8.8e-03 at CFL 0.2, from "
             "unsplit donating-region overlap) sets the usable CFL. No curvature, "
             "hence no surface tension on this path yet -- a PLIC interface is "
             "discontinuous between cells, so CLSVOF [SussmanPuckett00] is the "
             "route. FEM: ALGEBRAIC, with FEM-FCT. The P1 restriction is LIFTED "
             "by "
             "fct_step(iso_p2=True), which transports on the P1 medial "
             "subdivision of a P2 parent -- same nodes, 4x elements, so no field "
             "is interpolated. MEASURED: the parent's lumped mass has 92 "
             "NEGATIVE entries and the limiter fails at step 0 with a division "
             "error; the sub-mesh has 0. Velocity stays P2 for inf-sup. "
             "c_alpha still defaults to 0. Superseded note follows: Restricted "
             "to P1: the limiter divides "
             "by the lumped mass and INT N_vertex = 0 exactly on a P2 "
             "triangle. c_alpha defaults to 0 -- compression is bounded but "
             "not yet accurate"),
    PhysicsModule.POROUS: implemented(
        "femlib.physics.porous:darcy_matrix", FEM_ONLY, "Brinkman49",
        note="Darcy-Brinkman-Forchheimer. The Darcy term is linear with a "
             "scalar coefficient, so its weak form IS a mass matrix weighted by "
             "mu/K and it reuses assembly.mass_matrix"),
    PhysicsModule.MHD: implemented(
        "femlib.physics.mhd:lorentz_matrix", FEM_ONLY, "Davidson01",
        note="quasi-static, Rm << 1, imposed field"),
    PhysicsModule.FSI: implemented(
        "femlib.physics.fsi:VIVCase", FEM_ONLY, "TurekHron06",
        note="rigid-body VIV. Newmark order 1.99-2.00, ALE geometric "
             "conservation to 8.5e-15. Loose coupling is UNCONDITIONALLY "
             "unstable below m* = 1 -- bracketed at 1.01/0.99"),
    PhysicsModule.ADJOINT: implemented(
        "femlib.physics.adjoint:adjoint_gradient", FEM_ONLY, "Othmer08",
        note="Stokes-Brinkman only: a Navier-Stokes adjoint needs "
             "newton_jacobian transposed, and with SUPG active the Jacobian "
             "omits the stabilisation derivative"),
    PhysicsModule.PARTICLES: planned(
        "No Lagrangian tracker exists. It needs point location on an "
        "unstructured mesh, velocity interpolation at particle positions, and a "
        "drag law with its own time-step limit. One-way coupling makes it "
        "independent of everything else, which is why it is separable -- but "
        "nothing is written.",
        citation="CliftGraceWeber78"),
}


_COUPLING: Dict[CouplingStrategy, Capability] = {
    CouplingStrategy.SEGREGATED: implemented(
        "femlib.physics.scalar:solve_coupled", BOTH,
        note="the default: each field in turn, iterated to a fixed point"),
    CouplingStrategy.ONE_WAY: implemented(
        "femlib.physics.scalar:solve_scalar", BOTH,
        note="correct ONLY for a field that does not affect momentum"),
    CouplingStrategy.MONOLITHIC: planned(
        "No physics module assembles into a single system with momentum. The "
        "closest thing implemented is scalar.newton_two_field, which IS "
        "monolithic in (k, epsilon) but not with the flow, and "
        "conjugate_heat_field, which is monolithic across a material interface "
        "rather than across fields. A flow-plus-scalar monolithic system needs "
        "the off-diagonal coupling blocks -- buoyancy with respect to "
        "temperature, and the eddy-viscosity derivative -- neither of which is "
        "assembled.",
        note="scalar.newton_two_field is the pattern to extend"),
}


_LINEAR_SOLVER: Dict[LinearSolver, Capability] = {
    LinearSolver.SPSOLVE: implemented(
        "femlib.fem.solver:solve_linear", BOTH, "Davis06",
        note="the default. MEASURED: tied with GMRES+ILU at 29k DOF "
             "(0.52s vs 0.51s), so the direct solve is not yet the bottleneck"),
    LinearSolver.GMRES_ILU: implemented(
        "femlib.fem.solver:solve_linear", BOTH, "Saad03",
        note="ILU fills to 10.6x and then needs 3 iterations -- nearly a direct "
             "solve wearing a Krylov hat. UNTESTED on a long transient run, "
             "which is the case it exists for"),
}


#  ---------------------------------------------------------------------------
#  The registry of registries.  Adding an enum to ``config`` that a user can
#  select means adding it here; the gate checks the enums it knows about are
#  complete, and ``REGISTERED_ENUMS`` is what "knows about" means.
#  ---------------------------------------------------------------------------
CAPABILITIES: Dict[type, Dict[Enum, Capability]] = {
    NumericalMethod: _METHOD,
    Formulation: _FORMULATION,
    ViscousOperator: _VISCOUS_OPERATOR,
    StreamwiseEnds: _STREAMWISE_ENDS,
    FvmCoupling: _FVM_COUPLING,
    ElementPair: _ELEMENT_PAIR,
    MeshType: _MESH_TYPE,
    Geometry: _GEOMETRY,
    TimeScheme: _TIME_SCHEME,
    TurbulenceModel: _TURBULENCE,
    PhysicsModule: _PHYSICS,
    CouplingStrategy: _COUPLING,
    LinearSolver: _LINEAR_SOLVER,
}

REGISTERED_ENUMS = tuple(CAPABILITIES)

#  Options that are a concept of ONE method only, so "not supported by the
#  other" is "not applicable" rather than "not implemented yet".  The oracle
#  uses this to choose between two very different messages.
METHOD_SPECIFIC: Dict[type, NumericalMethod] = {
    Formulation: FEM,
    ElementPair: FEM,
    ViscousOperator: FEM,
    StreamwiseEnds: FEM,
    FvmCoupling: FVM,
}


# =============================================================================
#  SECTION 3 -- QUERIES
# =============================================================================

def capability(member):
    """Return the Capability for an enum member, or None if unregistered."""
    table = CAPABILITIES.get(type(member))
    return None if table is None else table.get(member)


def is_applicable(member, method):
    """False when the option is a concept belonging to a DIFFERENT method.

    ``ElementPair`` under FVM is the canonical case: there is nothing to
    implement, because a cell-centred finite volume method has no velocity
    interpolation pair.  Distinguishing this from "planned" matters because the
    two demand different actions from the user -- change the option, versus
    change the method.
    """
    owner = METHOD_SPECIFIC.get(type(member))
    return owner is None or owner is method


def is_implemented(member, method):
    """True when a solver exists for this option under this method."""
    cap = capability(member)
    return bool(cap) and cap.supports(method)


def unimplemented_reason(member, method):
    """Why ``member`` is unavailable under ``method``, or None if it is available.

    The FVM turbulence obstacle is substituted in here rather than repeated in
    twelve registry entries, because it is one obstacle: the FVM momentum
    assembly takes a scalar viscosity.
    """
    cap = capability(member)
    if cap is None:
        return f"'{member}' is not registered in femlib.capabilities"
    if cap.supports(method):
        return None
    if isinstance(member, TurbulenceModel) and method is FVM \
            and member is not TurbulenceModel.NONE:
        return FVM_TURBULENCE_OBSTACLE
    if isinstance(member, PhysicsModule) and method is FVM:
        return (f"the FVM path carries no physics modules: "
                f"{cap.reason or 'implemented for FEM only'}")
    return cap.reason or "no reason recorded"


def available(enum_cls, method):
    """Members of ``enum_cls`` that are usable under ``method``, in enum order."""
    table = CAPABILITIES.get(enum_cls, {})
    return [m for m in enum_cls if m in table and table[m].supports(method)]


def pending(enum_cls, method=None):
    """Members that are registered but unavailable (for ``method``, or anywhere)."""
    table = CAPABILITIES.get(enum_cls, {})
    if method is None:
        return [m for m in enum_cls
                if m in table and not table[m].implemented_anywhere]
    return [m for m in enum_cls
            if m in table and not table[m].supports(method)]


def summary(method=None, include_pending=True):
    """Printable inventory of what is available, and what is not and why."""
    lines = ["=" * 78,
             "  CAPABILITY INVENTORY" +
             (f" -- method = {method.value}" if method else ""),
             "=" * 78]
    methods = [method] if method else list(NumericalMethod)
    for enum_cls in REGISTERED_ENUMS:
        table = CAPABILITIES[enum_cls]
        owner = METHOD_SPECIFIC.get(enum_cls)
        head = enum_cls.__name__
        if owner is not None:
            head += f"   [{owner.value}-only concept]"
        lines.append(f"\n  {head}")
        for m in enum_cls:
            cap = table.get(m)
            if cap is None:
                lines.append(f"    {m.value:<26} UNREGISTERED")
                continue
            tags = [k.value for k in methods if cap.supports(k)]
            state = ",".join(tags) if tags else "planned"
            lines.append(f"    {m.value:<26} {state}")
            if cap.note:
                lines.append(f"        note: {cap.note}")
            if include_pending and not tags and cap.reason:
                lines.append(f"        pending: {cap.reason}")
    lines.append("=" * 78)
    return "\n".join(lines)


# =============================================================================
#  SECTION 4 -- THE COVERAGE GATE
# =============================================================================
#  Modelled directly on ``gates.coverage_report``, and for the same reason: a
#  registry that silently tolerates a gap conceals exactly what it exists to
#  reveal.  Six checks, each with a falsification test below.
# -----------------------------------------------------------------------------

def coverage_report(capabilities=None, registered_enums=None):
    """Check the registry against the enums and against the code.

    Returns ``(ok, problems, stats)``.  Six failure modes are refused:

      1.  an enum member with no registry entry  -- a new option that silently
          does nothing, the failure this module exists to prevent;
      2.  a registry entry for a member the enum no longer has  -- a ghost;
      3.  an IMPLEMENTED entry with no ``where``  -- an unfalsifiable claim;
      4.  a ``where`` that does not RESOLVE  -- a stale claim, which is the same
          thing as a false one;
      5.  a PLANNED entry with no reason, or a reason too short to name an
          obstacle;
      6.  a method-specific option claiming support on the method it does not
          belong to  -- ``ElementPair`` usable under FVM, say, which would be a
          category error rather than a feature.
    """
    caps = CAPABILITIES if capabilities is None else capabilities
    enums = REGISTERED_ENUMS if registered_enums is None else registered_enums

    problems = []
    n_impl = n_planned = 0

    for enum_cls in enums:
        table = caps.get(enum_cls)
        if table is None:
            problems.append(f"{enum_cls.__name__}: registered as an enum to "
                            f"cover, but has no capability table")
            continue

        members = set(enum_cls)

        #  (1) every member classified
        for m in enum_cls:
            if m not in table:
                problems.append(
                    f"{enum_cls.__name__}.{m.name}: no capability entry. Every "
                    f"member must be IMPLEMENTED (with a resolvable 'where') or "
                    f"PLANNED (with a reason naming the obstacle).")

        #  (2) no ghosts
        for m in table:
            if m not in members:
                problems.append(f"{enum_cls.__name__}: entry for '{m}', which "
                                f"is not a member of the enum")

        owner = METHOD_SPECIFIC.get(enum_cls)

        for m, cap in table.items():
            if m not in members:
                continue
            if cap.implemented_anywhere:
                n_impl += 1
                #  (3) claims must be falsifiable
                if not cap.where:
                    problems.append(
                        f"{enum_cls.__name__}.{m.name}: claims implementation "
                        f"but names no 'where', so the claim cannot be checked "
                        f"and cannot go stale visibly")
                #  (4) ... and must resolve
                elif not _resolves(cap.where):
                    problems.append(
                        f"{enum_cls.__name__}.{m.name}: 'where' = "
                        f"{cap.where!r} does not resolve. A registry claim that "
                        f"outlives its code is a false claim.")
                #  (6) method-specific options must not claim the other method
                if owner is not None:
                    stray = {k.value for k in cap.methods if k is not owner}
                    if stray:
                        problems.append(
                            f"{enum_cls.__name__}.{m.name}: claims support "
                            f"under {sorted(stray)}, but {enum_cls.__name__} is "
                            f"a {owner.value}-only concept. This is 'not "
                            f"applicable', not 'implemented'.")
            else:
                n_planned += 1

            #  (5) an absent implementation owes a reason, for every method the
            #      option is APPLICABLE to but unimplemented for
            if not _reason_is_covered(enum_cls, m, cap):
                problems.append(
                    f"{enum_cls.__name__}.{m.name}: unavailable for "
                    f"{sorted(k.value for k in _applicable_methods(enum_cls) - cap.methods)} "
                    f"and gives no usable reason. "
                    f"'{(cap.reason or '')[:30]}' does not name an obstacle "
                    f"(needs >= {Capability.MIN_REASON_CHARS} chars).")

    stats = dict(n_enums=len(enums), n_implemented=n_impl, n_planned=n_planned,
                 n_problems=len(problems))
    return (not problems), problems, stats


def _applicable_methods(enum_cls):
    """The methods for which ``enum_cls`` is a meaningful concept at all.

    For a method-specific enum this is the single owning method: an element pair
    is not "unimplemented for FVM", it is not a finite-volume notion.  Getting
    this distinction wrong in either direction is a real failure -- MEASURED: the
    first version of check (5) exempted every method-specific enum outright, so
    ``Formulation.GLS`` with the reason "TODO" passed. The exemption belongs to
    the CROSS-METHOD absence, not to the option's own method.
    """
    owner = METHOD_SPECIFIC.get(enum_cls)
    return frozenset({owner}) if owner is not None else frozenset(NumericalMethod)


def _reason_is_covered(enum_cls, member, cap):
    """True when every unimplemented-but-applicable method is explained.

    Three legitimate explanations:
      * there is nothing unexplained -- the entry covers every method the option
        applies to (``_applicable_methods``), so the option is fully available;
      * a shared obstacle recorded ONCE rather than repeated per entry: the FVM
        eddy-viscosity hook covers twelve turbulence models, and the absence of
        FVM physics modules covers ten;
      * an entry-specific reason long enough to name what is missing.
    """
    missing = _applicable_methods(enum_cls) - cap.methods
    if not missing:
        return True
    #  Shared obstacles, each stated once at module scope.
    if enum_cls is TurbulenceModel and cap.methods and missing == FVM_ONLY:
        return True                      # FVM_TURBULENCE_OBSTACLE
    if enum_cls is PhysicsModule and cap.methods == FEM_ONLY:
        return True                      # the FVM physics absence, one obstacle
    reason = (cap.reason or "").strip()
    return len(reason) >= Capability.MIN_REASON_CHARS


def _resolves(where):
    """True when ``"module.path:attribute"`` names something that exists."""
    try:
        mod_name, _, attr = str(where).partition(":")
        mod = import_module(mod_name)
    except Exception:
        return False
    if not attr:
        return True
    return hasattr(mod, attr)


def _self_test(verbose=True):
    """Callable gate: the registry is complete, resolvable, AND discriminating.

    Two halves, and the second is the load-bearing one.  Checking only that the
    real registry passes would be satisfied by a coverage function that returns
    True unconditionally -- the same mistake ``config._self_test`` records about
    testing only rejection.  So each check is also given input it MUST refuse.
    """
    ok, problems, stats = coverage_report()

    #  ---- falsification: each check must refuse its own bad input ----------
    real = CAPABILITIES
    a_planned = TurbulenceModel.DDES
    a_done = TurbulenceModel.WALE

    def variant(enum_cls, changes):
        """A copy of the real registry with one table amended."""
        d = {k: dict(v) for k, v in real.items()}
        d[enum_cls].update(changes)
        return d

    def without(enum_cls, member):
        """A copy of the real registry with one entry removed."""
        d = {k: dict(v) for k, v in real.items()}
        d[enum_cls].pop(member)
        return d

    falsifications = [
        ("an enum member with no entry",
         without(TurbulenceModel, a_planned)),
        ("an entry for a member the enum does not have",
         variant(TurbulenceModel, {"ghost_model": planned(
             "a member that does not exist in the enum at all")})),
        ("an implemented claim with no 'where'",
         variant(TurbulenceModel, {a_done: Capability(methods=FEM_ONLY)})),
        ("a 'where' that does not resolve",
         variant(TurbulenceModel, {
             a_done: implemented("femlib.turbulence.les:NoSuchClass",
                                 FEM_ONLY)})),
        ("a planned entry whose reason names no obstacle",
         variant(Formulation, {Formulation.GLS: planned("TODO")})),
        ("a FEM-only concept claiming FVM support",
         variant(ElementPair, {ElementPair.P2_P1: implemented(
             "femlib.fem.elements:PAIR_ELEMENTS", BOTH)})),
    ]

    refused = []
    for label, caps in falsifications:
        bad_ok, bad_problems, _ = coverage_report(capabilities=caps)
        refused.append((label, not bad_ok, bad_problems[:1]))

    n_refused = sum(1 for _, r, _ in refused if r)
    all_refused = n_refused == len(falsifications)
    passed = ok and all_refused

    if verbose:
        print("=" * 78)
        print("  CAPABILITY REGISTRY GATE")
        print("=" * 78)
        print(f"  enums covered      : {stats['n_enums']}")
        print(f"  implemented entries: {stats['n_implemented']}")
        print(f"  planned entries    : {stats['n_planned']}")
        print(f"  registry problems  : {stats['n_problems']}")
        for p in problems:
            print(f"    PROBLEM: {p}")
        print("-" * 78)
        print(f"  FALSIFICATION -- each check must refuse its own bad input:")
        for label, was_refused, first in refused:
            mark = "refused" if was_refused else "*** ACCEPTED ***"
            print(f"    {label:<48} {mark}")
            if not was_refused:
                print(f"        (the check did not fire)")
        print(f"    {n_refused} of {len(falsifications)} refused")
        print("-" * 78)
        print(f"  >>> CAPABILITY REGISTRY GATE "
              f"{'PASSED' if passed else 'FAILED'} <<<")
        print("=" * 78)

    return dict(passed=passed, problems=problems, n_refused=n_refused,
                n_falsifications=len(falsifications), **stats)


if __name__ == "__main__":
    _self_test()
    print()
    print(summary())
