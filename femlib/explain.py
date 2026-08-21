# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.explain -- WHAT THE SOLVER TELLS YOU BEFORE IT SOLVES
================================================================================

WHY THIS MODULE EXISTS
----------------------
A solver that prints only numbers teaches nothing, and worse, it invites the
numbers to be quoted without their assumptions.  This module holds the
descriptions the front end prints when a case, a method or a model is chosen:
the governing equations, the discretisation actually being used, the
literature the implementation follows, and the limitations that apply.

Everything here resolves its citation keys through ``femlib.references``, the
same module the solver's source comments and the manual both use.  A key that
does not exist raises rather than printing a bracketed word that looks like a
reference -- the strict-``cite`` rule applied to the user interface.

WHAT GOES IN A DESCRIPTION
--------------------------
Four fields, and the fourth is the one that matters:

    equations     what is being solved, in plain ASCII
    method        how it is discretised, and what that choice implies
    refs          citation keys -- the literature the code follows
    caveats       what this model CANNOT tell you

A description without caveats would be marketing.  Every entry here carries
them, and for the two-dimensional turbulence models they are the most
important thing on the screen.

Author: Ali Malakouti Khah
================================================================================
"""

import textwrap

from . import references as R


# =============================================================================
#  SECTION 1 -- THE DESCRIPTION RECORD
# =============================================================================

class Description:
    """One explainable thing: a case, a method, or a physics model."""

    def __init__(self, title, summary, equations=(), method="", refs=(),
                 caveats=(), verified=""):
        self.title = title
        self.summary = summary
        self.equations = tuple(equations)
        self.method = method
        self.refs = tuple(refs)
        self.caveats = tuple(caveats)
        self.verified = verified

    def render(self, width=78, show_refs=True):
        """Format for the terminal.  Returns a string; prints nothing."""
        w = width
        out = []
        out.append("=" * w)
        out.append(f"  {self.title}")
        out.append("=" * w)
        out.append("")
        out.extend(textwrap.wrap(self.summary, w - 2,
                                 initial_indent="  ", subsequent_indent="  "))

        if self.equations:
            out.append("")
            out.append("  GOVERNING EQUATIONS")
            out.append("  " + "-" * (w - 4))
            #  Each entry is one line of the display; an empty entry is a
            #  deliberate blank.  Joining without inserting extra blanks keeps
            #  a multi-line equation visually together.
            for eq in self.equations:
                out.append(("      " + eq).rstrip())
            out.append("")

        if self.method:
            out.append("  DISCRETISATION")
            out.append("  " + "-" * (w - 4))
            out.extend(textwrap.wrap(self.method, w - 6,
                                     initial_indent="      ",
                                     subsequent_indent="      "))
            out.append("")

        if self.verified:
            out.append("  VERIFIED AGAINST")
            out.append("  " + "-" * (w - 4))
            out.extend(textwrap.wrap(self.verified, w - 6,
                                     initial_indent="      ",
                                     subsequent_indent="      "))
            out.append("")

        if self.caveats:
            out.append("  LIMITATIONS -- READ BEFORE QUOTING ANY RESULT")
            out.append("  " + "-" * (w - 4))
            for c in self.caveats:
                out.extend(textwrap.wrap(c, w - 8,
                                         initial_indent="      * ",
                                         subsequent_indent="        "))
            out.append("")

        if show_refs and self.refs:
            out.append("  REFERENCES")
            out.append("  " + "-" * (w - 4))
            for key in self.refs:
                #  Resolves through the solver's own bibliography.  An unknown
                #  key raises here rather than printing something that merely
                #  looks like a citation.
                citation = R.REFS[key][0]
                usage = R.REFS[key][1]
                out.append(f"      [{key}]")
                out.extend(textwrap.wrap(citation, w - 12,
                                         initial_indent="          ",
                                         subsequent_indent="          "))
                out.extend(textwrap.wrap("Used for: " + usage, w - 12,
                                         initial_indent="          ",
                                         subsequent_indent="          "))
                out.append("")

        out.append("=" * w)
        return "\n".join(out)


# =============================================================================
#  SECTION 2 -- THE TWO DISCRETISATION METHODS
# =============================================================================

METHODS = {
    "fem": Description(
        title="FINITE ELEMENT METHOD (FEM)",
        summary=(
            "The solution is expanded in piecewise-polynomial basis functions "
            "attached to mesh NODES, and the equations are enforced in an "
            "integral (weak) sense against test functions. Continuity between "
            "elements happens automatically when overlapping contributions are "
            "summed."),
        equations=[
            "Weak form of momentum, for all test functions w:",
            "",
            "  INT rho w.(du/dt) + INT rho w.(u.grad)u",
            "      + INT mu grad(w):grad(u) - INT p div(w)  =  INT w.f",
            "",
            "  INT q div(u) = 0        for all pressure tests q",
        ],
        method=(
            "Unknowns live at nodes. Velocity and pressure spaces cannot be "
            "chosen independently: they must satisfy the inf-sup (LBB) "
            "condition, or the pressure admits a spurious chequerboard mode. "
            "This solver offers inf-sup-stable pairs (Taylor-Hood P2/P1, MINI) "
            "and stabilised equal-order pairs (SUPG/PSPG)."),
        refs=("ZTN14", "GreshoSani00", "Brezzi91", "HughesFranca86"),
        verified=(
            "Schafer-Turek cylinder at Re=20: C_D = 5.5802 against a reference "
            "band of 5.5700-5.5900, and pressure drop 0.1174 against "
            "0.1172-0.1176. Two independent force calculations agree to 0.07%."),
        caveats=(
            "The element pair is not a free choice. An equal-order pair "
            "without stabilisation is REFUSED by the validity oracle, because "
            "it converges to a polluted pressure rather than failing loudly.",
            "Conservation is global, not local: the finite element method does "
            "not enforce a discrete balance cell by cell the way the finite "
            "volume method does. For interface transport this project "
            "recovers it explicitly, with FEM-FCT flux limiting.",
        )),

    "fvm": Description(
        title="FINITE VOLUME METHOD (FVM)",
        summary=(
            "The domain is divided into control volumes and the equations are "
            "integrated over each one, converting volume integrals of "
            "divergences into FLUXES through the faces. Whatever leaves one "
            "cell enters its neighbour -- as the same number with a sign -- so "
            "conservation is structural rather than approximate."),
        equations=[
            "Integral (control-volume) form, per cell P:",
            "",
            "  d/dt INT_V phi dV  +  SUM_faces [ mdot_f phi_f",
            "                                    - Gamma A_f (dphi/dn)_f ]",
            "                     =  S_P V_P",
            "",
            "with the face mass flux from Rhie-Chow interpolation:",
            "",
            "  u_f.n = (u_f.n)_interpolated - D_f [ (p_N - p_P)/d",
            "                                       - (grad p)_f . n ]",
        ],
        method=(
            "Unknowns live at CELL CENTRES, all of them at the same point "
            "(a collocated arrangement). That admits the same chequerboard "
            "pressure mode the inf-sup condition describes on the FEM side, "
            "and the cure is completely different: the face flux is "
            "reconstructed from the momentum equation so that it carries an "
            "explicit face-normal pressure difference. Pressure and velocity "
            "are then coupled by the SIMPLE algorithm."),
        refs=("FerzigerPeric02", "RhieChow83", "Patankar80_FVM", "Jasak96",
              "VanLeer74"),
        verified=(
            "Plane-channel Poiseuille flow: peak velocity within 0.5% of the "
            "exact parabola, spurious cross-flow 7.9e-04, and a continuity "
            "defect of 2.3e-17 -- machine zero, because the corrected face "
            "fluxes are divergence-free by construction."),
        caveats=(
            "On a triangular mesh the line joining two cell centres is never "
            "perpendicular to their shared face. The resulting "
            "non-orthogonality MUST be corrected explicitly; without it the "
            "operator is inconsistent and its error does not vanish under "
            "refinement (measured here: 10.5% -> 11.6% while refining).",
            "The zero-gradient outlet is exact only for fully-developed flow. "
            "It leaves an O(1) error in the last cell layer -- measured at "
            "20.8% against 0.9% mid-channel -- so quantities are reported away "
            "from the outlet.",
            "A flow driven by a body force with zero-gradient conditions at "
            "both ends is ILL-POSED: nothing fixes the streamwise pressure "
            "level. Measured here, the pressure built a counter-gradient and "
            "the profile came out 37% low while every convergence measure "
            "said the solve had converged.",
        )),
}


# =============================================================================
#  SECTION 3 -- PHYSICS MODELS
# =============================================================================

MODELS = {
    "laminar": Description(
        title="LAMINAR FLOW (no turbulence model)",
        summary=(
            "The Navier-Stokes equations solved directly, with the molecular "
            "viscosity only. Correct wherever the flow is genuinely laminar."),
        equations=[
            "rho (du/dt + (u.grad)u) = -grad p + mu lap(u) + f",
            "div(u) = 0",
        ],
        method="No closure. The viscosity is the physical one.",
        refs=("ZTN14", "BirdStewart07"),
        caveats=(
            "Above about Re = 5000 in two dimensions this is not a laminar "
            "computation but an UNDER-RESOLVED direct simulation: the result "
            "then depends on the mesh instead of converging with it. The "
            "validity oracle warns at that threshold.",
        )),

    "mixing_length": Description(
        title="MIXING-LENGTH MODEL (algebraic, zero-equation)",
        summary=(
            "The simplest closure: eddy viscosity from a local length scale "
            "and the strain rate, with no transport equation at all."),
        equations=[
            "nu_t = l_m^2 |S|",
            "l_m  = kappa y [ 1 - exp(-y+/A+) ]      kappa = 0.41, A+ = 26",
        ],
        method=(
            "Algebraic, evaluated pointwise. The van Driest exponential damps "
            "the length scale to zero at the wall, which the raw kappa*y form "
            "does not do."),
        refs=("Prandtl25", "VanDriest56", "Pope00"),
        verified=(
            "Recovers the log-law constant kappa to about 1.2% in a turbulent "
            "channel."),
        caveats=(
            "This model is REVERSE-ENGINEERED from the log law, so recovering "
            "the log law is a calibration check, not a validation. It cannot "
            "predict separation, recirculation or any flow whose length scale "
            "is not set by the wall distance.",
        )),

    "spalart_allmaras": Description(
        title="SPALART-ALLMARAS (one-equation)",
        summary=(
            "One transport equation for a working variable closely related to "
            "the eddy viscosity. Designed for external aerodynamics, and the "
            "cheapest closure that carries any history of the turbulence."),
        equations=[
            "D(nu~)/Dt = c_b1 S~ nu~                       production",
            "          + (1/sigma)[ div((nu+nu~) grad nu~)",
            "                       + c_b2 |grad nu~|^2 ]  diffusion",
            "          - c_w1 f_w (nu~/d)^2                wall destruction",
            "",
            "nu_t = nu~ f_v1(chi),   chi = nu~/nu",
        ],
        method=(
            "Solved by the same scalar transport assembler used for heat and "
            "species. The model functions are evaluated at the quadrature "
            "point rather than interpolated from nodal values, because "
            "interpolating a nonlinear function of the solution is not the "
            "same as evaluating it -- measured discrepancy 8.6% in f_w."),
        refs=("SpalartAllmaras94", "Allmaras12", "NASA_TMR"),
        verified=(
            "The log-layer identity c_w1 = c_b1/kappa^2 + (1+c_b2)/sigma holds "
            "to 5.6e-17, because c_w1 is DERIVED from the other constants "
            "rather than tabulated."),
        caveats=(
            "Passes the frozen-velocity channel gate. On the fully coupled "
            "marched channel it now reaches kappa = 0.3847 (6.2% low) and "
            "B = 4.975, both inside their tolerances -- but the outer iteration "
            "does NOT converge and the global force balance is 3.3% against a "
            "2% bar, so a coupled SA channel result is still not quotable. "
            "The earlier figure of kappa = 0.0815 was obtained with "
            "TRACTION-FREE streamwise ends, which invent a boundary in the one "
            "direction a fully-developed channel has none; identifying the ends "
            "(streamwise_ends=periodic) is what moved it. The old prime suspect, "
            "the SUPG source weighting, had correctly localised the residual to "
            "the free x-face -- and the cure was to remove the face, not to "
            "improve tau. What remains open is the nonlinear iteration: reducing "
            "the relaxation from 0.4 to 0.05 does not help, and kappa is "
            "identical to four figures across that range.",
        )),

    "k_epsilon": Description(
        title="k-EPSILON (two-equation)",
        summary=(
            "Two transport equations, for the turbulent kinetic energy and "
            "its dissipation rate. The historical workhorse of industrial CFD."),
        equations=[
            "Dk/Dt   = P_k - eps + div[(nu + nu_t/sigma_k) grad k]",
            "Deps/Dt = (eps/k)(C1 P_k - C2 eps)",
            "          + div[(nu + nu_t/sigma_eps) grad eps]",
            "",
            "nu_t = C_mu k^2 / eps        C_mu = 0.09",
        ],
        method=(
            "The dissipation sink is linearised as (eps/k)*k so it stays on "
            "the matrix diagonal and cannot drive k negative -- the Patankar "
            "convention, applied identically on both the FEM and FVM paths."),
        refs=("LaunderSpalding74", "Patankar80", "Pope00"),
        caveats=(
            "The standard constants imply their own von Karman constant of "
            "0.4327, NOT 0.41. A correct implementation returns 0.4327, and "
            "this solver tests against that value. Judging k-epsilon against "
            "0.41 would be judging it against a number its own constants "
            "contradict.",
            "Requires wall functions: the dissipation equation misbehaves "
            "approaching a wall. A wall-resolved mesh is WRONG for this model, "
            "which conflicts with what every other closure here wants.",
        )),

    "k_omega_sst": Description(
        title="k-OMEGA SST (two-equation, Menter)",
        summary=(
            "Blends k-omega near the wall with k-epsilon in the free stream, "
            "and limits the eddy viscosity in adverse pressure gradients. The "
            "current default choice for wall-bounded engineering flows."),
        equations=[
            "Dk/Dt = P_k - beta* k omega + div[(nu + sigma_k nu_t) grad k]",
            "Domega/Dt = gamma S^2 - beta omega^2",
            "            + div[(nu + sigma_w nu_t) grad omega]",
            "            + 2(1-F1) sigma_w2 (grad k . grad omega)/omega",
            "",
            "nu_t = a1 k / max(a1 omega, S F2)      a1 = 0.31",
        ],
        method=(
            "The blending functions F1 and F2 switch between the two parent "
            "models. The stress limiter max(a1 omega, S F2) is a KINK, and a "
            "hard kink destroys Newton's descent direction: at one stalled "
            "state 713 of 2509 nodes sat within 5% of the switch and the "
            "Jacobian check failed at 5.3e+07. A smoothed limiter is used, "
            "perturbing nu_t by under 0.1%."),
        refs=("Menter94", "Menter03", "Wilcox06", "NASA_TMR"),
        verified=(
            "The derived constants gamma1 and gamma2 match Menter's published "
            "0.5532 and 0.4403 to 5e-4, and the log-layer relation recovers "
            "kappa to 1e-12."),
        caveats=(
            "The wall value omega = 60 nu/(beta1 d1^2) depends on the FIRST "
            "CELL HEIGHT, so refining the mesh CHANGES the boundary condition. "
            "A grid-convergence study of a turbulent case is therefore not the "
            "straightforward exercise it is for a laminar one.",
        )),

    "smagorinsky": Description(
        title="LARGE EDDY SIMULATION -- Smagorinsky subgrid model",
        summary=(
            "Resolves the large eddies explicitly in time and models only the "
            "subgrid scales through an eddy viscosity built from the resolved "
            "strain rate."),
        equations=[
            "nu_sgs = (C_s Delta)^2 |S|        C_s = 0.17",
            "Delta  = sqrt(cell area)          the filter width",
        ],
        method=(
            "Requires a transient solve -- a steady LES is refused by the "
            "validity oracle as a contradiction rather than an approximation."),
        refs=("Smagorinsky63", "Lilly67", "Sagaut06", "Kraichnan67"),
        caveats=(
            "THIS SOLVER IS TWO-DIMENSIONAL, SO THIS IS NOT PHYSICAL LES. "
            "Three-dimensional turbulence cascades energy from large scales to "
            "small; two-dimensional turbulence has an INVERSE cascade. Every "
            "subgrid model assumes the forward cascade, so a 2-D LES applies a "
            "model against its own premise. It will converge and produce "
            "convincing pictures. Those pictures are a numerics demonstration, "
            "NOT a turbulence prediction.",
            "Smagorinsky's eddy viscosity does not vanish at a wall on its "
            "own; use the van Driest-damped variant or WALE near walls.",
        )),

    "wale": Description(
        title="LARGE EDDY SIMULATION -- WALE subgrid model",
        summary=(
            "A subgrid model built from invariants of the velocity-gradient "
            "tensor, so that it recovers the correct near-wall scaling with no "
            "damping function and no wall distance."),
        equations=[
            "nu_sgs = (C_w Delta)^2 * (Sd:Sd)^(3/2)",
            "                       / [ (S:S)^(5/2) + (Sd:Sd)^(5/4) ]",
            "",
            "C_w = 0.325;  Sd is the traceless symmetric part of grad(u)^2",
        ],
        method=(
            "The trace is removed with 1/3, not 1/2, because the model is "
            "defined in three dimensions and a 2-D computation is a slice of a "
            "3-D formulation. Using 1/2 would silently define a different "
            "model."),
        refs=("NicoudDucros99", "Sagaut06", "Kraichnan67"),
        verified=(
            "The fitted near-wall exponent is 3.0 +/- 0.15, against "
            "Smagorinsky's 0, confirming the y^3 behaviour the model is built "
            "for."),
        caveats=(
            "The two-dimensional caveat above applies in full. WALE is a "
            "better-behaved subgrid model, not an escape from the inverse "
            "cascade.",
        )),

    "level_set": Description(
        title="MULTIPHASE -- conservative level set",
        summary=(
            "Tracks an interface between two fluids by transporting a smooth "
            "field that goes from 0 to 1 across a thin band, rather than a "
            "signed distance."),
        equations=[
            "dphi/dt + u.grad(phi) = 0                       transport",
            "",
            "dphi/dtau + div[phi(1-phi) n] = div[eps (grad phi . n) n]",
            "                                                reinitialisation",
            "",
            "f_sigma = sigma kappa |grad phi| n              surface tension",
        ],
        method=(
            "The conservative form of Olsson and Kreiss. The transported field "
            "is a regularised Heaviside whose equilibrium profile is the "
            "logistic function, so the field starts in balance and "
            "reinitialisation has little to correct."),
        refs=("Olsson05", "Brackbill92", "Sussman94", "Hysing09"),
        verified=(
            "Hysing rising-bubble benchmark: rise velocity within 2.7%, centre "
            "of mass within 1.2%. Interface curvature of a known circle within "
            "0.32%, and the static-bubble spurious current is 4.3e-05 of the "
            "capillary velocity."),
        caveats=(
            "Material properties are evaluated once per element, which is a "
            "genuine first-order restriction on the interface coupling and the "
            "leading candidate for improving benchmark agreement.",
            "Circularity is not a convergent metric in this implementation: it "
            "moves AWAY from the reference under refinement, because the "
            "perimeter reconstruction becomes more sensitive as the mesh "
            "refines. Do not read the circularity gap as physical error.",
        )),

    "vof": Description(
        title="MULTIPHASE -- algebraic volume of fluid",
        summary=(
            "Tracks the interface by transporting the volume fraction of one "
            "phase, kept bounded by flux limiting rather than by geometric "
            "reconstruction."),
        equations=[
            "dalpha/dt + div(alpha u) + div[alpha(1-alpha) u_r] = 0",
            "u_r = c_alpha |u| n            interface compression",
        ],
        method=(
            "On the FEM path, boundedness comes from FEM-FCT: a bounded "
            "low-order solution is corrected by limited antidiffusive fluxes. "
            "On the FVM path the same job is done by a van Leer flux limiter, "
            "which is the more natural formulation for face-based transport."),
        refs=("HirtNichols81", "Zalesak79", "Kuzmin04", "VanLeer74",
              "Ubbink99", "Rusche02"),
        verified=(
            "Zalesak rotating slotted disk, with conservation structural "
            "because the antidiffusive fluxes are antisymmetric."),
        caveats=(
            "Interface compression (c_alpha > 0) is UNSTABLE in the FEM "
            "discretisation here and therefore defaults to zero. With "
            "FEM-FCT it is bounded but no more accurate -- the code's own "
            "verdict is 'safe but not yet useful'. The FVM path is expected "
            "to behave better, and that comparison is one of the reasons both "
            "methods exist here.",
            "FEM-FCT is restricted to P1 elements: the limiter divides by the "
            "lumped mass, and on P2 many lumped entries are zero.",
        )),
}


# =============================================================================
#  SECTION 4 -- ACCESS
# =============================================================================

def describe_method(key, width=78, show_refs=True):
    """Rendered description of a discretisation method."""
    return METHODS[key].render(width=width, show_refs=show_refs)


def describe_model(key, width=78, show_refs=True):
    """Rendered description of a physics model."""
    return MODELS[key].render(width=width, show_refs=show_refs)


def available_methods():
    return sorted(METHODS)


def available_models():
    return sorted(MODELS)


def _self_test(verbose=True):
    """GATE -- every description is well formed and its citations resolve.

    The important half is the citation check: a description that names a key
    which is not in the bibliography would print a bracketed word that LOOKS
    like a reference.  That is exactly the failure this project has already
    found twice, so it is checked rather than assumed.
    """
    problems = []
    for name, table in (("method", METHODS), ("model", MODELS)):
        for key, desc in table.items():
            if not desc.title.strip():
                problems.append(f"{name} {key}: empty title")
            if not desc.summary.strip():
                problems.append(f"{name} {key}: empty summary")
            if not desc.refs:
                problems.append(f"{name} {key}: no references")
            if not desc.caveats:
                problems.append(f"{name} {key}: no caveats -- every model has "
                                f"limits, and a description without them is "
                                f"marketing")
            for rkey in desc.refs:
                if rkey not in R.REFS:
                    problems.append(f"{name} {key}: unknown reference "
                                    f"[{rkey}]")
            try:
                desc.render()
            except Exception as exc:                       # noqa: BLE001
                problems.append(f"{name} {key}: render failed: {exc}")

    ok = not problems
    if verbose:
        print("=" * 74)
        print(" EXPLANATION GATE")
        print("=" * 74)
        print(f"  methods : {len(METHODS)}")
        print(f"  models  : {len(MODELS)}")
        n_refs = sum(len(d.refs) for d in
                     list(METHODS.values()) + list(MODELS.values()))
        print(f"  citations in descriptions : {n_refs}, all resolving: "
              f"{'yes' if not any('unknown reference' in p for p in problems) else 'NO'}")
        for p in problems:
            print(f"  PROBLEM: {p}")
        print("-" * 74)
        print(f" EXPLANATION GATE: {'PASSED' if ok else 'FAILED'}")
        print("=" * 74)
    return dict(passed=ok, problems=problems,
                n_methods=len(METHODS), n_models=len(MODELS))


if __name__ == "__main__":
    import sys
    _self_test(verbose=True)
    print()
    print(describe_method("fvm"))
    sys.exit(0)
