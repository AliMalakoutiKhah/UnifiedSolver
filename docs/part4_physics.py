# -*- coding: utf-8 -*-
"""
PART IV -- PHYSICS MODULES

One chapter per module: governing equations, how they are discretised, the
code that does it, and what has been verified.  The multiphase and turbulence
chapters are the longest, because those are the solver's research focus.
"""

from style import (cite, bd, bullets, chapter, code_ref, eq, h3, it, keyresult, mono,
                   note, numbered, p, part, section, shell, sp, source_excerpt,
                   table, warn)


def build():
    part("Physics Modules",
         "Each module extends the momentum kernel rather than replacing it. "
         "Every chapter follows the same shape: the physics, the "
         "discretisation, the code, and the evidence. Where a module has a "
         "known limitation it is stated in the chapter that documents the "
         "module, not deferred to an appendix.")

    _ch_scalar()
    _ch_turbulence()
    _ch_les()
    _ch_levelset()
    _ch_vof()
    _ch_fsi()
    _ch_minor()


# =============================================================================
def _ch_scalar():
    chapter("Scalar Transport", label="ch:scalar")

    p("One assembler serves heat, species, reaction and conjugate heat "
      "transfer — and, as later chapters show, the turbulence closures and "
      "both interface methods as well. The governing equation is:")
    eq(r"\frac{\partial \phi}{\partial t} + \mathbf{u}\cdot\nabla\phi = "
       r"\nabla\cdot(\Gamma\nabla\phi) - \sigma\phi + f",
       label="eq:ADR", src=("Patankar80", "DoneaHuerta03"))

    section("Four physics as data, not as code paths")
    p("The four variants are " + bd("instantiations") + " of a single " +
      mono("ScalarField") + " descriptor (" +
      code_ref("femlib/physics/scalar.py:76") + "), not subclasses. The "
      "module docstring gives the reason: keeping them as data 'means they "
      "cannot drift apart'.")

    table([
        ["Constructor", "Γ", "σ", "Feeds back?"],
        [mono("heat_field(Re, Pr)"), mono("1/(Re·Pr)"), "0",
         "Yes, if " + mono("Ri ≠ 0")],
        [mono("species_field(Re, Sc)"), mono("1/(Re·Sc)"), "optional", "No"],
        [mono("reacting_species_field(Re, Sc, Da)"), mono("1/(Re·Sc)"),
         mono("Da"), "No"],
        [mono("conjugate_heat_field(…)"), "callable of position", "0", "No"],
    ], widths=[160, 68, 52, None],
       caption="femlib/physics/scalar.py:155-221. Pr and Sc are the same "
               "quantity under different names.")

    section("Sink implicit, source explicit")
    p("A reaction " + it("sink") + " contributes positively to the diagonal "
      "and is treated implicitly; a " + it("source") + " treated implicitly "
      "would contribute negatively and could destabilise the solve. This is "
      "the Patankar convention " + cite("Patankar80") + ", and it recurs in every turbulence closure in "
      "Chapter 21.")

    section("Conjugate heat transfer without an interface condition")
    p("The solid and fluid are not solved separately and matched. The "
      "diffusivity is simply made a function of position:")
    source_excerpt("femlib/physics/scalar.py", 219, 221,
                   caption="conjugate_heat_field, femlib/physics/scalar.py:196.")

    keyresult("Both temperature continuity and heat-flux continuity are then "
              "satisfied " + bd("automatically") + " by the weak form — one "
              "continuous field with a discontinuous coefficient. Temperature "
              "continuity is inherent to a C⁰ space; flux continuity is the "
              "natural interface condition. There is no interface iteration "
              "and no matching condition to get wrong.")

    note("The caveat is stated in the code: velocity must be zero inside the "
         "solid, and that is imposed by the momentum boundary conditions, not "
         "here (" + code_ref("femlib/physics/scalar.py:214") + ").")

    section("Buoyancy: the one back-coupling")
    p("Only " + mono("heat_field") + " can feed back, through the Boussinesq "
      "body force " + mono("f = Ri(φ − φ_ref) ĝ") + ". " +
      mono("solve_coupled") + " at " +
      code_ref("femlib/physics/scalar.py:663") + " runs the segregated outer "
      "loop.")

    warn("The sign of this term was got right only after three invalid test "
         "strategies. With " + mono("g = (0,−1)") + ", writing "
         + mono("Ri(φ−φ_ref)·g") + " gives a " + it("downward") + " force for "
         "hot fluid — and the symptom is a plume that sinks, which looks like "
         "a physics result rather than a bug (" +
         code_ref("femlib/physics/scalar.py:617") + ").")

    section("Verifying the Jacobian")
    p("The Newton path differentiates coefficients that may themselves depend "
      "on φ and ∇φ. Correctness is checked by probing the assembled Jacobian "
      "against central differences in random directions:")
    eq(r"J\mathbf{v} \;\approx\; \frac{R(\phi + h\mathbf{v}) - "
       r"R(\phi - h\mathbf{v})}{2h}", label="eq:jacfd", src="Kelley95")

    p("Random probes matter: a term that is wrong in one coupling could hide "
      "behind an unlucky fixed choice of probe. Tolerance " + mono("1e-5") +
      ", " + mono("n_probe = 8") + ". The companion evidence is the " +
      bd("measured convergence order") + " returned by " +
      mono("newton_scalar") + " — order ≈ 2 confirms the Jacobian, order ≈ 1 "
      "exposes degeneration to a fixed point.")

    keyresult("Recorded failure: omitting the ∇φ chain-rule terms gave a "
              "Jacobian check of " + mono("3.0e-02") + " and Newton "
              "converging at observed order " + mono("1.10") + ". The solve "
              "still converged — just not as Newton.")


# =============================================================================
def _ch_turbulence():
    chapter("Turbulence: The RANS Closure Ladder", label="ch:rans")

    warn(bd("Read this box before this chapter and the next.") + " This "
         "solver is two-dimensional. Three-dimensional turbulence cascades "
         "energy from large scales to small through vortex stretching; in two "
         "dimensions vortex stretching vanishes and the cascade " +
         bd("reverses") + " " + cite("Kraichnan67") + ". Every model in these two "
         "chapters assumes the forward cascade. What follows is therefore a "
         "correct implementation of standard closures, verified against the "
         "identities and calibrations that define them — and it is " +
         bd("not") + " a turbulence prediction. The code states this in "
         "capitals at " + code_ref("femlib/turbulence/les.py:16") + ".")

    section("The closure problem")
    p("Averaging the Navier-Stokes equations leaves an unclosed term, the "
      "Reynolds stress " + cite("Pope00") + ". The Boussinesq hypothesis models it as extra "
      "viscosity, and every model in this chapter is a different recipe for "
      + it("ν_t") + ":")
    eq(r"-\overline{u_i'u_j'} \;=\; \nu_t\left(\frac{\partial \bar u_i}"
       r"{\partial x_j} + \frac{\partial \bar u_j}{\partial x_i}\right) "
       r"- \tfrac{2}{3}k\,\delta_{ij}", label="eq:boussinesq", src="Pope00")

    p("The assembly carries " + mono("μ_eff = μ + μ_t") + " and " + bd("omits") +
      " the second, isotropic term. That is standard practice and not an error, "
      "but it changes what the pressure unknown means: the isotropic part is a "
      "gradient, " + mono("div(−⅔ρk I) = −grad(⅔ρk)") + ", so it merges with the "
      "pressure gradient and what a two-equation run returns is the " +
      bd("modified") + " pressure.")
    eq(r"p^{*} \;=\; p \;+\; \tfrac{2}{3}\rho k", label="eq:pstar",
       src="Pope00")
    p("Recover the mean pressure with " + mono("rans.true_pressure") + ", or pass "
      + mono("k=") + " to " + mono("solver.body_force_traction") + ", which "
      "applies the correction and records which convention it used in its "
      "returned " + mono("pressure") + " field. For the channel this is "
      "invisible — the reported quantity is a velocity profile. For " +
      bd("pressure drag on a bluff body it is not") + ": a constant part of the "
      "shift cancels exactly, since " + mono("∮n ds = 0") + " on a closed body, "
      "so what survives is the " + it("variation") + " of " + mono("k") + " — "
      "which peaks at the stagnation point, precisely where the pressure "
      "contributes most to drag. Both halves are gated, and the measured force "
      "change for a stagnation-peaked " + mono("k") + " is " + bd("40%") + ", so "
      "this is not a refinement. The one- and zero-equation closures carry no " +
      mono("k") + " and need no correction.")

    section("The ladder")
    table([
        ["Model", "Equations", "Class", "Wall treatment"],
        ["Mixing length", "0", mono("MixingLength"), "van Driest damping"],
        ["Spalart-Allmaras", "1", mono("SpalartAllmaras"), "Integrates to "
         "the wall"],
        ["k-ε", "2", mono("KEpsilon"), bd("Needs") + " wall functions"],
        ["k-ω SST " + cite("Wilcox88", "Wilcox06"), "2", mono("KOmegaSST"),
         "Asymptotic ω at the wall"],
    ], widths=[95, 55, 105, None],
       caption="femlib/turbulence/rans.py and twoeq.py.")

    section("Mixing length")
    p(cite("Prandtl25") + " Algebraic: " + mono("ν_t = ℓ² |S|") + " with " + mono("ℓ = κ y "
      "[1 − exp(−y⁺/A⁺)]") + ", " + mono("κ = 0.41") + ", " +
      mono("A⁺ = 26") + " " + cite("VanDriest56") + ".")

    note("The code is candid about what a channel test of this model proves: "
         "the mixing-length form is " + bd("reverse-engineered from the log "
         "law") + ", so recovering κ to 1.2% 'is a calibration check, not a "
         "model validation' (" + code_ref("femlib/turbulence/rans.py:174") +
         "). Stating that is what makes the other models' results meaningful "
         "by contrast.")

    section("Spalart-Allmaras")
    p(cite("SpalartAllmaras94", "Allmaras12") + " One transport equation for a working variable " + mono("ν̃") + ", with "
      "production, wall destruction and a non-conservative diffusion term. "
      "The constants:")

    table([
        [mono("c_b1"), mono("c_b2"), mono("σ"), mono("κ"), mono("c_v1"),
         mono("c_w2"), mono("c_w3")],
        ["0.1355", "0.622", "2/3", "0.41", "7.1", "0.3", "2.0"],
    ], widths=None, caption="femlib/turbulence/rans.py:283-294. Note c_w1 is "
       "absent — it is derived, not tabulated.")

    p("That last point is the model's own consistency condition. In the "
      "logarithmic layer production, destruction and diffusion must cancel "
      "identically, which forces:")
    eq(r"c_{w1} \;=\; \frac{c_{b1}}{\kappa^{2}} + "
       r"\frac{1 + c_{b2}}{\sigma}", label="eq:cw1", src="SpalartAllmaras94")

    keyresult("Because " + mono("c_w1") + " is a derived property rather than "
              "a typed-in number (" +
              code_ref("femlib/turbulence/rans.py:304") + "), the log-layer "
              "identity holds to " + mono("5.6e-17") + " — machine "
              "precision, and it cannot silently drift the way a tabulated "
              "value could.")

    h3("Evaluate the model functions at the quadrature point")
    p("The auxiliary chain χ → f_v1 → f_v2 → S̃ → r → f_w is strongly "
      "nonlinear, and interpolating a nonlinear function of nodal values is "
      "not the same as evaluating it at the quadrature point.")

    keyresult("Measured discrepancy: " + bd("8.6% in f_w") + " and 2.7–5.1% "
              "in S̃, compounding to roughly a 10% consistency error that "
              + bd("mesh refinement does not remove") + ". The Gauss-point "
              "path at " + code_ref("femlib/turbulence/rans.py:433") +
              " exists for this reason.")

    section("k-ω SST")
    p("Menter's model " + cite("Menter94", "Menter03") + " blends k-ω near the wall with k-ε in the free stream "
      "through a function " + mono("F1") + ", and limits the eddy viscosity "
      "in adverse pressure gradients through " + mono("F2") + ":")
    eq(r"\nu_t \;=\; \frac{a_1 k}{\max(a_1\omega,\; S F_2)}, \qquad a_1 = 0.31",
       label="eq:sstnut", src="Menter94")

    p("As with Spalart-Allmaras, the blended constants γ₁ and γ₂ are " +
      bd("derived") + " from the log-layer relation rather than tabulated, "
      "and verified against Menter's published 0.5532 and 0.4403 to " +
      mono("5e-4") + " — cross-checked term by term against the NASA Turbulence Modeling Resource " + cite("NASA_TMR") + ".")

    h3("Two places the model is not smooth, and why it matters")
    warn(bd("The hard limiter destroys Newton's descent direction.") + " At "
         "one stalled state, " + bd("713 of 2509 nodes") + " sat within 5% of "
         "the " + mono("max(a_1ω, SF_2)") + " switch; the Jacobian check "
         "failed at " + mono("5.3e+07") + " against " + mono("3.3e-08") +
         " at a smooth state, and the Newton direction had " + bd("no "
         "descent") + " — the residual norm 0.1545 was a local minimum, not a "
         "root. The fix is a smoothed limiter whose perturbation to ν_t is "
         "below 0.1% and which recovers the hard limiter exactly as the "
         "smoothing parameter goes to zero (" +
         code_ref("femlib/turbulence/twoeq.py:706") + ").")

    warn(bd("Cross-diffusion produces 0 × ∞ at the wall.") + " F1 saturates "
         "to exactly 1.0 for every " + mono("d ≤ 1e-3") + ", while "
         + mono("∇k·∇ω") + " diverges as " + mono("ω ~ 1/y²") + ". The "
         "product is NaN, which poisons the residual on the very first "
         "assembly and presents as an immediately singular Jacobian rather "
         "than as a divergence. Guarded at " +
         code_ref("femlib/turbulence/twoeq.py:593") + ".")

    h3("Solving for log(ω)")
    p("ω spans roughly 16 to 8e12 across a channel, and the sink reaches "
      "~5e11 at the wall — so the residual norm is dominated by a handful of "
      "wall nodes (k contributing 1.77 against ω's 762). Transforming to "
      + mono("ψ = log ω") + " fixes the conditioning. The transformed "
      "equation acquires an extra " + mono("Γ_ω|∇ψ|²") + " term which, as the "
      "code notes, 'is not optional — it is exactly what the chain rule "
      "produces'.")

    section("k-ε and an honest inconsistency")
    p("The standard Launder-Spalding constants " + cite("LaunderSpalding74") + " are implemented. But those "
      "constants imply their own von Kármán constant:")
    eq(r"\kappa_{\text{implied}} = \sqrt{(C_2 - C_1)\,\sigma_\varepsilon\,"
       r"\sqrt{C_\mu}} \;=\; 0.4327", label="eq:kappaimplied", src=("LaunderSpalding74", "Pope00"))

    keyresult("So a correct k-ε implementation returns κ ≈ " + bd("0.4327") +
              ", not 0.41. The code says so and tests against the implied "
              "value: 'a real and well-known inconsistency in the model, not "
              "an implementation error' (" +
              code_ref("femlib/turbulence/twoeq.py:118") + "). Judging k-ε "
              "against 0.41 would be judging it against a number its own "
              "constants contradict.")

    section("The channel gate")
    p("Each closure is driven with a frozen analytic law-of-the-wall velocity "
      "and asked to reproduce κ. Fitting κ from the solution is what makes "
      "this a test of the model rather than of the plotting — κ is an " +
      it("output") + ".")

    table([
        [mono("ny_half"), "32", "48", "72", "target"],
        ["k-ε", "0.4105", "0.4275", "0.4227", "0.4327"],
        ["k-ω SST", "0.3946", "0.4084", "0.3984", "0.41"],
    ], widths=[80, None, None, None, 62],
       caption="Measured von Karman constant, femlib/verification/channel.py:465. "
               "Tolerance 5% relative.")

    note("Two models with different constants, different sinks and different "
         "variables both hit their own targets. As " +
         code_ref("femlib/verification/channel.py:451") + " puts it, a single "
         "tuned parameter could hit one of those; hitting both is evidence "
         "the implementations are right. The 1–3% scatter across meshes is "
         "reported rather than smoothed over, and the sequence is not "
         "monotone — so this is a passing gate, not a demonstrated "
         "grid-converged limit.")

    warn(bd("The pinned region is not a convenience.") + " Because ε and ω "
         "both diverge as y → 0, the residual at the analytic equilibrium "
         "reads " + mono("3.2e+26") + " with nothing excluded, " +
         mono("2.2e-01") + " excluding y⁺ < 30, and " + mono("7.2e-02") +
         " excluding y⁺ < 50. Note also that requesting a first " + it("node") +
         " at y⁺ = 30 does not exclude the sublayer: a P2 mesh nominally "
         "starting there had its worst residual node at y⁺ = 4.9.")

    warn(bd("An open failure, and the diagnosis that superseded it.") + " "
         "Spalart-Allmaras passes the frozen-velocity gate. For most of this "
         "project's life it did " + bd("not") + " pass the coupled marched "
         "channel: seeded with the analytic equilibrium and marched 2000 steps "
         "it drifted to κ = 0.0815 against 0.41 — handed the right answer, it "
         "moved away from it. The suspect was SUPG, since " + mono("u·∇ν̃ = 0") +
         " identically in this flow yet the SUPG source weighting measured "
         "~50% of the Galerkin source, mesh-independently. That measurement was "
         "correct, and the inference was one step short: the residual did "
         "concentrate at the free x-boundary, but the cure was to remove that "
         "boundary rather than improve τ. A fully-developed channel is "
         "streamwise-" + it("periodic") + " and has no free x-end. Identifying "
         "the two ends moves SA to κ = 0.3847 and B = 4.975, both in tolerance "
         "(" + code_ref("femlib/turbulence/twoeq.py:55") + "). What remains open "
         "is the nonlinear iteration: it does not converge, and the force "
         "balance is 3.3% against a 2% bar, so a coupled SA channel number is "
         "still not quotable.")

    warn(bd("Mesh refinement changes the boundary condition for SST.") + " "
         "The wall value " + mono("ω = 60ν/(β₁ d₁²)") + " depends on the "
         "first cell height, so a grid-convergence study of a turbulent case "
         "is not the straightforward exercise it is for a laminar one (" +
         code_ref("femlib/turbulence/twoeq.py:361") + ").")

    section("What is declared but not implemented")
    p("The " + mono("TurbulenceModel") + " enum names twelve members; the "
      "turbulence package implements four RANS closures and three "
      "subgrid-scale models. " + bd("Not implemented:") + " SA-neg (the flag "
      "is stored but never read), dynamic Smagorinsky " + cite("Germano91", "Lilly92") + ", DDES " + cite("Spalart97", "Spalart06") + ", RNG k-ε, and "
      "VMS-LES " + cite("Bazilevs07") + ". The oracle refuses an unimplemented selection rather than "
      "letting it fall through to a different model.")


# =============================================================================
def _ch_les():
    chapter("Large Eddy Simulation", label="ch:les")

    p("Three subgrid-scale models " + cite("Sagaut06") + ", all algebraic. "
      "The premise of LES is that "
      "the large eddies are resolved and only the small ones modelled — which "
      "requires an unsteady solve, and which the oracle enforces.")

    table([
        ["Model", "ν_t", "Constant", "Wall behaviour"],
        [mono("Smagorinsky") + " " + cite("Smagorinsky63", "Lilly67"), mono("(C_s Δ)²|S|"), mono("C_s = 0.17"),
         "Does not vanish — needs damping"],
        [mono("VanDriest") + " " + cite("VanDriest56"), "Smagorinsky × damping", mono("A⁺ = 26"),
         "Damped by y⁺"],
        [mono("WALE"), "gradient-tensor invariants", mono("C_w = 0.325"),
         bd("y³") + " automatically"],
        [mono("Vreman") + " " + cite("Vreman04"), mono("C √(B_β/|∇u|²)"), mono("C = 2.5C_s²"),
         "Vanishes in pure shear"],
    ], widths=[80, 130, 78, None], caption="femlib/turbulence/les.py:136-300.")

    section("The filter width on an unstructured mesh")
    p("Δ is taken as " + mono("√(element area)") + " — the two-dimensional "
      "analogue of the cube root of volume — or optionally the longest "
      "vertex distance.")

    warn("A boundary-layer cell can have an aspect ratio of 100, and the two "
         "definitions then differ by an order of magnitude. " + bd("Neither "
         "is right") + ": this is a known weakness of algebraic LES on "
         "anisotropic grids, and the code states it rather than hiding it "
         "behind a default (" + code_ref("femlib/turbulence/les.py:102") + ").")

    section("WALE, and a modelling decision made visible")
    p("WALE " + cite("NicoudDucros99") + " builds ν_t from invariants of the traceless symmetric part of the "
      "square of the velocity gradient tensor, which gives the correct " +
      mono("y³") + " near-wall scaling with no damping function and no wall "
      "distance.")

    note("The trace is removed with " + bd("1/3, not 1/2") + ", because the "
         "model is defined in three dimensions and a 2-D computation is a "
         "slice of a 3-D formulation. Using 1/2 would silently define a "
         "different model (" + code_ref("femlib/turbulence/les.py:246") + ").")

    section("Gates that need no reference solution")
    table([
        ["Check", "Requirement"],
        ["Zero for uniform flow", "ν_t = 0 to machine zero — " +
         it("the bar is 1e-12, not a tolerance")],
        ["Galilean invariance", "Adding a constant velocity changes ν_t by "
         "< 1e-10 relative"],
        ["WALE wall scaling", "Fitted exponent 3.0 ± 0.15 in an analytic "
         "sublayer; Smagorinsky's fitted exponent must be 0 ± 0.05"],
    ], widths=[130, None])

    note("The wall-scaling test uses " + mono("u ~ y, v ~ y²") + " rather "
         "than pure shear, because in pure shear the gradient-tensor square "
         "vanishes entirely and WALE returns exactly zero — a correct result "
         "that would make the test vacuous (" +
         code_ref("femlib/turbulence/les.py:370") + ").")


# =============================================================================
def _ch_levelset():
    chapter("Multiphase I: The Conservative Level Set", label="ch:levelset")

    p("Two interface-tracking methods are implemented and the oracle refuses "
      "both at once — they are two representations of the same interface, and "
      "enabling both advects two independent, mutually inconsistent "
      "surfaces. This chapter covers the level set; the next covers VOF.")

    section("Not a signed distance function")
    p("The classical level set " + cite("OsherSethian88", "Sussman94") + " transports a signed distance and loses mass. "
      "This module implements the " + bd("conservative") + " level set of "
      "Olsson and Kreiss " + cite("Olsson05") + ": the transported field is a regularised Heaviside "
      "going smoothly from 0 to 1 across a band of thickness ~ε.")
    eq(r"\phi \;=\; \frac{1}{1 + e^{\,d/\epsilon}}, \qquad "
       r"d = \sqrt{(x-c_x)^2 + (y-c_y)^2} - R", label="eq:lsprofile", src="Olsson05")

    p("Signed distance enters " + it("only") + " at initialisation. The "
      "logistic profile is chosen because it is the " + bd("equilibrium") +
      " of the reinitialisation equation below — the field starts in balance, "
      "so the first reinitialisation has nothing to correct.")

    section("Transport")
    p("Pure advection " + mono("∂φ/∂t + u·∇φ = 0") + ", assembled by the "
      "scalar kernel of Chapter 20 with all three coefficients set to zero. "
      "SUPG is genuinely wanted here — pure advection with centred Galerkin "
      "is the textbook unstable case, unlike the diffusion-dominated "
      "situations of Chapter 12 where stabilisation was the error floor.")

    keyresult("Measured: with τ = 0 the area drift was " + mono("4.1e-03") +
              " and min φ reached " + mono("−0.235") + "; with τ = 1, " +
              mono("1.1e-03") + " and " + mono("−0.009") + ".")

    section("Reinitialisation")
    p("Advection distorts the profile, so it is restored by marching a "
      "conservative PDE in pseudo-time — sharpening compression balanced "
      "against diffusion along the normal:")
    eq(r"\frac{\partial \phi}{\partial \tau} + \nabla\cdot"
       r"\left[\phi(1-\phi)\,\mathbf{n}\right] \;=\; \nabla\cdot"
       r"\left[\epsilon\,(\nabla\phi\cdot\mathbf{n})\,\mathbf{n}\right]",
       label="eq:reinit", src="Olsson05")

    p("Two pseudo-steps by default, because the profile starts near "
      "equilibrium. The pseudo-step is not guessed — it is derived from a "
      "measured eigenvalue bound.")

    keyresult("Power iteration gives " + mono("λ_max h² ≈ 134") + " (measured "
              "128.96, 135.59, 134.21, 133.55 at h = 0.08, 0.06, 0.04, 0.03), "
              "so stability requires " + mono("dτ < 0.0149 h²/ε") + ", "
              "applied with a safety factor of 0.4 (" +
              code_ref("femlib/physics/levelset.py:488") + ").")

    warn(bd("The original coefficient was 0.02, and the march was running at "
            "1.36× the stability limit.") + " The unstable mode grew about "
         "3× every 5 steps — and " + bd("mass was conserved to 1.3e-16 "
         "throughout") + ". The one exact check available was structurally "
         "blind to the failure. This is the clearest example in the project "
         "of a conservation check passing while the scheme is unstable.")

    warn(bd("Consistent mass is mandatory, not preferred.") + " For P2, "
         + mono("∫N = 0 exactly") + " at vertex nodes: 121 of 441 lumped "
         "entries were ≤ 1e-14, with vertex entries around ±8e-18, and "
         "dividing by them overflowed. This identity has now bitten the "
         "project three times — see also VOF's P1 restriction and the Euler "
         "core's lumped mass.")

    section("Normals, curvature and surface tension")
    p("The interface normal is " + mono("n = ∇φ/|∇φ|") + ", and curvature is "
      + mono("κ = −∇·n") + ". The surface-tension force is the continuum "
      "surface force of Brackbill " + cite("Brackbill92") + ", with " + mono("|∇φ|") + " playing the role "
      "of the surface delta function:")
    eq(r"\mathbf{f}_\sigma \;=\; \sigma\,\kappa\,|\nabla\phi|\,\mathbf{n}",
       label="eq:csf", src="Brackbill92")

    warn(bd("The normal needs a relative floor, not an absolute one.") + " "
         "With an absolute cutoff of 1e-12, " + bd("2423 of 9045 nodes (27%)")
         + " were assigned unit normals built from round-off. That drove a "
         "mass-conserving instability: perimeter grew 1.571 → 2.12 over 50 "
         "steps while mass stayed constant to 1.3e-16. The floor is now "
         "relative to the known peak " + mono("1/(4ε)") + ", and nodes below "
         "it get " + mono("n = 0") + " rather than an arbitrary direction (" +
         code_ref("femlib/physics/levelset.py:213") + ").")

    section("Material properties")
    p("Density and viscosity are blended linearly in φ, matching the Hysing "
      "benchmark definition. Harmonic viscosity blending is the literature "
      "alternative and changes the answer at high viscosity ratio; the choice "
      "is documented rather than silent.")

    warn(bd("A known first-order restriction.") + " " +
         mono("element_properties") + " returns one density and one viscosity "
         "per element. The code names this 'a genuine first-order restriction "
         "on the interface coupling' and 'the leading candidate for improving "
         "benchmark agreement' (" +
         code_ref("femlib/physics/levelset.py:827") + ").")

    section("The four gates")
    table([
        ["Gate", "What it checks", "Tolerance"],
        [mono("verify_area"), "Enclosed area of a known circle against " +
         mono("πR² + π³ε²/3"), "1% relative"],
        [mono("verify_curvature"), "|κ| = 1/R averaged over the band",
         "15% relative"],
        [mono("verify_reinit_conservation"), "Area drift " + bd("and") +
         " perimeter growth over 200 steps", mono("1e-10") + " / " +
         mono("1e-3")],
        [mono("verify_advection_conservation"), "Area and centroid position "
         "under uniform translation", mono("5e-3") + " / " + mono("2e-2")],
    ], widths=[150, None, 82])

    keyresult("The area gate compares against the " + bd("smoothed") + " "
              "area " + mono("πR² + π³ε²/3") + ", not πR². Comparing against "
              "the sharp area gave a bogus 7.4% 'error' for a correct "
              "implementation — the field is deliberately smeared over ε, so "
              "the sharp area is the wrong reference.")

    keyresult("The reinitialisation gate checks " + bd("perimeter as well as "
              "mass") + ", and forces at least 200 steps regardless of the "
              "argument. A 20-step mass-only check passed at drift " +
              mono("0.00e+00") + " while the scheme was unstable.")


# =============================================================================
def _ch_vof():
    chapter("Multiphase II: Algebraic VOF and FEM-FCT", label="ch:vof")

    p("The volume-of-fluid method " + cite("HirtNichols81") + " transports a volume fraction α ∈ [0,1]. "
      "This implementation is " + bd("algebraic, not geometric") + ": "
      "sharpness comes from a compression term rather than from geometric "
      "reconstruction of the interface.")
    eq(r"\frac{\partial \alpha}{\partial t} + \nabla\cdot(\alpha\mathbf{u}) + "
       r"\nabla\cdot\left[\alpha(1-\alpha)\,\mathbf{u}_r\right] = 0, \qquad "
       r"\mathbf{u}_r = c_\alpha|\mathbf{u}|\,\mathbf{n}", label="eq:vof", src=("HirtNichols81", "Kuzmin04"))

    section("Flux-corrected transport")
    p("A Galerkin discretisation of pure advection is not bounded "
      + cite("BorisBook73") + " — α will go "
      "negative and exceed 1. FEM-FCT " + cite("Zalesak79", "Kuzmin04") +
      " fixes this " + bd("by limiting, not by "
      "clipping") + ", which is what preserves conservation.")

    numbered([
        bd("Low-order predictor.") + " Add artificial diffusion "
        + mono("d_ij = max(0, −k_ij, −k_ji)") + " and lump the mass matrix. "
        "This solution is bounded but badly diffused.",
        bd("Antidiffusive fluxes.") + " " + mono("f_ij = m_ij(u̇_i − u̇_j) + "
        "d_ij(u_i − u_j)") + " — the first term undoes mass lumping, the "
        "second undoes the artificial diffusion.",
        bd("Prelimiting.") + " Drop any flux that would flatten an extremum.",
        bd("Zalesak limiting.") + " Compute for each node the total positive "
        "and negative antidiffusion (" + mono("P⁺, P⁻") + ") and the most "
        "each may contribute without violating the local bounds (" +
        mono("Q⁺, Q⁻") + "); the ratios " + mono("R⁺, R⁻") + " limit each "
        "flux.",
        bd("Apply.") + " " + mono("u_new = u_low + dt·corr/m_L") + ". "
        "Conservation is " + it("structural") + ", because " +
        mono("f_ij = −f_ji") + ".",
    ])

    keyresult("Bounds are taken over " + bd("both") + " the low-order and old "
              "solutions, intersected with the physical [0,1]. Using the "
              "low-order solution alone is provably bounded per step yet "
              "accumulated drift: " + bd("2279 of 2601 nodes") + " slightly "
              "negative after 400 steps (" +
              code_ref("femlib/physics/vof.py:827") + ").")

    warn(bd("FEM-FCT is restricted to P1, and not by choice.") + " The "
         "limiter divides by the lumped mass. On P2, 121 of 441 lumped "
         "entries are ≤ 1e-14 and one is negative (−1.9e-18); on P1, 0 of "
         "121. The same " + mono("∫N_vertex = 0") + " identity again.")

    section("Interface compression, and an honest default")
    p("The compression term " + cite("Ubbink99", "Rusche02") + " is what keeps an algebraic VOF interface sharp. "
      "Here " + mono("c_alpha") + " defaults to " + bd("0") + " in " +
      mono("advect") + ", i.e. it is off.")

    table([
        [mono("c_α"), "α range", "L1 error", "Verdict"],
        ["0", "[−0.003, 0.651]", "75.9%", "stable"],
        ["0.25", "[−0.825, 1.818]", "141.9%", "degrading"],
        ["0.5", "[−1.186, 2.193]", "171.6%", "degrading"],
        ["1.0", "—", "—", bd("diverged at step 68")],
    ], widths=[52, 120, 72, None],
       caption="Unlimited advection, femlib/physics/vof.py:45. Refining dt "
               "does not help: diverged at step 9 and 27 at CFL 1.0 and 0.5.")

    warn(bd("Clipping is worse than the disease.") + " At " + mono("c_α = 0.5")
         + " with clipping, the L1 error reached " + bd("748.4%") + " and "
         "mass drift 6.5 — clipping destroys conservation, which is the one "
         "property the scheme had. With FEM-FCT, " + mono("c_α = 1") + " does "
         "complete a revolution bounded, but accuracy does " + it("not") +
         " improve (L1 0.68 → 0.91). The code's verdict on compression is "
         + bd("'SAFE but not yet USEFUL'") + ".")

    section("The Zalesak slotted disk")
    p("The standard rotating-slotted-disk test: a disk of radius 0.15 with a "
      "0.05-wide slot, rotated one full revolution about the domain centre. "
      "The exact answer at the end is the initial condition, so the error is "
      "measurable without a reference solution.")

    note("The inflow boundary condition is " + bd("required, not optional") +
         ". Omitting it made the problem ill-posed: max |α| was 0.852 in the "
         "interior but " + bd("3.282") + " (and −2.740) within 2h of a wall. "
         "That was diagnosed by advecting a " + it("smooth") + " blob to rule "
         "out the slot corners as the cause (" +
         code_ref("femlib/physics/vof.py:293") + ").")

    warn("The shape tolerance on this test — L1 relative < 1.0 — is labelled "
         "in the code as " + bd("'a regression bar only'") + ", explicitly "
         "'NOT to certify a good interface scheme'. A tolerance that admits "
         "100% error is a guard against getting worse, not a claim of "
         "accuracy, and calling it anything else would be dishonest.")


# =============================================================================
def _ch_fsi():
    chapter("Fluid–Structure Interaction and Vortex-Induced Vibration",
            label="ch:fsi")

    p("A cylinder on a spring, free to move transversely in the flow it "
      "disturbs. This is the most involved module: a structural integrator, "
      "a moving mesh, and a coupling scheme " + cite("TurekHron06") +
      " that can be unconditionally "
      "unstable if chosen carelessly.")

    section("The structure")
    p("A damped linear oscillator per degree of freedom, " +
      mono("m s̈ + c ṡ + k s = F") + ". The benchmark parameters are the mass "
      "ratio m*, damping ratio ζ and reduced velocity U_r, and " +
      mono("Oscillator.from_viv_parameters") + " inverts them:")
    eq(r"m = m^{*}\rho_f \frac{\pi D^{2}}{4}, \quad f_n = \frac{U}{U_r D}, "
       r"\quad k = m(2\pi f_n)^{2}, \quad c = 2\zeta\sqrt{km}",
       label="eq:viv", src=("Khalak99", "Williamson04"))

    note("Note what U_r does: at fixed U, D and m*, sweeping U_r sweeps the "
         + bd("spring stiffness") + ". A lock-in sweep is a stiffness sweep, "
         "not a velocity sweep.")

    section("Newmark-β")
    p(cite("Newmark59") + " The structure is advanced with " + mono("β = 1/4, γ = 1/2") + " — the "
      "average-acceleration member, second order and unconditionally stable. "
      "The predictor is split out from the corrector because the coupled "
      "solver needs it: during sub-iterations the predictor is " + bd("fixed") +
      " while only the force changes.")

    source_excerpt("femlib/physics/fsi.py", 369, 377,
                   caption="NewmarkIntegrator.step, femlib/physics/fsi.py:358. "
                           "One scalar solve for the new acceleration.")

    keyresult("Verified: observed order " + mono("1.99–2.00") + "; energy "
              "drift " + mono("1.2e-14") + " over 100 periods for the "
              "undamped conservative member; resonance phase π/2 to "
              + mono("5e-04") + ". The energy check needs no reference "
              "solution at all.")

    section("ALE and the geometric conservation law")
    p("When the body moves, the mesh moves " + cite("Donea82", "Lesoinne96") +
      ". Mesh displacement is solved as a "
      "harmonic problem with " + bd("stiffening") + " — small elements are "
      "made stiffer by the weight " + mono("κ_e = (V_max/V_e)^χ") + ", so the "
      "cells nearest the moving body deform least and survive largest "
      "motions. The mesh velocity is then subtracted from the advecting "
      "velocity only.")

    keyresult("The geometric conservation law requires that the volume swept "
              "by the moving mesh equals the integral of the boundary flux. "
              "Verified to " + mono("8.5e-15") + ", with the endpoint error "
              "matching the closed form at ratio " + mono("1.00000") + ". A "
              "further control: running the ALE path with mesh velocity zero "
              "reproduces the Eulerian result to " + bd("exactly 0.0") + ".")

    section("Added mass: why loose coupling can be unconditionally unstable")
    p("A body accelerating through an incompressible fluid must accelerate "
      "some fluid with it. For a circular cylinder that added mass equals the "
      "displaced fluid mass exactly, " + mono("m_a = ρ_f πR²") + ". In a "
      "loosely-coupled scheme the fluid force is one step old, so this term "
      "appears explicitly and amplifies the solution by " + mono("m_a/m = 1/m*")
      + " per step.")

    warn("If " + mono("m* < 1") + " that factor exceeds 1 and the scheme is "
         + bd("unconditionally unstable") + " — " + bd("no time step rescues "
         "it") + ", because the stabilising term is O(dt²) while the "
         "amplification is O(1). This is the added-mass instability " + cite("Causin05") + " of Causin "
         "et al., and it is why the oracle refuses the combination outright.")

    keyresult("The gate verifies the amplification against the closed form to "
              + mono("2.2e-16") + " and brackets the threshold: at " +
              mono("m* = 1.01") + " the solution decays (0.990), at " +
              mono("m* = 0.99") + " it grows (1.010). Aitken relaxation "
              "converges in 3 iterations at every mass ratio tested down to "
              + mono("m* = 0.1") + ".")

    section("Aitken dynamic relaxation")
    p("Strong coupling iterates fluid and structure to convergence within "
      "each step. The plain fixed point diverges in exactly the regime that "
      "needs it, so relaxation is a requirement rather than a refinement. "
      "Aitken " + cite("Kuttler08") + " chooses the factor from two successive residuals:")
    eq(r"\omega^{k} = -\omega^{k-1}\,\frac{\mathbf{r}^{k-1}\cdot"
       r"(\mathbf{r}^{k}-\mathbf{r}^{k-1})}{\|\mathbf{r}^{k}-"
       r"\mathbf{r}^{k-1}\|^{2}}", label="eq:aitken", src="Kuttler08")

    warn(bd("Note the minus sign.") + " The formula is often quoted without "
         "it, and with the wrong sign the iteration relaxes " + it("away") +
         " from the solution while still producing a decreasing-looking "
         "factor — so it fails slowly rather than obviously (" +
         code_ref("femlib/physics/fsi.py:1189") + ").")

    section("Stability is not accuracy")
    p("Above m* = 1, loose coupling is stable and runs cleanly. It is also "
      "wrong, in a specific and measurable way.")

    table([
        ["Scheme", "A/D", "f/f_n", "Fluid solves/step", "Wall time"],
        [bd("Aitken (strong)"), bd("0.15906"), "0.9726", "3.7", "5072 s"],
        ["Explicit (loose)", "0.15055", "0.9728", "1.0", bd("1073 s")],
        ["Difference", bd("−5.35%"), "0.0002", "—", "4.7× faster"],
    ], widths=[105, 62, 55, 90, None],
       caption="At U_r = 3.6, m* = 10. RESULTS_viv.md.")

    keyresult("The one-step lag acts as an artificial energy sink, and it "
              "lands entirely on the " + bd("amplitude") + " — frequency is "
              "unaffected to 0.02%. Use loose coupling for a survey, never "
              "for a reported amplitude. The driver runs its first sweep "
              "point both ways and falls back to Aitken automatically if they "
              "disagree by more than 2%.")


# =============================================================================
def _ch_minor():
    chapter("Porous Media, MHD, Adjoint and the Compressible Core",
            label="ch:minor")

    p("Four smaller modules, each verified against a closed form.")

    section("Porous media")
    p("Darcy-Brinkman-Forchheimer " + cite("Darcy1856", "Brinkman49", "Forchheimer1901", "Nield13", "Vafai81") + " adds two sink terms to the momentum "
      "equation — a linear Darcy drag and a quadratic Forchheimer drag:")
    eq(r"-\frac{\mu}{K}\mathbf{u} \;-\; \frac{c_F\rho}{\sqrt{K}}"
       r"|\mathbf{u}|\,\mathbf{u}", label="eq:dbf", src=("Darcy1856", "Brinkman49", "Forchheimer1901"))

    keyresult("Both are verified " + bd("exactly") + ". The Darcy assembly is "
              "checked by contracting the global matrix with a uniform field: "
              "the total must equal " + mono("(μ/K)·area") + ", which follows "
              "from partition of unity, and it does to " + mono("1e-12") + ". "
              "Forchheimer is checked by " + bd("scaling") + " — doubling the "
              "speed must quadruple the force, verified to " + mono("1e-10") +
              ". Testing the scaling separates the two coefficients, which a "
              "combined force measurement cannot.")

    note("Scope, stated plainly: only the two sink terms are assembled. "
         "Porosity is stored but never enters an assembled operator, so the "
         + mono("ρ/ε") + " and " + mono("μ_e/ε") + " scalings in the header "
         "equation are not realised in the discrete blocks.")

    section("Magnetohydrodynamics")
    p("Quasi-static MHD " + cite("Davidson01", "Shercliff53") + ": the magnetic field is " + it("imposed") + ", not "
      "induced, and the induced current is " + mono("J = σ(u × B)") + ". In "
      "two dimensions the Lorentz force reduces to a braking tensor:")
    eq(r"\mathbf{J}\times\mathbf{B} = -\sigma\,M\,\mathbf{u}, \qquad "
       r"M = \begin{bmatrix} B_y^{2} & -B_xB_y \\ -B_xB_y & B_x^{2}"
       r"\end{bmatrix}", label="eq:lorentz", src=("Davidson01", "Shercliff53"))

    p("M is " + bd("rank 1") + " — it is σ|B|² times the projector "
      "perpendicular to B. Flow " + it("along") + " the field feels no force "
      "at all.")

    keyresult("Verified: rank exactly 1, symmetric to " + mono("1e-15") + ", "
              "positive semi-definite; the assembled force matches the closed "
              "form to " + mono("1e-12") + " for a deliberately non-aligned "
              "flow; and uniform flow along B gives " + mono("4.4e-18") + ". "
              "The code notes that an isotropic σ|B|² drag would be wrong by "
              "a factor of exactly 2 in total dissipation " + it("while still "
              "producing a plausible flattened profile") + ".")

    warn("Valid only for magnetic Reynolds number Rm ≪ 1 — liquid metals in "
         "laboratory ducts " + cite("MullerBuhler01") + ". Above Rm ≈ 1 the "
         "field is advected and an "
         "induction equation would be needed, which is not implemented. The "
         "oracle rejects Rm > 1 and warns above 0.1.")

    section("Discrete adjoint")
    p("For gradient-based design " + cite("Jameson88") + ", the adjoint "
      "computes the sensitivity of an "
      "objective to " + it("every") + " design variable at the cost of one "
      "extra solve. This is a " + bd("discrete") + " adjoint " +
      cite("Giles00", "Othmer08") + " — it transposes "
      "the assembled, boundary-condition-eliminated matrix:")
    eq(r"A^{T}\lambda = \frac{\partial J}{\partial u}, \qquad "
       r"\frac{dJ}{da_i} = \left.\frac{\partial J}{\partial a_i}"
       r"\right|_{\text{explicit}} - \lambda^{T}\frac{\partial A}"
       r"{\partial a_i}u", label="eq:adjoint", src=("Giles00", "Othmer08"))

    p("The state is Stokes, deliberately: linear, so " + mono("A^T") + " is "
      "unambiguous and the identity holds to round-off. The design variable is "
      "per-element Brinkman solidity with " + bd("linear") + " interpolation "
      "— RAMP is named and deliberately rejected, so that a gate failure "
      "cannot be ambiguous between the machinery and the interpolation.")

    keyresult("Gradient versus central differences: " + mono("3.7e-08") + " "
              "at observed order " + mono("2.00") + ", using " + bd("64× "
              "fewer solves") + " than finite differences (2 against 128 for "
              "64 design variables). The ratio grows linearly with the number "
              "of design variables; the adjoint cost does not move.")

    keyresult("The gate includes a " + bd("control that must fail") + ": "
              "recomputing the gradient with the explicit term zeroed must "
              "produce an error above 100× the tolerance. It reads " +
              mono("2.2e+14") + ". A verification that cannot fail is not a "
              "verification, and the explicit term is exactly the one an "
              "implementation is most likely to drop.")

    warn("The objective was chosen so that it depends on the design both "
         "implicitly and explicitly, precisely so the explicit term is "
         "exercised. And the gate runs at " + mono("tau_scale = 0") + ": with "
         "SUPG active the Jacobian omits the stabilisation derivative, so the "
         "discrete adjoint would be inconsistent with the discrete state.")

    section("The compressible Euler core")
    p("Conservative variables " + cite("LeVeque02") + " " + mono("U = [ρ, ρu, ρv, ρE]") + ", continuous "
      "Galerkin with artificial viscosity, advanced by SSP-RK2. It is " +
      bd("not") + " a Riemann-solver-based finite-volume scheme; the exact "
      "Riemann solver is present as the " + it("reference") + ", not as a "
      "numerical flux.")

    p("The shock sensor " + cite("vonNeumann50") + " is keyed on " + bd("pressure") + ", not density:")
    eq(r"s_e = \frac{|\nabla p|\,h}{p}, \qquad \nu_a = c\,s_e\,h\,"
       r"(|\mathbf{u}|+c_s)", label="eq:shocksensor", src="Hughes10")

    keyresult("Pressure, because a contact discontinuity has a density jump "
              "but " + bd("no") + " pressure jump and is linearly degenerate "
              "— a density-keyed sensor would dissipate contacts as hard as "
              "shocks. Measured on Sod: shock position error 0.0105 (about "
              "half a cell) against contact error 0.0255 (about 1.3 cells), "
              "exactly as intended.")

    note("The sensor is clipped at 1 with the comment 'a sensor, not an "
         "amplifier'. Lumped mass implies a P1 restriction here too — the "
         "third appearance of " + mono("∫N_vertex = 0") + " in this project.")

