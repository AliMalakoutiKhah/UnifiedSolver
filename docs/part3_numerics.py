# -*- coding: utf-8 -*-
"""
PART III -- NUMERICS

Assembly, the velocity-pressure formulations and the inf-sup condition,
stabilisation, the nonlinear solvers, time integration, linear algebra, force
evaluation, and the validity oracle.  This is where the solver's specific
choices live.
"""

from style import (cite, bd, bullets, chapter, code_ref, eq, h3, it, keyresult, mono,
                   note, numbered, p, part, section, shell, sp, source_excerpt,
                   table, warn)


def build():
    part("Numerics",
         "How the weak form becomes a sparse matrix, which velocity-pressure "
         "pairings are legitimate and why, how the nonlinearity is resolved, "
         "how time is advanced, and how forces are extracted. The part ends "
         "with the validity oracle, which is the mechanism that stops an "
         "inadmissible combination of all of the above from ever running.")

    _ch_assembly()
    _ch_formulations()
    _ch_stabilisation()
    _ch_nonlinear()
    _ch_time()
    _ch_linear()
    _ch_forces()
    _ch_oracle()


# =============================================================================
def _ch_assembly():
    chapter("Assembly: From Integrals to a Sparse Matrix", label="ch:assembly")

    p("Every integral in the weak form is a sum over elements, each evaluated "
      "by quadrature on the reference element. " +
      code_ref("femlib/fem/assembly.py") + " builds them, and the whole module is "
      "vectorised over elements: the element loop is in NumPy, not Python.")

    section("AssemblyMaps: computing the bookkeeping once")
    p(mono("AssemblyMaps") + " at " + code_ref("femlib/fem/assembly.py:92") +
      " precomputes the mapping from local element degrees of freedom to "
      "global ones. Velocity degrees of freedom are " + bd("interleaved") +
      " — node " + mono("i") + " owns global rows " + mono("2i") + " and " +
      mono("2i+1") + " — and pressure degrees of freedom follow after all "
      "velocity ones at offset " + mono("p_offset = n_vel_dofs") + ".")

    table([
        ["Attribute", "Meaning"],
        [mono("gdof_u") + ", " + mono("gdof_v"),
         "Global row index of each element node's u and v component"],
        [mono("gdof_p"), "Global row of each pressure node (offset applied)"],
        [mono("edof_vel"), "Interleaved local ordering [u0,v0,u1,v1,…]"],
        [mono("p_conn"),
         "Pressure connectivity — the first n_vertices columns only"],
        [mono("_rows_vv") + ", " + mono("_cols_vv"),
         "Cached COO triplet indices, built once by " + mono("_pair")],
    ], widths=[105, None], caption="femlib/fem/assembly.py:100-210.")

    section("Element matrices")
    p("Each routine returns an array of shape " + mono("(Ne, n, n)") + " — one "
      "dense little matrix per element — which is then scattered. The "
      "quadrature loop uses " + mono("np.einsum") + " over all elements at "
      "once.")

    table([
        ["Function", "Integral", "Line"],
        [mono("mass_matrix"), mono("∫ ρ N_a N_b"), "275"],
        [mono("viscous_matrix"), mono("∫ μ ∇N_a·∇N_b") + " (Laplacian form)",
         "355"],
        [mono("stress_divergence_matrix"),
         "Coupled form, needed when μ varies", "392"],
        [mono("convection_matrix"), mono("∫ ρ N_a (u·∇N_b)"), "428"],
        [mono("gradient_matrix"), mono("−∫ N̂_p ∇·N_u") + " (sign built in)",
         "475"],
        [mono("newton_reaction_matrix"), mono("∫ ρ N_a (∂u*/∂x_j) N_b"),
         "513"],
        [mono("penalty_matrix"),
         mono("∫ λ (∇·N_a)(∇·N_b)") + ", reduced rule", "656"],
        [mono("pressure_mass_matrix"), mono("∫ N̂_a N̂_b"), "314"],
    ], widths=[150, None, 34], caption="femlib/fem/assembly.py.")

    note("Mass lumping is available but " + bd("off by default") + ". The "
         "comment at " + code_ref("femlib/fem/assembly.py:304") + " gives the "
         "reason in five words: lumping will damp a vortex street. For a "
         "steady solve it would be harmless; for the shedding benchmark it "
         "would quietly change the answer.")

    section("Scatter: superposition is a sparse-matrix conversion")
    p("Element matrices are assembled into the global system by concatenating "
      "all the triplets and letting the COO-to-CSR conversion sum duplicate "
      "entries. That summation " + it("is") + " the finite element "
      "superposition that enforces C⁰ continuity between elements — it is not "
      "an implementation detail but the method itself, expressed as a data "
      "structure conversion (" + code_ref("femlib/fem/assembly.py:42") + ").")

    source_excerpt("femlib/fem/assembly.py", 215, 221,
                   caption="The triplet builder. Repeating rows and columns "
                           "into a full outer-product index pair lets one "
                           "call scatter every element at once.")

    section("Boundary conditions by elimination")
    p("Dirichlet conditions are imposed by " + bd("elimination") + ", not by "
      "a penalty and not by lifting: move the known column to the right-hand "
      "side, zero the row " + it("and") + " the column, put 1 on the "
      "diagonal, and place the prescribed value in the load vector. This "
      "keeps the matrix symmetric, which matters for the Stokes problem and "
      "for the adjoint in Chapter 26.")

    source_excerpt("femlib/fem/assembly.py", 991, 1010,
                   caption="DirichletBC.apply, femlib/fem/assembly.py:991.")

    keyresult("The masking sandwich " + mono("D @ A @ D") + " is chosen over "
              "direct index assignment deliberately. Index assignment into a "
              "sparse matrix is O(nnz) " + it("per constrained degree of "
              "freedom") + ", which is unusably slow inside a nonlinear loop. "
              "See " + code_ref("femlib/fem/assembly.py:995") + ".")

    p("Ordering matters at corners. " + mono("velocity_bcs") + " applies the "
      "inlet first, the lid second, and no-slip " + bd("last") + ", so a "
      "corner node shared by an inlet and a wall ends up with the wall "
      "condition (" + code_ref("femlib/fem/assembly.py:1051") + "). Neumann "
      "conditions need no code at all — omitting the boundary integral " +
      it("is") + " the zero-traction condition.")


# =============================================================================
def _ch_formulations():
    chapter("Velocity–Pressure Formulations and the inf-sup Condition",
            label="ch:formulations")

    p("This is the central chapter of Part III. The zero block in equation " +
      mono("(8)") + " means velocity and pressure spaces cannot be chosen "
      "independently, and the consequences of getting it wrong are the most "
      "instructive failures in this solver.")

    section("The inf-sup (LBB) condition")
    p("For the saddle-point system to be uniquely solvable and stable "
      "independently of mesh size, the two spaces must satisfy the "
      "Ladyzhenskaya-Babuška-Brezzi condition " + cite("Brezzi91", "GreshoSani00", "Elman14") + ": there must exist a constant "
      + it("β") + " > 0, " + bd("independent of h") + ", such that")
    eq(r"\inf_{q_h}\;\sup_{\mathbf{v}_h}\;"
       r"\frac{\int_\Omega q_h\,\nabla\cdot\mathbf{v}_h\,d\Omega}"
       r"{\|\mathbf{v}_h\|_1\,\|q_h\|_0} \;\geq\; \beta \;>\; 0",
       label="eq:infsup", src=("GreshoSani00", "Elman14"))

    p("Informally: the velocity space must be rich enough that every pressure "
      "mode does visible work against it. If some pressure mode is invisible "
      "to every velocity in the space — that is, the supremum is zero for "
      "some " + it("q") + " — then that mode is unconstrained. It can be "
      "added to the solution in any amount at no cost.")

    warn("The failure is not a crash and not a large residual. An equal-order "
         "pair such as Q1/Q1 admits a " + bd("chequerboard") + " pressure "
         "mode: alternating +1/−1 on adjacent cells, whose discrete gradient "
         "at every velocity node is exactly zero. The solver converges, the "
         "velocity may be excellent, and the pressure field is polluted by an "
         "arbitrary multiple of a pattern that has nothing to do with the "
         "physics.")

    section("The pairs, and their verdicts")
    table([
        ["Pair", "Description", "Status"],
        [mono("Q2/Q1") + ", " + mono("P2/P1"), "Taylor-Hood " + cite("TaylorHood73") + ": velocity one "
         "order higher than pressure",
         bd("inf-sup stable") + " — no stabilisation needed"],
        [mono("P1b/P1"), "MINI " + cite("Elman14") + ": P1 velocity + bubble, P1 pressure",
         bd("inf-sup stable") + " — the bubble supplies the missing richness"],
        [mono("Q1/Q0"), "Bilinear velocity, element-constant pressure",
         bd("marginal") + " — warned; the chequerboard survives averaging"],
        [mono("Q1/Q1") + ", " + mono("P1/P1"), "Equal order",
         bd("unstable") + " with MIXED — " + bd("rejected") + "; legitimate "
         "with SUPG/PSPG"],
    ], widths=[72, 150, None], caption="The oracle rule is _rule_inf_sup, "
       "femlib/config.py:880.")

    keyresult("The MINI bubble's effect was measured, not assumed: the "
              "chequerboard indicator falls " + bd("8.4×") + " going from "
              "P1/P1 to MINI on the same mesh.")

    section("The four implemented formulations")
    p("Dispatch happens in one place, " + mono("assemble_full") + " at " +
      code_ref("femlib/fem/solver.py:187") + ". Four formulations are "
      "implemented; the rest raise " + mono("NotImplementedError") + " rather "
      "than falling through to something else.")

    h3("1. Penalty")
    p("Eliminate pressure entirely " + cite("ZTN14", "ReddyGartling10") + " by relaxing the constraint: " +
      mono("p = −λ ∇·u") + " with λ large. Substituting into the momentum "
      "equation leaves a velocity-only system.")
    eq(r"\int_\Omega \mu\,\nabla\mathbf{w}:\nabla\mathbf{u} + "
       r"\lambda\int_\Omega (\nabla\cdot\mathbf{w})(\nabla\cdot\mathbf{u}) "
       r"= \int_\Omega \mathbf{w}\cdot\mathbf{f}", label="eq:penalty", src=("ZTN14", "ReddyGartling10"))

    p("The penalty term must be integrated with a " + bd("reduced") + " rule "
      "— fewer points than the viscous term. That is what relaxes the "
      "constraint from 'everywhere in the element' to 'at the sample points "
      "only'. The assembly gate verifies this is genuinely happening by "
      "checking that the element penalty matrix has " + bd("rank ≤ 2") + " for "
      "Q1 (" + code_ref("femlib/fem/assembly.py:1305") + ") — full integration "
      "would give full rank.")

    warn(bd("Penalty locks on linear triangles, and the oracle refuses it.") +
         " Selective reduced integration relies on basis gradients " +
         it("varying") + " inside the element. P1 gradients are constant, so "
         "the one-point rule integrates the penalty term exactly and nothing "
         "is relaxed. Measured by manufactured solution: L2 order " +
         bd("−0.27") + " — the error " + it("grows") + " under refinement, "
         "monotonically worse with larger λ (0.157 at λ=1e2, 0.284 at "
         "λ=1e7). On Q1 the same code gives textbook L2 = 2.00. Rule "
         "_rule_penalty_needs_varying_gradients, " +
         code_ref("femlib/config.py:833") + ".")

    h3("2. Mixed")
    p("Solve the saddle-point system directly " + cite("TaylorHood73") + ", with an inf-sup-stable pair. "
      "No stabilisation, no parameters, and pressure is a genuine unknown. "
      "This is the formulation used for the headline cylinder result.")

    h3("3. SUPG/PSPG")
    p("Add consistent stabilisation terms " + cite("Hughes95", "HughesMallet86") + " that legitimise equal-order "
      "interpolation and simultaneously suppress convective oscillations. "
      "This is Chapter 12 in full.")

    h3("4. Artificial compressibility")
    p("Relax the constraint in pseudo-time " + cite("Chorin67", "Turkel87") + " by filling the zero block with a "
      "pressure mass matrix: " + mono("blocks['pp'] = M_p/(β dt)") + " (" +
      code_ref("femlib/fem/solver.py:243") + "). Requires " + mono("dt") + " and "
      "raises without it.")

    keyresult("Artificial compressibility " + bd("recovers the incompressible "
              "answer") + ": max|∇·u| falls as 1.4e-08, 1.4e-10, 1.4e-12, "
              "1.4e-14 across four decades of β, and it needs no pressure "
              "pin where MIXED does.")

    warn(bd("But it does not cure an inf-sup violation, and that is a trap.") +
         " On equal-order P1/P1 the pressure error reads " + mono("1.26e+06") +
         ", " + mono("14.83") + ", " + mono("14.39") + " at h = 0.12, 0.06, "
         "0.03 — velocity converges normally while pressure " + bd("stalls") +
         ". SUPG/PSPG on the same pair gives 0.174, about 85× better. The "
         "trap is that MIXED on P1/P1 is exactly singular and fails loudly, "
         "whereas artificial compressibility " + it("solves successfully and "
         "returns a plausible velocity") + ". The oracle now rejects this "
         "combination (" + code_ref("femlib/config.py:1087") + ").")

    section("Recovering pressure")
    p("For mixed and stabilised formulations pressure is an unknown and is "
      "simply extracted. For penalty it is recovered afterwards from " +
      mono("p = −λ∇·u") + " evaluated at the reduced point.")

    warn("On P2 meshes the pressure at " + bd("mid-side nodes") + " must be "
         "interpolated, not left at zero. Leaving them zero produced a " +
         bd("76% disagreement") + " between the two independent force "
         "calculations — and was completely invisible on P1 meshes, which "
         "have no mid-side nodes. Fixed at " + code_ref("femlib/fem/solver.py:490")
         + ".")


# =============================================================================
def _ch_stabilisation():
    chapter("Stabilisation: SUPG, PSPG, and When to Switch It Off",
            label="ch:stab")

    p("Two different diseases are treated by two terms that look similar. "
      "Confusing them, or applying either without measuring its effect, is a "
      "reliable way to produce a converged wrong answer.")

    section("Disease one: convective oscillations")
    p("The Galerkin method is a central difference for the convective term. "
      "Where convection dominates diffusion within one cell — measured by the "
      "element Péclet number — the discrete solution oscillates.")
    eq(r"Pe_h \;=\; \frac{|\mathbf{u}|\,h}{2\nu}", label="eq:peclet", src=("BrooksHughes82", "DoneaHuerta03"))

    p("SUPG (Streamline-Upwind Petrov-Galerkin) " + cite("BrooksHughes82") + " fixes this by weighting the "
      "residual with a modified test function " + mono("w + τ(u·∇w)") + ", "
      "adding diffusion " + bd("along the streamline only") + ". Because it "
      "multiplies the " + it("full residual") + ", it vanishes on the exact "
      "solution — it is a consistent stabilisation, not artificial viscosity.")

    section("Disease two: the inf-sup violation")
    p("PSPG (Pressure-Stabilising Petrov-Galerkin) " + cite("HughesFranca86", "Tezduyar92") + " adds a pressure-pressure "
      "block that fills the troublesome zero, legitimising equal-order "
      "interpolation.")

    section("The stabilisation parameter")
    p("Both use a parameter τ with dimensions of time, built as an inverse "
      "root-sum-square " + cite("Tezduyar92", "Codina93") + " of the three competing time scales — convective, "
      "diffusive and (when transient) the step itself:")
    eq(r"\tau \;=\; \left[\left(\frac{2|\mathbf{u}|}{h}\right)^{2} + "
       r"\left(\frac{4\nu}{h^{2}}\right)^{2} + "
       r"\left(\frac{2}{\Delta t}\right)^{2}\right]^{-1/2}",
       label="eq:tau", src=("Tezduyar92", "Codina93"))

    source_excerpt("femlib/fem/assembly.py", 831, 838,
                   caption="tau_supg, femlib/fem/assembly.py. h is a streamline "
                           "length, 2/|s·∇N| summed over nodes, not sqrt(area) "
                           "— the right measure on a stretched cell. "
                           + cite("TezduyarOsawa00") + " gives the "
                           "matrix-based alternative for cells where h is "
                           "genuinely ambiguous.")

    p("In the Stokes limit the convective term drops out and τ reduces to the "
      "diffusive branch " + mono("αh²/(4μ)") + ", which is the standard "
      "Stokes PSPG parameter (" + mono("tau_pspg_stokes") + ", " +
      code_ref("femlib/fem/assembly.py:870") + ").")

    warn(bd("Two bugs in this one parameter, both invisible in the standard "
            "test.") + " First, the Stokes PSPG parameter was written " +
         mono("h²/(4ν)/ρ") + " instead of " + mono("αh²/(4μ)") + " — "
         "dimensionally wrong, and " + bd("200× too large") + " at the "
         "benchmark's μ = 5e-3, giving a divergence RMS of 11.5 instead of "
         "~1e-6. It was invisible in the manufactured-solution test because "
         "that runs at μ = ρ = 1, where the two expressions coincide. "
         "Second, the PSPG block had the wrong " + bd("sign") + ": with " +
         mono("+L") + " the cylinder Stokes solve gave max|u| = 6.39 and "
         "normalised divergence 3.66; with " + mono("−L") + ", 1.96 and "
         "0.0235 — a factor of 156 better. See " +
         code_ref("femlib/fem/assembly.py:921") + ".")

    section("When stabilisation is the error floor")
    p("This is the most useful practical result in the chapter. SUPG/PSPG is "
      "a consistent perturbation, but its consistency error decays only as "
      + bd("O(h)") + ". Below element Péclet number 1 the flow is "
      "diffusion-dominated, Galerkin is already stable, and the "
      "stabilisation contributes nothing but a first-order error — capping "
      "the observed order at 1 no matter what element is used.")

    table([
        [mono("tau_scale"), mono("C_D"), "error vs 5.5800"],
        ["1.0", "5.8678", "0.288"],
        ["0.5", "5.7375", "0.158"],
        ["0.25", "5.6625", "0.083"],
        ["0.1", "5.6141", "0.034"],
        [bd("0.0"), bd("5.5804"), bd("0.0004")],
    ], widths=[80, 80, None],
       caption="Cylinder drag versus stabilisation scaling, P2/P1 at h=0.014. "
               "Measured element Peclet number: 0.82.")

    keyresult("Drag had been stuck about 2% high with an inter-level error "
              "ratio of 1.19 — barely first order — and the cause was the "
              "stabilisation, not the mesh, the element or the solver. The "
              "driver now computes Pe and selects " + mono("tau_scale") +
              " from it. This is " + bd("not") + " a recommendation to turn "
              "stabilisation off: at higher Reynolds number or on a coarser "
              "mesh, Pe > 1 and it is needed again.")

    note("A related discipline: the SUPG source term " + mono("τ(u·∇w)·f") +
         " must be included. Omitting it is the classic consistency error — "
         "the stabilisation then no longer vanishes on the exact solution. "
         "See " + code_ref("femlib/physics/scalar.py:520") + ", where the "
         "line carries exactly that comment.")

    warn("For scalar transport, τ must be built from the " + bd("scalar") +
         " diffusivity Γ, not the momentum viscosity ν. At Prandtl number "
         "0.01 a ν-based τ would be about 100× too large; at Schmidt number "
         "1000 it errs the other way. " + code_ref("femlib/physics/scalar.py:350")
         + " calls this 'the single most important line in this module'.")


# =============================================================================
def _ch_nonlinear():
    chapter("Resolving the Nonlinearity: Picard and Newton",
            label="ch:nonlinear")

    p("The convective term makes the momentum equation quadratic in " +
      it("u") + ". Two strategies are implemented, and the solver uses them "
      "in sequence.")

    section("Picard: freeze the advecting velocity")
    p("Linearise by evaluating the advecting velocity at the previous "
      "iterate: solve " + mono("A(u*) u = f") + " for " + it("u") + ", set " +
      mono("u* ← u") + ", repeat. Each step is a linear solve. Convergence is "
      "first order — the error is reduced by a roughly constant factor each "
      "iteration — but the basin of attraction is large, which is why it is "
      "used first.")

    h3("Under-relaxation, and an honest label")
    p("The raw fixed point can oscillate or diverge at higher Reynolds "
      "number, so the update is relaxed: " + mono("u = (1−ω)u_old + ω u_new") +
      ". The factor is adapted from the residual trend.")

    source_excerpt("femlib/fem/solver.py", 418, 422,
                   caption="The adaptive relaxation schedule, "
                           "femlib/fem/solver.py:418. Halve on growth, multiply "
                           "by 1.1 on decrease.")

    note("The docstring at " + code_ref("femlib/fem/solver.py:318") + " labels "
         "this explicitly: 'this adaptive SCHEDULE is an engineering "
         "construction — the literature gives the relaxation form but no "
         "closed-form adaptation law, so it is presented as an implementation "
         "choice rather than attributed to a source.' Presenting an invention "
         "as standard practice is the failure mode that convention exists to "
         "prevent.")

    h3("Pseudo-transient continuation")
    p("A mass matrix scaled by a pseudo-time step is added to the diagonal, "
      "then relaxed as the iteration converges " + cite("KellyKeyes98") + ": " + mono("A + M/dt") + ", "
      + mono("F + M u_old/dt") + ". Small " + mono("dt") + " makes the system "
      "diagonally dominant and the step conservative; as the residual falls, "
      + mono("dt") + " grows by 1.6× per iteration towards a Newton-like "
      "step.")

    keyresult("On residual growth the step is " + bd("held, never shrunk") +
              ". The reason is subtle and worth the space: τ contains a "
              + mono("(2/dt)²") + " term, so shrinking dt " + it("reduces") +
              " the SUPG stabilisation at exactly the moment the iteration is "
              "struggling — the opposite of the intended damping. " +
              code_ref("femlib/fem/solver.py:425") + ".")

    section("Newton: differentiate the whole operator")
    p(cite("Deuflhard11") + " Newton adds the derivative of the convective term with respect to the "
      "advecting velocity — the " + it("reaction") + " block " +
      mono("∫ρ N_a (∂u*/∂x_j) N_b") + " — which couples the velocity "
      "components. The result is quadratic convergence near the solution.")

    source_excerpt("femlib/fem/solver.py", 1249, 1255,
                   caption="newton_jacobian, femlib/fem/solver.py:1234. The "
                           "Picard operator plus one extra element block.")

    warn(bd("The Jacobian is inexact when stabilisation is active.") + " The "
         "SUPG term is quadratic in " + it("u") + " and its derivative is " +
         bd("not") + " included (" + code_ref("femlib/fem/solver.py:1246") + "). "
         "With " + mono("tau_scale > 0") + " this is therefore an inexact "
         "Newton: it still converges, but not at the full quadratic rate, and "
         "— importantly for Chapter 26 — the transposed Jacobian is not the "
         "exact discrete adjoint. The oracle warns about precisely this "
         "combination.")

    section("The strategy actually used")
    p(mono("newton_solve") + " runs three Picard iterations first, then "
      "switches (" + code_ref("femlib/fem/solver.py:1315") + "). Picard is "
      "globally robust but slow; Newton is fast but needs a good starting "
      "point. Three cheap iterations buy the basin of attraction.")

    section("Convergence criteria")
    p("Both an increment test and a residual test must pass, and at least two "
      "iterations must have run. Requiring both is not belt-and-braces — they "
      "fail differently.")

    table([
        ["Test", "Definition", "Picard default", "Newton default"],
        ["Increment", mono("‖u − u_old‖ / ‖u‖"), mono("1e-6"), mono("1e-10")],
        ["Residual", mono("‖A u − F‖ / ‖F‖") + ", free dofs only",
         mono("1e-5"), mono("1e-9")],
    ], widths=[68, 200, None, None])

    keyresult("The residual is evaluated on " + bd("free degrees of freedom "
              "only") + ". Constrained rows carry reaction forces, not "
              "residuals; including them would measure the wrong thing "
              "entirely (" + code_ref("femlib/fem/solver.py:178") + ").")

    warn("A residual that plateaus while the increment keeps falling means "
         "the operator used for the residual is not the operator being "
         "solved. Measured here once: residual stuck at " + mono("1.54e-4") +
         " while the increment reached " + mono("6.7e-7") + ". The iteration "
         "had converged — to the wrong problem.")


# =============================================================================
def _ch_time():
    chapter("Time Integration", label="ch:time")

    p("Three schemes are implemented, selected by the " + mono("scheme") +
      " argument of " + mono("transient_momentum_step") + " at " +
      code_ref("femlib/fem/solver.py:699") + ". All are implicit, and all share "
      "one code path: only the mass coefficient and the history vector "
      "differ.")

    table([
        ["Scheme", mono("scheme"), "Order", "Damping", "Effective step for τ"],
        ["Backward Euler", mono("be"), "1", "Strong", mono("dt")],
        ["BDF2", mono("bdf2"), "2", "Weak, fixed", mono("2dt/3")],
        ["Generalised-α", mono("galpha"), "2", bd("Tunable"),
         mono("α_f γ dt/α_m")],
    ], widths=[95, 55, 38, 68, None],
       caption="Crank-Nicolson is named in the enum but NOT implemented; "
               "passing it raises ValueError (femlib/fem/solver.py:801).")

    section("Backward Euler, and a cautionary tale")
    p("First order, unconditionally stable, and strongly dissipative. That "
      "dissipation is usually described as a mild inaccuracy. For a limit "
      "cycle it can be fatal.")

    warn(bd("Backward Euler suppressed the vortex street entirely.") + " Its "
         "amplitude decay is " + mono("−2π²/N") + " per oscillation period, "
         "which is " + mono("−0.327") + " at N = 60 steps per period. The "
         "Re = 100 cylinder wake instability grows at about " + mono("+0.33") +
         " per period. The two cancel almost exactly, so the computation "
         "converges to a " + bd("steady, non-shedding wake") + " — a "
         "plausible, smooth, entirely wrong answer, with no error anywhere. "
         "BDF2 damps 186× less at the same cost. Rule "
         "_rule_limit_cycle_needs_low_dissipation, " +
         code_ref("femlib/config.py:1333") + ".")

    note("That diagnosis is itself a cautionary tale, recorded in Chapter 30: "
         "the damping arithmetic above is " + it("correct") + ", and it was "
         "still not the reason the wake was not shedding in the original "
         "runs. The real cause was an unseeded, too-short run. A correct "
         "calculation supporting a believable mechanism is not evidence that "
         "the mechanism is the one operating.")

    section("BDF2")
    p("Second order from two history levels " + cite("Gresho90") + ", with the mass coefficient " +
      mono("3/(2dt)") + " and history " + mono("(2u_n − ½u_{n−1})/dt") + ". "
      "It self-starts as backward Euler when no second level is available. "
      "The equivalent single-step size for the stabilisation parameter is " +
      mono("2dt/3") + ", and passing that through matters — τ would otherwise "
      "be built for a step the scheme is not taking.")

    section("Generalised-α")
    p("Second order with a " + bd("tunable") + " high-frequency damping dial "
      "— the property BDF2 cannot offer, and the reason this is the right "
      "scheme for LES. One parameter " + mono("ρ_∞") + " ∈ [0,1] sets the "
      "spectral radius at infinite frequency.")
    eq(r"\alpha_m = \frac{3-\rho_\infty}{2(1+\rho_\infty)}, \qquad "
       r"\alpha_f = \frac{1}{1+\rho_\infty}, \qquad "
       r"\gamma = \tfrac{1}{2} + \alpha_m - \alpha_f", label="eq:galpha", src="ChungHulbert93")

    keyresult("Verified: the amplification factor at infinite frequency "
              "equals " + mono("ρ_∞") + " exactly — " + mono("0.50000") +
              " at ρ_∞ = 0.5 and " + mono("1.00000") + " at ρ_∞ = 1 (the "
              "energy-conserving limit). Temporal order, warm-started: " +
              mono("1.972, 1.989, 1.998") + ".")

    h3("Three ways to get order 1.18")
    p("This scheme's implementation is the most instructive debugging record "
      "in the project, because the order read 1.18 three times for three "
      "unrelated reasons, and every wrong version ran stably and produced "
      "smooth, plausible fields.")

    numbered([
        bd("Wrong history coefficient.") + " " +
        mono("(α_m − α_f γ)/(α_f γ)") + " instead of " +
        mono("(α_m − γ)/γ") + ". The scalar amplification test passed either "
        "way, because it checks the coefficient relations rather than the "
        "history vector. Caught by reproducing the solver's algebra on a "
        "20-line scalar ODE. The code now carries this in capitals at " +
        code_ref("femlib/fem/solver.py:849") + ".",
        bd("Extrapolation broke the boundary condition.") + " The unknown is "
        "the intermediate level, which already carries the prescribed value; "
        "extrapolating a " + it("constrained") + " degree of freedom put the "
        "inlet at exactly " + mono("1/α_f = 1.5×") + " its prescribed peak.",
        bd("The real one: an impulsive start has no consistent initial "
           "acceleration.") + " Warm-started, the same code gave 1.972–1.998. "
        "At " + mono("t = 0") + " from rest, " + mono("du/dt") + " is a delta "
        "function — probing across four decades, " + mono("|a₀|") + " scaled "
        "exactly as " + mono("1/dt_probe") + " (6.32e+04 → 6.32e+07).",
    ])

    p("The attempted fix for the third was worse than the problem: feeding "
      "the probe's finite answer to the integrator gave error " +
      mono("7.9e+01") + " where " + mono("a₀ = 0") + " gave " +
      mono("5.7e-04") + ". So " + mono("consistent_initial_acceleration") +
      " at " + code_ref("femlib/fem/solver.py:607") + " probes at two step sizes "
      "and " + bd("raises") + " when the ratio exceeds 3 — measured 10.00 "
      "impulsive, ~1.0 developed — rather than returning a number for a "
      "quantity that does not exist.")


# =============================================================================
def _ch_linear():
    chapter("Linear Algebra", label="ch:linear")

    p("Two solvers, selected by the " + mono("LinearSolver") + " enum. Both "
      "go through " + mono("solve_linear") + " at " +
      code_ref("femlib/fem/solver.py:83") + ".")

    table([
        ["Method", "Implementation", "When"],
        [mono("spsolve"), "SciPy sparse LU " + cite("Davis06"),
         bd("Default.") + " Robust, no tuning, no tolerance"],
        [mono("gmres_ilu"), "GMRES with an ILU preconditioner " + cite("Saad03", "Benzi05") + ", " +
         mono("drop_tol=1e-5") + ", " + mono("fill_factor=12") + ", restart "
         "200",
         "Long transients where repeated factorisation dominates"],
    ], widths=[80, 200, None])

    p("ILU is applied unconditionally on the iterative path — never optional. "
      "A nonzero GMRES status raises " + mono("RuntimeError") + " naming the "
      "iteration count rather than returning a half-converged vector.")

    keyresult("Measured parity at 29,675 degrees of freedom: spsolve 0.52 s "
              "versus GMRES total 0.51 s, agreement " + mono("5.7e-11") +
              ", 3 GMRES iterations, preconditioner filling to 10.6×. The "
              "iterative path wins only when the same matrix structure is "
              "factorised thousands of times.")

    warn("The oracle rejects " + mono("linear_tol ≥ tol_residual") + ". If "
         "the linear solve is no more accurate than the nonlinear bar, the "
         "outer iteration stalls on linear-solver error and the reported "
         "residual measures the preconditioner rather than the physics. Use "
         + mono("linear_tol ≤ 0.01 × tol_residual") + " (" +
         code_ref("femlib/config.py:1134") + ").")


# =============================================================================
def _ch_forces():
    chapter("Extracting Forces", label="ch:forces")

    p("Drag and lift are the quantities the benchmarks are judged on, so they "
      "are computed " + bd("two independent ways") + " and compared. "
      "Agreement between two different discretisations of the same physical "
      "force is evidence; a single number is only an assertion (" +
      code_ref("femlib/fem/solver.py:567") + ").")

    section("Method 1: the consistent reaction")
    p(mono("body_force_reaction") + " at " +
      code_ref("femlib/fem/solver.py:1373") + ". Reassemble the operator, form " +
      mono("R = A·u") + ", and sum the residual entries at the body nodes. "
      "By Newton's third law the force the body exerts on the fluid is the "
      "negative of that reaction. This is a variational quantity and is "
      "usually the more accurate on a coarse mesh.")

    warn("SUPG and the pseudo-transient mass term are " + bd("deliberately "
         "excluded") + " from this reassembly. SUPG is a numerical device, "
         "not a physical stress, and its contribution to a boundary reaction "
         "is an artifact that grows with Reynolds number.")

    section("Method 2: the surface traction integral")
    p(mono("body_force_traction") + " at " +
      code_ref("femlib/fem/solver.py:1420") + ". Integrate the stress tensor "
      "against the outward normal along the body surface:")
    eq(r"F_i = \int_\Gamma \sigma_{ij} n_j\,d\Gamma, \qquad "
       r"\sigma_{ij} = -p\,\delta_{ij} + \mu\left(\frac{\partial u_i}"
       r"{\partial x_j} + \frac{\partial u_j}{\partial x_i}\right)",
       label="eq:traction", src="ReddyGartling10")

    p("The edge is walked with a 3-point Gauss rule, and the tangent is "
      "obtained by the chain rule " + it("through the isoparametric map") +
      ", not from the chord between endpoints.")

    warn(bd("Both refinements were found by disagreement, not by inspection.")
         + " Using the straight chord on a curved P2 edge gave drag " +
         mono("3.234") + " against the reaction method's " + mono("5.696") +
         ". Zero mid-side pressures gave " + mono("3.27") + " against " +
         mono("5.75") + ". With the isoparametric edge map the perimeter now "
         "recovers " + mono("0.314159") + " exactly, and the two methods "
         "agree to " + bd("0.07%") + ".")

    section("Coefficients")
    eq(r"C_D = \frac{2F_x}{\rho U^{2} L}, \qquad "
       r"C_L = \frac{2F_y}{\rho U^{2} L}", label="eq:coeffs", src="SchaferTurek96")

    warn("Report which convention you are using. For the unsteady benchmark, "
         "comparing drag as a period " + it("mean") + " rather than the "
         "published " + mono("c_Dmax") + " makes this solver look 1.8% low "
         "instead of 0.68%. The same computation, two conventions, two "
         "conclusions.")


# =============================================================================
def _ch_oracle():
    chapter("The Validity Oracle", label="ch:oracle")

    p("Thirty rules in " + code_ref("femlib/config.py") + ", each carrying a "
      "severity, a reason and a citation. This chapter lists them all, "
      "because the rule set is the most compact statement of what this solver "
      "believes about its own methods.")

    section("How it works")
    shell("from femlib.config import RunConfig, validate, report\n"
          "cfg = RunConfig(formulation=Formulation.MIXED,\n"
          "                element=ElementPair.P1_P1)\n"
          "issues = validate(cfg, raise_on_error=False)\n"
          "print(report(cfg, issues))")

    p(mono("validate") + " runs " + bd("every") + " rule before raising, so "
      "the user is told about all problems at once rather than discovering "
      "them one re-run at a time. " + mono("report") + " never raises. An " +
      mono("Issue") + " carries " + mono("severity") + ", " + mono("rule") +
      ", " + mono("message") + " and an optional " + mono("citation") + ".")

    section("The complete rule set")
    _rule_table()

    section("Rules that encode a measurement")
    p("The Phase-6 rules quote the number that justifies them, so a doubter "
      "can check rather than defer. This is the difference between a rule and "
      "a preference.")

    table([
        ["Rule", "The measurement it quotes"],
        ["fsi/added-mass", "Amplification is exactly " + mono("m_a/m = 1/m*") +
         "; verified against the closed form to " + mono("2.2e-16") + "; "
         "threshold bracketed at m* = 1.01 (decays 0.990) and 0.99 (grows "
         "1.010)"],
        ["fsi/coupling-accuracy", "Loose coupling at m* = 10 gives amplitude "
         + bd("5.35% low") + " while frequency is right to 0.02%, at 4.7× "
         "less cost"],
        ["time-scheme/dissipation", "Backward Euler damps " + mono("−2π²/N") +
         " = −0.327 per period at N = 60, against wake growth ≈ +0.33; BDF2 "
         "damps 186× less"],
        ["mesh/shedding-resolution", "h = 0.04 decays at ratio 0.84 per "
         "period; h = 0.03 sheds cleanly"],
        ["galpha/rho-inf-range", "Infinite-frequency amplification equals "
         "ρ_∞ exactly: 0.50000 and 1.00000"],
        ["compressible/element", "P1/P1 pressure error 1.26e+06, 14.8, 14.4 "
         "under refinement — it stalls; PSPG gives 0.17"],
        ["penalty/locking", "Manufactured-solution L2 order −0.27 on P1: the "
         "error grows under refinement"],
    ], widths=[118, None])

    section("Testing an oracle in both directions")
    p("The gate at " + code_ref("femlib/config.py:1612") + " asserts that " +
      bd("7 configurations are rejected and 5 are accepted") + ".")

    keyresult("Testing only rejection is the classic mistake: a rule that "
              "rejects everything passes every rejection test and is "
              "worthless. The must-accept list is what makes the rule set "
              "falsifiable.")

    warn("Three Phase-6 rules were written with " +
         mono("getattr(cfg, ..., None)") + " guards against fields that did "
         "not exist, which made them " + bd("silently unfirable") + " — dead "
         "code that looked like protection. They were caught only by "
         "asserting that a deliberately bad configuration " + it("is") +
         " rejected. A related failure: " + mono("--gates") + " once reported "
         "three of eight modules as 'no gate' and still exited 0. An "
         "aggregator that treats a missing check as neutral conceals exactly "
         "the gap it exists to reveal, so absence is now a failure.")


def _rule_table():
    """The 30 oracle rules.  Kept in its own function for readability."""
    rows = [["Rule id", "Severity", "What it refuses or warns about"]]
    E, W = bd("error"), "warning"
    data = [
        ("element/mesh", E, "Triangular pair on a quad mesh, or the reverse — "
         "the shape functions have no cell to live on"),
        ("geometry/mesh", E, "Structured quad mesh on a curved boundary — a "
         "tensor-product grid cannot conform to a circle"),
        ("penalty/element", E, "Penalty with a pressure-carrying pair — "
         "penalty eliminates pressure"),
        ("penalty/locking", E, "Penalty on P1 triangles — constant gradients "
         "defeat reduced integration; measured order −0.27"),
        ("inf-sup", E, "Unstabilised mixed with an equal-order pair — "
         "chequerboard pressure modes"),
        ("inf-sup", W, "Mixed with Q1/Q0 — usable, but pointwise pressure is "
         "not trustworthy"),
        ("redundant-stabilisation", W, "Stabilised formulation with an "
         "inf-sup-stable pair — valid, slightly over-engineered"),
        ("les/steady", E, "Steady LES — a scale-resolving model with no time "
         "to resolve"),
        ("les/2d", W, bd("Any 2-D LES") + " — the cascade reverses; output is "
         "not a turbulence prediction"),
        ("turbulence/regime", W, "Turbulence model below Re = 1000, or no "
         "model above Re = 5000"),
        ("k-epsilon/wall", W, "k-ε near a wall without wall functions — the "
         "defect that motivated k-ω " + cite("Wilcox88", "Wilcox06")),
        ("multiphase/steady", E, "Steady level set, VOF or particles — "
         "interface transport is an evolution problem"),
        ("multiphase/duplicate", E, "Level set and VOF together — two "
         "independent, inconsistent interfaces"),
        ("coupling/one-way", E, "One-way coupling for a module that feeds "
         "back into momentum"),
        ("heat/coupling", W, "One-way heat — correct for forced convection, "
         "wrong for natural convection " + cite("Incropera11")),
        ("compressible/steady", W, "Steady artificial compressibility — a "
         "constraint-relaxation device, not compressible flow"),
        ("compressible/element", E, "Artificial compressibility on an "
         "equal-order pair — solves, but pressure stalls"),
        ("projection/element", E, cite("Chorin68") + " Projection with "
         "Q1/Q0 — no continuous "
         "space for the pressure Poisson solve"),
        ("linear/tolerance", E, "GMRES tolerance ≥ nonlinear tolerance — the "
         "outer iteration would stall on solver error"),
        ("linear/iterative", W, "GMRES+ILU departs from the direct-solver "
         "constraint and adds an error source"),
        ("time/dt, time/t_end", E, "Non-positive step, or an end time shorter "
         "than one step"),
        ("time/cost", W, "More than 20,000 steps — likely hours with a direct "
         "solver"),
        ("time/les-scheme", W, "Crank-Nicolson with LES — non-dissipative "
         "where damping is wanted " + cite("Jansen00")),
        ("penalty/range", E, "Penalty parameter outside [1e4, 1e12] — too "
         "small does not constrain, too large loses the physics to round-off"),
        ("relaxation/range", E, "ω₀ outside (0, 1]"),
        ("mms/turbulence", W, "Manufactured solution with a turbulence model "
         "the solution does not satisfy"),
        ("geometry/element-order", W, "First-order pair on a curved boundary — "
         "O(h²) geometric error contributes to drag"),
        ("fsi/steady", E, "Steady FSI — an oscillation amplitude does not "
         "exist in a steady solution"),
        ("fsi/added-mass", E, "Loose coupling at m* < 1 — unconditionally "
         "unstable; no time step rescues it"),
        ("fsi/coupling-accuracy", W, "Loose coupling at m* > 1 — stable, but "
         "5.35% low on amplitude"),
        ("mhd/quasi-static", E, "Rm > 1 — the model treats B as imposed"),
        ("adjoint/inconsistent", W, "Adjoint with SUPG active — the Jacobian "
         "omits the stabilisation derivative"),
        ("time-scheme/unimplemented", E, "A scheme the enum names but the "
         "solver does not implement"),
        ("galpha/rho-inf-range", E, "ρ_∞ outside [0,1] — it is a spectral "
         "radius; above 1 it amplifies"),
        ("galpha/no-damping", W, "ρ_∞ = 1 with LES — unresolved scales alias "
         "back " + cite("Jansen00")),
        ("mesh/shedding-resolution", W, "Cylinder at Re ≥ 47 with h > 0.03 — "
         "too coarse to shed; reports a silent null result"),
    ]
    for rule, sev, what in data:
        rows.append([mono(rule), sev, what])
    table(rows, widths=[128, 44, None], fontsize=7.4,
          caption="All rules registered in _RULES, femlib/config.py:1504. "
                  "Some rule functions emit more than one issue, so the row "
                  "count exceeds 30.")

