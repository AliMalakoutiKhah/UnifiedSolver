# -*- coding: utf-8 -*-
"""
PART V -- VERIFICATION AND RESULTS

What has been checked, against what, to what tolerance -- and what is
deliberately NOT claimed.  Every number in this part comes from a recorded
run; the RESULTS_*.md files in the repository are the primary source.
"""

from style import (cite, bd, bullets, chapter, code_ref, eq, h3, it, keyresult, mono,
                   note, numbered, p, part, section, shell, sp, source_excerpt,
                   table, warn)


def build():
    part("Verification and Results",
         "Verification asks whether the equations are solved correctly; "
         "validation asks whether they are the right equations. This part is "
         "almost entirely the former. Each chapter states the tolerance, the "
         "reference and its provenance, and — where it applies — what the "
         "result does not entitle anyone to claim.")

    _ch_philosophy()
    _ch_mms()
    _ch_cylinder()
    _ch_shedding()
    _ch_bubble()
    _ch_compressible()
    _ch_viv()
    _ch_lessons()


# =============================================================================
def _ch_philosophy():
    chapter("What Counts as Evidence", label="ch:evidence")

    p("A solver that runs is not a solver that works. This chapter sets out "
      "the standard the rest of Part V is held to.")

    section("A hierarchy of checks")
    table([
        ["Level", "What it compares", "Strength"],
        ["Identity", "A property the discretisation must satisfy " +
         it("exactly") + ": partition of unity, row sums, conservation, "
         "symmetry", bd("Strongest") + " — a failure is unambiguous and "
         "needs no judgement"],
        ["Closed form", "An analytic solution " + cite("Shercliff53") + ": Poiseuille, Hartmann, "
         "Brinkman, the exact Riemann solution",
         "Very strong, where one exists"],
        ["Manufactured solution", "A chosen solution with the source term "
         "derived to match; measures the " + it("order") + " of accuracy",
         "Strong — tests the scheme, not just the answer"],
        ["Published benchmark", "Someone else's carefully computed numbers " + cite("Oberkampf10"),
         "Useful, but only as good as the reference data"],
        ["Plot", "It looks right", bd("Not evidence")],
    ], widths=[95, 175, None])

    section("Two rules this project follows")
    numbered([
        bd("A tolerance must be derived, not chosen.") + " Four hand-picked "
        "tolerances in this project failed " + it("correct") + " code. The "
        "discipline is to name the mechanism that sets the floor — the format "
        "precision of a CSV, the accuracy of the linear solve, the level-to-"
        "level spread of the reference itself — and set the tolerance from "
        "it.",
        bd("A gate must be able to fail.") + " Wherever practical the gates "
        "include a " + it("falsification") + " control: a deliberately broken "
        "variant that must be rejected. The adjoint gate drops a term and "
        "requires the error to explode to " + mono("2.2e+14") + "; the FSI "
        "module has " + mono("verify_gate_discriminates") + "; the oracle "
        "asserts five configurations that must be " + it("accepted") + " as "
        "well as seven that must be refused.",
    ])

    warn("The second rule exists because of a real failure here. Three "
         "oracle rules were guarded with " + mono("getattr(cfg, …, None)") +
         " against fields that did not exist, making them silently "
         + bd("unfirable") + " — dead code that read as protection. Only a "
         "must-reject assertion found them.")


# =============================================================================
def _ch_mms():
    chapter("The Method of Manufactured Solutions", label="ch:mms")

    p("A benchmark tells you whether an answer is right. A manufactured "
      "solution tells you whether the " + bd("scheme") + " is right, which is "
      "a stronger and more portable statement.")

    section("The idea")
    p("Choose a smooth function " + cite("Roache02", "Salari00") + ", substitute it into the governing equations, "
      "and whatever does not cancel becomes a source term. That function is "
      "now the exact solution of the modified problem, so the error can be "
      "computed everywhere and its decay rate measured under refinement.")
    eq(r"\|e\|_{L^2} \sim C h^{\,p} \;\Longrightarrow\; "
       r"p = \frac{\ln(\|e_1\|/\|e_2\|)}{\ln(h_1/h_2)}", label="eq:order", src=("Roache02", "Salari00"))

    p("The expected orders follow from interpolation theory: for a velocity "
      "space of polynomial order " + it("k") + ", the L2 error should decay "
      "as " + mono("h^(k+1)") + " and the H1 (gradient) error as " +
      mono("h^k") + ". Anything less means something is wrong — and an order "
      "that is too " + it("high") + " usually means the test is measuring "
      "something other than the discretisation error.")

    section("What is measured")
    table([
        ["Study", "Case", "Result"],
        [mono("run_mms"), "Taylor-Green, Q1, penalty",
         bd("L2 = 2.00, H1 = 1.00") + " — textbook"],
        [mono("run_mms"), "Taylor-Green, P1 triangles, penalty",
         bd("L2 = −0.27") + " — locking; the error " + it("grows")],
        [mono("run_mms"), "P1/P1, SUPG/PSPG", "L2 = 1.95, H1 = 1.02"],
        [mono("run_scalar_mms"), "Advection-diffusion-reaction",
         "Verified to third order on P2"],
        [mono("run_turbulence_regime_mms"), "Scalar transport in a "
         "turbulence-like regime", "Order against its own expectation"],
    ], widths=[145, 150, None])

    keyresult("MMS was re-run after " + bd("every") + " fix during the "
              "cylinder debugging campaign, and returned L2 = 1.998, "
              "H1 = 1.003 each time. That is what made it possible to change "
              "the stabilisation, the traction integral and the pressure "
              "recovery without wondering whether a fix had broken the core.")

    warn(bd("MMS did not catch two of the seven cylinder bugs, and the reason "
            "is instructive.") + " The manufactured-solution study runs at "
         + mono("μ = ρ = 1") + ". The PSPG parameter bug was a " +
         it("dimensional") + " error — " + mono("h²/(4ν)/ρ") + " instead of "
         + mono("αh²/(4μ)") + " — and those two expressions " + bd("coincide") +
         " when μ = ρ = 1. At the benchmark's μ = 5e-3 it was 200× too large. "
         "A verification suite that only ever runs at unit coefficients "
         "cannot see a coefficient error.")


# =============================================================================
def _ch_cylinder():
    chapter("The Cylinder Benchmark, Re = 20", label="ch:cylinder")

    p("Schäfer and Turek's steady case " + cite("SchaferTurek96") + ", and the primary evidence that the "
      "core solver is correct. Source: " + mono("RESULTS_cylinder.md") + ".")

    shell("python run.py bench cylinder --element P2 --formulation mixed --h 0.010")

    section("Headline result")
    table([
        ["Quantity", "Reaction", "Traction", "Reference band", "Deviation"],
        [mono("C_D"), bd("5.5802"), "5.5764", "5.5700 – 5.5900",
         bd("0.00%") + " (inside)"],
        [mono("C_L"), "0.010192", "0.011172", "0.0104 – 0.0110", "1.89%"],
        [mono("Δp"), bd("0.1174"), "—", "0.1172 – 0.1176",
         bd("0.00%") + " (inside)"],
    ], widths=[60, 68, 68, 105, None],
       caption="Taylor-Hood P2/P1, mixed formulation, h = 0.010, 15 Picard "
               "iterations. The two force methods agree to 0.07%.")

    section("Mesh independence")
    table([
        [mono("h"), "DOF", mono("C_D"), "Error", "Ratio"],
        ["0.020", "29,675", "5.5863", "0.0063", "—"],
        ["0.014", "55,074", "5.5804", "0.0004", "16.1"],
        ["0.010", "98,739", bd("5.5802"), "0.0002", "1.7"],
    ], widths=[52, 72, 72, 68, None])

    warn(bd("What is not claimed: a clean order of accuracy.") + " The "
         "errors are so close to the reference band that the ratios 16.1 and "
         "1.7 reflect the " + it("band width") + ", not the discretisation. "
         "Establishing a clean order would need a manufactured solution on "
         "this geometry, not a benchmark comparison. Reporting 16.1 as an "
         "'order' would be reporting the reference's uncertainty as the "
         "solver's convergence.")

    section("Seven bugs, six found by disagreement")
    p("This is the most valuable part of the chapter. Six of the seven bugs "
      "surfaced as a " + bd("disagreement between two things that should have "
      "matched") + " — not as a crash, and not as an obviously wrong picture.")

    table([
        ["Bug", "How it surfaced", "Magnitude"],
        ["PSPG parameter had wrong dimensions", "Divergence RMS 11.5 instead "
         "of ~1e-6 at benchmark μ", bd("200×") + " too large; invisible at "
         "μ = ρ = 1"],
        ["PSPG sign error", "Normalised divergence 3.66",
         "Fixing it: " + bd("156×") + " better (→ 0.0235)"],
        ["Traction normal backwards", "Checked against the analytic radial "
         "direction", mono("n·r̂ = −1.000") + " on every edge"],
        ["Straight-edge traction integral", "Perimeter did not close",
         "Now recovers " + mono("0.314159") + " exactly"],
        ["Zero pressure at P2 mid-side nodes", "Two force methods disagreed",
         bd("76%") + " — invisible on P1"],
        ["Residual/operator inconsistency", "Residual plateaued while the "
         "increment fell", mono("1.54e-4") + " vs " + mono("6.7e-7")],
        [mono("tau_scale") + " never reached the solver",
         "A parameter sweep returned three identical results",
         "Silent no-op"],
    ], widths=[120, 145, None], fontsize=7.6)

    keyresult("The seventh is the one worth internalising: a sweep that "
              "returns " + bd("identical") + " results for different "
              "parameters is not evidence of insensitivity — it is evidence "
              "the parameter is not connected.")

    section("And one thing that was not a bug")
    note("The '25× pressure error' was a " + bd("convention mismatch") + ", "
         "not a defect. Δp is dimensional and scales as ρU². Running at "
         + mono("U = 1.0") + " against a benchmark defined at " +
         mono("ū = 0.2") + " gives exactly " + mono("(1/0.2)² = 25") + ". "
         "Correctly rescaled, the original number already agreed to " +
         bd("0.9%") + ". Before hunting a factor, check whether it is a "
         "round number in the non-dimensionalisation.")

    section("Mesh noise sets a floor on interpretation")
    keyresult("Mesh-to-mesh scatter at " + it("fixed") + " h, changing only "
              "the random seed of the generator, is " + bd("0.34%") + " in "
              "C_D — against a per-refinement-level change of 1.7–2.9%. Any "
              "claimed improvement smaller than about 0.3% on this geometry "
              "is indistinguishable from mesh noise.")


# =============================================================================
def _ch_shedding():
    chapter("Vortex Shedding, Re = 100", label="ch:shedding")

    p("The unsteady benchmark, 2D-2. Source: " + mono("RESULTS_shedding.md") +
      ". Configuration: P2/P1, unstructured triangles, BDF2, " +
      mono("tau_scale = 0") + ", a finite transverse seed of 0.05U, run to "
      "amplitude saturation.")

    shell("python run.py bench shedding        # ~50 minutes")

    section("Result")
    table([
        ["Quantity", "h=0.03", "h=0.02", bd("h=0.015"), "FeatFlow Lv6",
         "Deviation"],
        [mono("St"), "0.2794", "0.2977", bd("0.3004"), "0.30188",
         bd("−0.49%")],
        [mono("C_D max"), "3.0473", "3.2147", bd("3.1982"), "3.2200",
         bd("−0.68%")],
        [mono("C_L max"), "0.5804", "0.9315", "0.9210", "0.9859", "−6.58%"],
        [mono("C_L mean"), "—", "−0.0247", bd("−0.0169"), "−0.0173",
         bd("+2.31%")],
    ], widths=[62, 55, 55, 55, 68, None])

    note("The tolerance is 2%, chosen " + bd("no tighter than the "
         "reference's own level-to-level spread") + ": FeatFlow's max C_D "
         "moves 3.1624 → 3.2200 across Levels 3–6, i.e. 1.8%. A tolerance "
         "tighter than the reference's own convergence would be measuring "
         "noise.")

    section("The lift deficit, resolved")
    p("C_L came out 5–7% low and stayed there under global mesh refinement. "
      "Three hypotheses were tested and all three tested " + it("nothing") +
      " — because " + mono("mesh._boundary_points") + " hard-codes the "
      "cylinder surface spacing as " + mono("h_wall = 0.25·h_target") + " and "
      "never consults the boundary-layer parameters. Five combinations of "
      + mono("bl_factor") + " and " + mono("bl_thickness") + " left the hole "
      "at " + bd("exactly 126 nodes every time") + ".")

    table([
        ["Surface nodes", "First cell / R", mono("St"), mono("C_D max"),
         mono("C_L max"), "Deficit"],
        ["126 (default)", "0.0224", "0.2977", "3.2147", "0.9315", "−5.52%"],
        ["252", "0.0234", "0.2979", "3.2142", "0.9576", "−2.87%"],
        ["502", "0.0230", "0.2984", "3.1972", bd("0.9694"), bd("−1.68%")],
    ], widths=[80, 82, 55, 68, 68, None],
       caption="Only the cylinder surface spacing was refined; h_target held "
               "at 0.02. Error ratios 1.92 and 1.72 — first order.")

    keyresult("Richardson extrapolation gives " + mono("C_L max → 0.9822") +
              " against the reference " + mono("0.9859") + " — a " +
              bd("0.38%") + " gap. The cost is 13,153 → 13,717 nodes, about "
              + bd("+4%") + ". The default mesh under-resolves the cylinder "
              "surface by roughly 4× " + it("for the purpose of lift") + ", "
              "and the deficit is understood rather than open.")

    warn("The library is " + bd("not yet changed") + ", and the default gate "
         "still reports −5.52%. Making " + mono("h_wall") + " a parameter "
         "alters every existing mesh and would invalidate the numbers "
         "recorded in this chapter and the last, so it needs its own "
         "verification pass. Recording the diagnosis without silently "
         "changing the meshes is the honest ordering.")

    section("Which lift measure?")
    table([
        ["Measure", "Value", "Deviation"],
        ["Signed peak " + mono("c_Lmax") + " (used)", "0.9315", "−5.5%"],
        ["Amplitude (max−min)/2", "0.9562", "−3.0%"],
        ["|min|", "0.9808", bd("−0.5%")],
    ], widths=[160, 78, None])

    keyresult("Same computation, three defensible measures, deviations from "
              "0.5% to 5.5%. The gate uses the signed maximum because that is "
              "the published convention. As the results file puts it: picking "
              "|min| 'would report a 0.5% deviation for the same "
              "computation, and that would be " + bd("selection, not "
              "measurement") + "'.")

    section("Spatial versus temporal error")
    p("Attributing error to the right cause required varying one thing at a "
      "time. At period 8, C_L peak-to-peak: baseline 1.32995; halving " +
      mono("dt") + " gave 1.33593 (" + bd("+0.4%") + "); refining " + mono("h")
      + " from 0.03 to 0.02 gave 1.61197 (" + bd("+21%") + "). The error was "
      "spatial, not temporal.")

    warn("But time-step independence does " + it("not") + " transfer across "
         "meshes. At fixed steps-per-period the h = 0.015 run at CFL 0.95 "
         "came out " + it("worse") + " than the coarser mesh (C_D mean 3.1793 "
         "→ 3.1621). Rerunning at 90 steps per period, CFL 0.63, restored "
         "monotonicity. A CFL number established on one mesh must be "
         "re-established on the next.")


# =============================================================================
def _ch_bubble():
    chapter("The Rising Bubble", label="ch:bubble")

    p("Hysing's benchmark " + cite("Hysing09") + ", test case 1: a light bubble rising under gravity "
      "in a heavier fluid, density ratio 10, viscosity ratio 10, Re = 35, "
      "Eo = 10. Source: " + mono("RESULTS_bubble.md") + ".")

    section("Exact checks first")
    table([
        ["Check", "Result", "Exact value", "Status"],
        ["Laplace pressure jump", "101.83", "σ/R = 98.0", "3.9%"],
        ["Spurious current, max|u|", mono("1.06e-04"), "0 exactly",
         bd("4.3e-05") + " of σ/μ"],
        ["Interface curvature |κ|", "4.9841", "1/R = 5.0", bd("0.32%")],
        ["Smoothed enclosed area", "0.134957", "πR² + π³ε²/3", bd("0.01%")],
        ["Reinit mass drift, 200 steps", mono("0.00e+00"), "exact",
         bd("exact")],
        ["Reinit perimeter growth", mono("1.18e-05"), "0", "stable"],
        ["Advection centroid error", mono("5.85e-05"), "exact translation",
         bd("exact")],
    ], widths=[135, 72, 92, None])

    keyresult("The Laplace test is the sharpest: with zero gravity and equal "
              "densities the exact velocity is " + bd("zero") + ", so any "
              "motion is purely numerical. Measuring 4.3e-05 of the capillary "
              "velocity means the surface-tension force and the pressure "
              "gradient nearly balance — a well-balanced implementation, and "
              "it passed on the first attempt.")

    section("Benchmark comparison, and the ε trade-off")
    table([
        ["Quantity", "ε = 1.5h", bd("ε = 0.5h"), "Reference",
         "Error at 0.5h"],
        ["Maximum rise velocity", "0.1988", bd("0.2353"), "0.2417",
         bd("2.7%")],
        ["Time of maximum", "1.255", "0.960", "0.9215", "4.2%"],
        ["Centre of mass at t = 3", "0.9901", bd("1.0685"), "1.081",
         bd("1.2%")],
        ["Minimum circularity", "0.6605", "0.8312", "0.9012", "7.8%"],
    ], widths=[125, 62, 62, 68, None],
       caption="h = 0.03, dt = 0.005, T = 3, 9045 nodes, ~2300 s per run.")

    p("Narrowing the interface width from 1.5h to 0.5h improved rise velocity "
      "from 17.7% to 2.7% error and centre of mass from 8.4% to 1.2%. It "
      "also raised the spurious current from 4.3e-05 to 2.0e-03 of the "
      "capillary velocity — a genuine trade-off, tabulated rather than "
      "resolved by preference.")

    section("Three different convergence behaviours")
    table([
        [mono("h"), "Rise velocity", "Centre of mass", "Circularity"],
        ["0.045", "5.8% error", "1.2% error", "5.9% error"],
        ["0.030", bd("2.7%"), bd("1.2%"), "7.8%"],
        ["Behaviour", "converging", bd("converged"), bd("diverging")],
    ], widths=[60, None, None, None],
       caption="ε/h fixed at 0.5, dt fixed at 0.005.")

    warn(bd("Circularity moves away from the reference under refinement, and "
            "that is diagnosed rather than reported as an error.") + " "
         "Circularity is perimeter/√area reconstructed from a contour, and "
         "the reconstruction becomes " + it("more") + " sensitive as h falls. "
         "The metric once read " + mono("1.0537") + " for a perfect circle — "
         "above its own theoretical bound of 1. The 7.8% gap should not be "
         "read as 7.8% error in the physics.")

    warn(bd("What is not claimed: an observed order of accuracy.") + " "
         "Richardson needs three levels at a constant ratio; only two were "
         "completed. And " + mono("dt") + " was held fixed while h fell, so "
         "the O(dt) backward-Euler error does not refine — an order fitted "
         "here would measure a mixture of two errors, only one of which is "
         "changing.")

    keyresult("A prediction that turned out wrong, recorded because it "
              "shortens the next investigation: evaluating material "
              "properties at Gauss points changed the " + it("local") + " "
              "operators substantially (mass matrix by up to 19%, stress "
              "divergence by up to 20.8%, across 423 of 4422 cut elements) "
              "and changed the " + it("answer") + " not at all — rise "
              "velocity 0.22669 vs 0.22668. A large local change is not "
              "evidence of a large global effect.")


# =============================================================================
def _ch_compressible():
    chapter("Compressible Flow: Sod's Shock Tube", label="ch:sod")

    p("The shock tube of Sod " + cite("Sod78") + ". Two independent pieces, "
      "verified separately because they solve different problems " + cite("Toro09") + ": artificial compressibility as a route to "
      "incompressible flow, and a genuine compressible Euler core. Source: "
      + mono("RESULTS_compressible.md") + ".")

    section("Gate 0: calibrate the reference before using it")
    table([
        ["Quantity", "Computed", "Toro Table 4.1", "Error"],
        [mono("p*"), "0.30313", "0.30313", "0.0001%"],
        [mono("u*"), "0.92745", "0.92745", "0.0003%"],
        [mono("ρ*_L"), "0.42632", "—", "0.0001%"],
        [mono("ρ*_R"), "0.26557", "—", "0.0014%"],
    ], widths=[72, 82, 105, None],
       caption="The exact Riemann solver is verified against published values "
               "BEFORE it is used to judge the scheme.")

    keyresult("This ordering is the point. A gate is only as good as its "
              "reference data, and in this project reference values entered "
              "from memory were wrong two times out of three. Calibrating the "
              "reference first costs one test and removes an entire class of "
              "false conclusions.")

    section("Gate 1: convergence")
    table([
        [mono("h"), "Nodes", mono("L1(ρ)"), mono("L1(u)"), mono("L1(p)"),
         "Mass drift"],
        ["0.040", "676", "0.0642", "0.2014", "0.0772", mono("6.66e-05")],
        ["0.020", "2601", "0.0440", "0.1081", "0.0447", mono("2.55e-09")],
        ["0.010", "10201", "0.0249", "0.0595", "0.0249", bd("2.59e-15")],
    ], widths=[50, 55, 68, 68, 68, None])

    keyresult("Observed L1(ρ) order " + bd("0.55 → 0.82") + ", and 0.86 for "
              "both velocity and pressure. First order is the " + bd("Godunov "
              "ceiling") + " at a discontinuity — a scheme reporting second "
              "order here would be reporting an error, not an achievement.")

    section("Gate 2: conservation")
    table([
        ["Quantity", "Drift"],
        ["Mass", mono("2.59e-15")],
        ["Energy", mono("5.05e-15")],
        ["x-momentum vs the exact impulse", mono("3.33e-14")],
        ["max|v| (zero by symmetry)", mono("0.00e+00")],
        ["min ρ / min p", "0.1250 / 0.1000, both strictly positive"],
    ], widths=[200, None])

    note("Momentum is " + it("not") + " conserved, and should not be: the "
         "fixed end states do work on the domain. It is therefore compared "
         "against the exact impulse " + mono("(p_L − p_R)·t") + " rather than "
         "against zero. Comparing it against zero would fail a correct code.")

    section("Three bugs, all in the diagnostics")
    bullets([
        "Momentum drift reported as " + mono("1.8e+29") + " — from dividing "
        "by exactly zero.",
        "NaN wave positions — from " + mono("np.gradient") + " with "
        + mono("dx = 0") + " on the 2-D strip.",
        "'Shock at x = 0.30, exact 0.85' — the rarefaction fan has a "
        + it("steeper") + " pressure gradient (2.749) than the "
        "~3-cell-smeared shock, so " + mono("argmax") + " locked onto the fan.",
    ])

    keyresult("All three were exposed by a cross-check: " + mono("L1(ρ)") +
              " was " + mono("0.044") + ", and a shock 0.55 out of position "
              "would give an L1 error near 50%. Two diagnostics disagreeing "
              "is what localised the fault to the diagnostic rather than the "
              "solver.")


# =============================================================================
def _ch_viv():
    chapter("Vortex-Induced Vibration and Lock-In", label="ch:viv")

    p("A spring-mounted cylinder at Re = 100, m* = 10, ζ = 0.01. Source: " +
      mono("RESULTS_viv.md") + ".")

    warn(bd("Blockage moves the lock-in band, and this cost a whole sweep.") +
         " The benchmark channel gives 24% blockage, which raises the "
         "measured Strouhal number to 0.2794. Lock-in therefore sits at "
         + mono("U_r = 1/St = 3.58") + ", " + bd("not") + " the textbook "
         "5–6. The first sweep was centred on the textbook band and found "
         "nothing interesting, because it never entered the band.")

    section("The sweep")
    table([
        [mono("U_r"), mono("A/D"), mono("f/f_n"), mono("C_D"),
         mono("C_L") + " pp", "Saturated?"],
        ["2.5", "0.0200", "0.710", "3.04", "1.79", "beating"],
        ["3.0", bd("0.2392"), "0.937", bd("3.53"), bd("3.66"),
         bd("no — still growing")],
        ["3.6", "0.1591", "0.973", "3.15", "0.89", "yes (ratio 1.009)"],
        ["4.0", "0.0684", "1.153", "2.99", "0.76", "beating"],
        ["4.5", "0.0394", "1.231", "3.00", "0.93", "beating"],
        ["fixed", "—", "—", "3.03", "1.396", "reference"],
    ], widths=[42, 62, 55, 55, 60, None],
       caption="h = 0.03, P2/P1, 15,030 DOF, BDF2, 60 steps/period, Aitken "
               "coupling, 14 periods each.")

    section("Three independent signatures of lock-in")
    numbered([
        bd("Amplitude.") + " A/D peaks at 0.239 and falls to 0.020–0.039 in "
        "the wings — a factor of 6 to 12.",
        bd("Frequency capture.") + " f/f_n runs 0.710, 0.937, 0.973, 1.153, "
        "1.231, crossing 1.0 in the peak region. Measured from the "
        "displacement history, " + it("independently of amplitude") + ".",
        bd("Mean drag amplification.") + " C_D rises to 3.53 from 3.03 fixed "
        "(+17%) and returns to 2.99–3.00 in the wings.",
    ])

    keyresult("The third is the strongest evidence precisely because the "
              "sweep was " + bd("not designed around it") + ". Amplitude and "
              "frequency could in principle both be artefacts of the same "
              "error; drag is a different quantity computed a different way, "
              "and it agrees.")

    section("What is deliberately not claimed")
    warn("The status is: " + bd("the mechanism is demonstrated, the "
         "amplitude is not yet quotable") + ". Three reasons, all stated in "
         "the results file:")
    numbered([
        "The peak point at U_r = 3.0 is " + bd("still growing") + " at ratio "
        "1.049 after 14 periods. It is a lower bound, not a peak. The "
        "peak region needs about 25 periods.",
        "The underlying fixed-cylinder lift is 6.6% low and mesh-converged "
        "(Chapter 30) — the amplitude inherits that.",
        "Blockage: St = 0.279 here against ~0.16–0.17 unconfined. A "
        "like-for-like comparison against published open-domain data needs a "
        "wide-domain rerun that has not been done.",
    ])

    p("Literature " + cite("Khalak99", "Placzek09", "Anagnostopoulos92") +
      " reports A/D ≈ 0.5–0.6 at m* ≈ 10. The measured peak is "
      "≥ 0.24 and not converged. Quoting that as a 50% discrepancy would be "
      "comparing a lower bound in a blocked channel against a converged value "
      "in open flow — three differences at once.")

    note("A hard practical limit found along the way: h = 0.04 " + bd("cannot "
         "shed") + " at Re = 100 — the lift envelope decays at ratio 0.84 per "
         "period. h = 0.03 is the coarsest mesh that sustains the limit "
         "cycle, and that floor is now an oracle warning.")


# =============================================================================
def _ch_lessons():
    chapter("What Went Wrong, and What It Cost", label="ch:lessons")

    p("A chapter of failures, because they generalise better than the "
      "successes. Every item here produced a plausible number.")

    section("Four 'physics failures' that were not physics")
    table([
        ["Symptom", "Blamed on", "Actual cause"],
        ["Wake would not shed at Re = 100",
         "Backward-Euler damping, then SUPG diffusion, then mesh resolution — "
         + bd("each with correct supporting arithmetic"),
         "An unseeded, too-short run"],
        ["Lock-in sweep found nothing",
         "The coupling scheme", "The sweep was centred on the textbook band; "
         "blockage had moved it to 3.6"],
        ["Drag off by 1.26%", "The solver",
         "Convention: peak vs period mean. Corrected: 0.17%"],
        ["Lift deficit of 7.0%", "Mesh resolution",
         "Reference values entered from memory — two of three wrong. The real "
         "deficit was 6.6%"],
    ], widths=[115, 165, None])

    warn(bd("None of these errored. Each produced a plausible number.") +
         " The generalisable lesson: " + bd("a believable mechanism with a "
         "correct calculation behind it is still not evidence that the "
         "mechanism is the one operating.") + " The backward-Euler damping "
         "arithmetic was right — −2π²/N really does nearly cancel the wake "
         "growth rate — and it was still not why " + it("that") + " wake was "
         "not shedding.")

    section("Checks that passed while the code was broken")
    table([
        ["Check", "Reported", "What was actually happening"],
        ["Level-set mass conservation", mono("1.3e-16") + " drift",
         "The reinitialisation was running at 1.36× its stability limit; the "
         "unstable mode grew 3× every 5 steps " + it("while conserving mass")],
        ["Level-set mass conservation (20 steps)", mono("0.00e+00"),
         "Too short to see the instability. The gate now forces 200 steps and "
         "checks perimeter as well"],
        ["VOF boundedness per step", "Provably bounded",
         "Bounds taken over one level only; 2279 of 2601 nodes drifted "
         "negative over 400 steps"],
        ["Generalised-α amplification", "Correct",
         "It checks the coefficient relations, not the history vector — three "
         "different bugs all gave order 1.18"],
        [mono("--gates") + " aggregate", "Exit 0",
         "Three of eight modules reported 'no gate' and were counted as "
         "neutral"],
    ], widths=[125, 78, None], fontsize=7.6)

    keyresult("The pattern: " + bd("a check that constrains one property can "
              "be structurally blind to a failure in another") + ". Mass "
              "conservation cannot see an oscillation. Per-step boundedness "
              "cannot see accumulation. An amplification identity cannot see "
              "a history term. The fix in each case was to add a check "
              "measuring a " + it("different") + " property — perimeter, "
              "long-run drift, a scalar ODE reproduction.")

    section("Tolerances that failed correct code")
    p("Four hand-picked tolerances rejected correct implementations. The "
      "discipline that replaced them: name the mechanism that sets the floor.")

    table([
        ["Situation", "The mechanism that sets the floor"],
        ["CSV round-trip", "The " + mono("%.10e") + " format — so the "
         "tolerance is 1e-9, and it measures 4.9e-11"],
        ["Finite-difference gradient order", "The linear solve's ~1e-12 "
         "accuracy, giving a noise floor at 4e-8 — " + it("not") + " machine "
         "epsilon"],
        ["Shedding benchmark", "The reference's own level-to-level spread, "
         "1.8%"],
        ["Level-set area", "The smoothing width ε: the correct reference is "
         + mono("πR² + π³ε²/3") + ", not πR²"],
    ], widths=[150, None])

    section("The finite-difference window")
    p("One measurement, read three ways, from the same correct gradient:")
    shell("      eps    max rel err    order\n"
          "  1.0e-01      2.869e-04      --\n"
          "  3.0e-02      2.581e-05     2.00\n"
          "  1.0e-02      2.868e-06     2.00\n"
          "  3.0e-03      2.546e-07     2.01   (noise floor)\n"
          "  1.0e-03      3.781e-08     1.74   (noise floor)\n"
          "  3.0e-04      3.713e-08     0.02   (noise floor)\n"
          "  1.0e-04      1.221e-07    -1.08   (noise floor)")

    keyresult("Averaged across the whole sweep: order " + mono("1.25") + ". "
              "Up to the curve's minimum: " + mono("1.55") + ". A decade "
              "clear of the noise floor: " + bd("2.00") + " — the correct "
              "answer. The branch is now " + bd("selected from the data") +
              ", with the excluded points printed and flagged, rather than "
              "chosen by the person reading the table.")
