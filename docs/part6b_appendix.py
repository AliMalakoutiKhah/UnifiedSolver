# -*- coding: utf-8 -*-
"""
PART VI-B -- APPENDICES

Notation, the data formats, and a glossary.  Placed last because these are
lookup material rather than reading material.
"""

from style import (cite, bd, bullets, chapter, code_ref, eq, h3, it, keyresult, mono,
                   note, numbered, p, part, section, shell, sp, source_excerpt,
                   table, warn)


def build():
    _ch_notation()
    _ch_formats()
    _ch_glossary()
    _ch_closing()


# =============================================================================
def _ch_notation():
    chapter("Notation and Symbols", label="ch:notation")

    p("Symbols are used consistently throughout this manual and, wherever "
      "practical, in the source. Where the code has to use ASCII, the "
      "correspondence is given in the third column.")

    section("Fields and operators")
    table([
        ["Symbol", "Meaning", "In code"],
        ["u, u", "Velocity vector; its components u, v", mono("u_sol, u, v")],
        ["p", "Pressure", mono("p_nodal")],
        ["φ", "A transported scalar: temperature, species, level set",
         mono("phi")],
        ["α", "Volume fraction (VOF); also Brinkman coefficient",
         mono("alpha")],
        ["ρ", "Density", mono("rho")],
        ["μ", "Dynamic viscosity", mono("mu")],
        ["ν", "Kinematic viscosity μ/ρ", mono("nu")],
        ["ν_t", "Eddy (turbulent) viscosity", mono("nu_t")],
        ["σ", "Stress tensor; also a reaction coefficient; also surface "
         "tension", mono("sigma")],
        ["Γ", "Scalar diffusivity", mono("gamma")],
        ["τ", "Stabilisation parameter", mono("tau")],
        ["τ_w", "Wall shear stress", mono("tau_w")],
        ["λ", "Penalty parameter; also an adjoint variable", mono("lam")],
        ["κ", "Curvature; also the von Kármán constant", mono("kappa")],
        ["ω", "Relaxation factor; also specific dissipation rate",
         mono("omega")],
        ["ε", "Interface half-width; also dissipation rate; also an FD step",
         mono("eps")],
        ["k", "Turbulent kinetic energy", mono("k")],
        ["ψ", "log(ω) in the transformed SST equations", mono("psi")],
        ["d", "Distance to the nearest wall", mono("wall_distance, d")],
        ["n", "Outward unit normal", mono("n, nx, ny")],
        ["N_a", "Shape function of node a", mono("N")],
        ["h", "Element size", mono("h, h_target")],
    ], widths=[52, 195, None], fontsize=7.8)

    section("Dimensionless groups")
    table([
        ["Group", "Definition", "What it compares"],
        ["Re", "ρUL/μ", "Inertia to viscous force"],
        ["Pe", "|u|h/(2Γ)", "Advection to diffusion, " + bd("per element")],
        ["Pr", "ν/α", "Momentum to thermal diffusivity"],
        ["Sc", "ν/D", "Momentum to species diffusivity — the same quantity "
         "as Pr under a different name"],
        ["Ri", "gβΔTL/U²", "Buoyancy to inertia"],
        ["Ra", "Gr·Pr", "Buoyancy-driven to diffusive transport"],
        ["Da", "K/L²", "Permeability to domain size (porous)"],
        ["Da", "k_r L/U", "Reaction rate to advection (Damköhler)"],
        ["Ha", "B₀L√(σ/μ)", "Lorentz to viscous force"],
        ["Rm", "μ₀σUL", "Field advection to field diffusion"],
        ["N", "Ha²/Re", "Lorentz to inertial force"],
        ["St", "fD/U", "Shedding frequency, non-dimensionalised"],
        ["U_r", "U/(f_n D)", "Flow speed to structural natural frequency"],
        ["Eo", "ρgD²/σ", "Gravity to surface tension (Eötvös)"],
        ["Ca", "μU/σ", "Viscous to capillary force"],
        ["We", "ρU²D/σ", "Inertia to surface tension"],
        ["Oh", "μ/√(ρσD)", "Viscous to inertial-capillary"],
        ["m*", "m_s/m_f", "Structural to displaced fluid mass"],
        ["y⁺", "y u_τ/ν", "Wall distance in viscous units"],
        ["CFL", "|u|Δt/h", "Distance travelled per step to element size"],
    ], widths=[46, 82, None], fontsize=7.8)

    warn("Two collisions to watch. " + bd("Da") + " is both the Darcy and the "
         "Damköhler number, and they appear in different modules — porous and "
         "reacting-species respectively. " + bd("σ") + " is stress, reaction "
         "coefficient, surface tension and electrical conductivity depending "
         "on context. Both are standard usage; the manual disambiguates by "
         "module rather than inventing new symbols.")


# =============================================================================
def _ch_formats():
    chapter("Data Formats and Export", label="ch:formats")

    p("Three formats, written by " + mono("export.save_all") + " (" +
      code_ref("femlib/export.py:333") + "), each with a different job.")

    table([
        ["Format", "Purpose", "Lossless?"],
        [mono(".npz"), "Archive and restart", bd("Yes")],
        [mono(".csv"), "Point data for plotting or another tool",
         "No — 10 significant figures"],
        [mono(".vtk"), "ParaView and VisIt", "No — nodal fields only"],
    ], widths=[70, 175, None])

    section("The .npz archive")
    p("Keys are prefixed by kind so a reader can discover the contents "
      "without a schema:")
    table([
        ["Key", "Contents"],
        [mono("coords") + ", " + mono("connect"), "Mesh geometry and topology"],
        [mono("element"), "Velocity element name, e.g. " + mono("P2")],
        [mono("n_nodes") + ", " + mono("n_elements"), "Sizes"],
        [mono("solution"), "The raw dof vector, exactly as solved"],
        [mono("field_*"), "Derived nodal fields: u, v, speed, pressure"],
        [mono("set_*"), "Boundary sets as boolean masks"],
        [mono("meta_*"), "Whatever the caller passed, e.g. Re and scheme"],
    ], widths=[125, None])

    keyresult("Boundary sets are saved deliberately. They are " + bd("derived "
              "from the geometry at mesh construction") + " and are not "
              "recoverable from coordinates once a mesh has moved — "
              + mono("MovingMesh") + " does not recompute them, precisely so "
              "that a node does not change its boundary identity mid-run. A "
              "restart that lost them could not be faithful.")

    section("Reading an archive back")
    shell(">>> import numpy as np\n"
          ">>> d = np.load(\"results/run01.npz\")\n"
          ">>> sorted(k for k in d if k.startswith(\"field_\"))\n"
          "['field_pressure', 'field_speed', 'field_u', 'field_v']\n"
          ">>> d[\"meta_Re\"], str(d[\"element\"])\n"
          "(array(100.0), 'P2')\n"
          ">>> d[\"set_noslip\"].sum()      # wall nodes\n"
          "1274")

    section("The VTK node-ordering hazard")
    p("VTK defines its own node order for each cell type. A mismatch produces "
      "a file that loads without complaint, renders without complaint, and "
      "shows scrambled cells.")
    table([
        ["Element", "(vertices, nodes)", "VTK type"],
        ["P1", "(3, 3)", "5 — VTK_TRIANGLE"],
        ["Q1", "(4, 4)", "9 — VTK_QUAD"],
        ["P2", "(3, 6)", "22 — VTK_QUADRATIC_TRIANGLE"],
        ["Q2", "(4, 9)", "28 — VTK_BIQUADRATIC_QUAD"],
        ["P1B", "(3, 4)", "5 — bubble node is interior, dropped"],
    ], widths=[70, 110, None],
       caption="femlib/export.py:60.")

    warn("This project's P2 and Q2 happen to match VTK's order exactly — but "
         "that is a fact about the current elements, not a guarantee. "
         + mono("_check_vtk_ordering") + " (" +
         code_ref("femlib/export.py:69") + ") verifies it from the reference "
         "coordinates at call time and " + bd("raises rather than writing a "
         "corrupt file") + ". A silent corruption here would be discovered "
         "by eye, weeks later, in a figure.")

    section("What is not exported")
    bullets([
        "Element-wise quantities. Everything is projected to nodes first, "
        "because both CSV and VTK point data expect nodal values.",
        "The assembled matrix. It is cheap to rebuild and expensive to store.",
        "Time series. Each step is a separate file; there is no single "
        "multi-block archive yet. This is on the roadmap as part of "
        "checkpoint/restart.",
    ])


# =============================================================================
def _ch_glossary():
    chapter("Glossary", label="ch:glossary")

    p("Terms as this manual uses them. Where a term has a broader meaning in "
      "the literature, the narrower sense intended here is given.")

    table([
        ["Term", "Meaning"],
        [bd("Added mass"), "The fluid a moving body must accelerate with "
         "itself. For a cylinder it equals the displaced mass, which is why "
         "m* = 1 is the loose-coupling stability threshold."],
        [bd("Aitken relaxation"), "A secant-based update of the relaxation "
         "factor in a fixed-point coupling iteration. Converged in 3 "
         "iterations at every mass ratio tested here."],
        [bd("ALE"), "Arbitrary Lagrangian-Eulerian. A frame that moves with "
         "neither the fluid nor the laboratory, used for moving boundaries."],
        [bd("Bubble function"), "An extra basis function that vanishes on the "
         "element boundary, added to make an otherwise unstable pair stable "
         "(the MINI element)."],
        [bd("Consistent mass"), "The full matrix ∫ρN_aN_b, as opposed to its "
         "row-summed (lumped) approximation."],
        [bd("Consistent reaction"), "Computing a boundary force by summing "
         "residual entries at the constrained nodes, rather than integrating "
         "stress along the surface."],
        [bd("FCT"), "Flux-corrected transport. A high-order flux is limited "
         "toward a guaranteed-bounded low-order one, node by node."],
        [bd("GCL"), "Geometric conservation law. On a moving mesh, the rate "
         "of volume change must equal the boundary flux of mesh velocity."],
        [bd("Gate"), "A self-contained verification test with a derived "
         "tolerance, runnable in isolation, that returns PASS or FAIL."],
        [bd("inf-sup / LBB"), "The compatibility condition between velocity "
         "and pressure spaces. Violating it admits spurious pressure modes "
         "while leaving velocity plausible."],
        [bd("Lumping"), "Replacing a mass matrix by its row sums. Cheap and "
         "positivity-friendly; on P2 it produces zero diagonal entries, which "
         "is why FCT here is restricted to P1."],
        [bd("Manufactured solution"), "A chosen exact solution, with the "
         "source term derived to make it exact. Measures the order of "
         "accuracy of the scheme."],
        [bd("Monolithic"), "Solving coupled fields in one system, as opposed "
         "to segregated alternation between them."],
        [bd("Patankar convention"), "Treat sinks implicitly and sources "
         "explicitly, so the sink strengthens the diagonal and cannot drive a "
         "positive quantity negative."],
        [bd("Picard iteration"), "Linearising a nonlinear term by freezing "
         "part of it at the previous iterate. Robust, linearly convergent."],
        [bd("PSPG"), "Pressure-stabilising Petrov-Galerkin. Adds a pressure-"
         "pressure block so equal-order pairs become usable."],
        [bd("PTC"), "Pseudo-transient continuation. Adding a fictitious time "
         "term to a steady solve to improve robustness far from the answer."],
        [bd("Reinitialisation"), "Restoring the level-set field's intended "
         "profile after advection has distorted it."],
        [bd("Richardson extrapolation"), "Estimating the exact answer, and "
         "the observed order, from three successively refined results."],
        [bd("Saddle point"), "A system with a zero (or near-zero) diagonal "
         "block — here the pressure-pressure block, because pressure is a "
         "constraint multiplier, not a diffused quantity."],
        [bd("Schur complement"), "The reduced operator obtained by "
         "eliminating one block of a coupled system."],
        [bd("SUPG"), "Streamline-upwind Petrov-Galerkin. Adds stabilisation "
         "along the streamline direction only, so it does not smear across it."],
        [bd("Taylor-Hood"), "A velocity space one polynomial order above "
         "pressure — P2/P1 or Q2/Q1. inf-sup stable, needs no pressure "
         "stabilisation."],
        [bd("Wall function"), "An analytic log-layer profile imposed instead "
         "of resolving the near-wall region. Requires y⁺ in the log layer, "
         "which conflicts with the wall-resolved meshes other closures need."],
        [bd("y⁺"), "Wall distance in viscous units. Below 5 is wall-resolved; "
         "5 to 30 is the buffer layer and is adequate for nothing; 30 to 300 "
         "is the log layer."],
    ], widths=[95, None], fontsize=7.8)

    sp(8)
    note("The buffer-layer entry is not editorial. " + mono("solver.y_plus") +
         " returns an explicitly empty list of adequate methods for "
         "5 < y⁺ < 30, and " + mono("y_plus_report") + " prints " +
         mono("ADEQUATE FOR NOTHING") + " — because a mesh that lands there "
         "satisfies neither the wall-resolved nor the wall-function "
         "assumption, and no amount of iteration will fix it.")


# =============================================================================
def _ch_closing():
    chapter("Closing: How to Use This Manual", label="ch:closing")

    p("A hundred pages is more than anyone reads in order, so this last "
      "chapter says how the parts are meant to be used, what the manual "
      "deliberately does not contain, and how to keep it true as the solver "
      "changes.")

    section("Four ways in")
    table([
        ["If you want to…", "Read"],
        ["Run something today and check it worked",
         "Chapter 2, then Chapter 38 when something misbehaves"],
        ["Understand the method before trusting a number",
         "Part II in order, then Chapters 11 and 12 — the inf-sup condition "
         "and stabilisation are where most wrong answers come from"],
        ["Modify or extend the code",
         "Chapters 18 and 19 (the walkthroughs), then the chapter for the "
         "module you are touching, then Chapter 27 on what will count as "
         "evidence that your change is right"],
        ["Judge whether a result is quotable",
         "Part V. Every benchmark chapter ends with what is " + it("not") +
         " claimed, and that section is the one that matters"],
    ], widths=[150, None])

    section("What this manual is not")
    bullets([
        bd("Not a CFD textbook.") + " Part II is a working summary sufficient "
        "to follow the implementation, not a substitute for the works listed "
        "in Part VII. Where a derivation is compressed, the citation is there "
        "so the full treatment can be found.",
        bd("Not a validation report.") + " Almost everything here is "
        + it("verification") + " — evidence that the equations are solved "
        "correctly. Whether they are the right equations for a given physical "
        "problem is a separate question, and for the 2-D turbulence cases the "
        "manual says plainly that they are not.",
        bd("Not a record of intentions.") + " Chapter 39 separates what is "
        "implemented from what is merely named in an enumeration. If a feature "
        "appears in a configuration option but not in a chapter, assume it is "
        "refused by the oracle rather than quietly available.",
    ])

    section("Keeping it true")
    p("The manual is generated, and three of its guarantees are mechanical "
      "rather than editorial. This is what stops it decaying into a document "
      "that describes a solver that no longer exists.")

    table([
        ["Guarantee", "Mechanism"],
        ["Code listings match the source",
         mono("source_excerpt()") + " reads the named lines out of the real "
         "file at build time. If the file changes, the listing changes; if it "
         "is gone, the build fails loudly"],
        ["Citations resolve",
         mono("cite()") + " looks every key up in " +
         code_ref("femlib/references.py") + " and raises on an unknown one. "
         "Both reference lists in Part VII are generated from the same "
         "module, "
         "so prose and bibliography cannot disagree"],
        ["Cross-references resolve",
         "The build re-opens the finished PDF and checks that chapter "
         "numbering has no gaps and every “Chapter N” reference points at a "
         "chapter that exists"],
    ], widths=[135, None])

    keyresult("Each of those three checks was added " + it("after") + " the "
              "corresponding failure occurred in this document: a bibliography "
              "hand-copied to a quarter of its length, three citation keys "
              "that resolved to nothing, and thirty-three cross-references "
              "left pointing at the wrong chapters after the numbering "
              "changed. The checks are not precautions; they are scars.")

    section("Rebuilding")
    shell("python docs/build_manual.py\n"
          "\n"
          "  Part I -- Orientation ... 120 flowables\n"
          "  ...\n"
          "  typesetting (two passes) ...\n"
          "  WROTE  UnifiedSolver_Manual.pdf\n"
          "  postcheck: 44 chapters, no gaps, 16 cross-references, all resolve")

    p("Chapters live in " + mono("docs/part*.py") + " and append to a shared "
      "story; " + mono("docs/style.py") + " owns everything about how the page "
      "looks. To add a chapter, write a function, call it from that part's " +
      mono("build()") + ", and rebuild — numbering, the table of contents and "
      "the postcheck all follow automatically.")

    sp(14)
    note(bd("Colophon.") + " Set in DejaVu Serif and DejaVu Sans, with "
         "equations typeset by matplotlib's mathtext in Computer Modern and "
         "the page laid out by ReportLab Platypus. No LaTeX installation is "
         "involved. The manual is written and generated by the same person "
         "who wrote the solver, which is both its strength and the reason "
         "Part V takes such care to distinguish what was measured from what "
         "was hoped for." + "<br/><br/>" +
         it("Generated from the source tree, August 2026."))
