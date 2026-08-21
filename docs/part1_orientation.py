# -*- coding: utf-8 -*-
"""
PART I -- ORIENTATION

Four chapters that place the reader.  What the solver is, how to run it, how the
code is laid out, and the two design ideas that explain why it looks the way it
does.  A reader who stops after Part I should be able to run a benchmark and
read the output critically.
"""

from style import (cite, bd, bullets, chapter, code_ref, eq, h3, it, keyresult, mono,
                   note, p, part, section, shell, sp, source_excerpt, table,
                   warn)


def build():
    part("Orientation",
         "This part answers four questions before any mathematics: what problem "
         "the solver solves, how to make it run, where the code lives, and why "
         "it is organised around a validity checker and a wall of verification "
         "gates rather than around a solve loop. Read it once, in order.")

    _ch_what_it_is()
    _ch_quick_start()
    _ch_architecture()
    _ch_two_ideas()


# =============================================================================
def _ch_what_it_is():
    chapter("What This Solver Is, and What It Is Not", label="ch:what")

    p("UnifiedSolver is a finite element solver for two-dimensional viscous "
      "flow, written in Python on top of NumPy and SciPy. It computes steady "
      "and unsteady incompressible flow, and around that core it carries a "
      "set of physics modules: turbulence closures, two interface-tracking "
      "methods for multiphase flow, scalar transport, fluid-structure "
      "interaction, porous media, magnetohydrodynamics, a compressible Euler "
      "core, and a discrete adjoint for sensitivity analysis.")

    p("It is roughly 21,000 lines across 28 modules, and it depends on no "
      "external finite element or CFD library. Every element, every "
      "quadrature rule, every sparse assembly and every solver loop is in "
      "the tree and can be read.")

    section("The distinguishing idea: the method is the object of study")
    p("Most CFD codes pick one discretisation and hide it. This one exposes "
      "several and puts the choice in the user's hands: five element "
      "families, four working velocity-pressure formulations, three time "
      "integrators, two nonlinear strategies, four turbulence closures and "
      "two interface methods. The point is not to have more options. The "
      "point is that the " + it("differences between them") + " are the "
      "subject. Chapter 11 will show a formulation that converges beautifully "
      "in velocity while its pressure error stalls at " + mono("14.4") +
      " under mesh refinement, and Chapter 14 will show a time integrator "
      "whose numerical damping cancels a physical instability almost exactly, "
      "producing a steady answer to an unsteady problem with no warning "
      "anywhere. Neither is visible if you only ever run one method.")

    note("Because a solver with many options has many " + it("invalid") +
         " combinations, the option space is guarded. A configuration is "
         "checked against 30 rules before a mesh is built, and an "
         "inadmissible one is refused with a stated reason. That checker is "
         "described in Chapter 17; it is the single most unusual thing about "
         "this codebase.")

    section("What it does not do")
    p("Stated plainly, so nothing here is oversold.")
    bullets([
        bd("It is two-dimensional.") + " Not as a temporary limitation but "
        "throughout. For laminar flow that is a legitimate idealisation. For "
        "turbulence it is a category error, because the energy cascade "
        "reverses in two dimensions, and Chapter 21 treats that as the "
        "central caveat of the whole turbulence chapter rather than a "
        "footnote.",
        bd("It is not fast.") + " Assembly is vectorised over elements with "
        + mono("einsum") + ", which is enough to make hundred-thousand-DOF "
        "problems practical, but the default linear solver is a direct "
        "sparse LU. A shedding run takes minutes to hours.",
        bd("It is not parallel.") + " No MPI, no threading beyond what NumPy "
        "does internally.",
        bd("It has no graphical interface.") + " Results are written as "
        + mono(".npz") + ", CSV and legacy ASCII VTK for ParaView.",
        bd("Several advertised options are not implemented.") + " The "
        "configuration enumerations name more choices than the solver "
        "supports — Crank-Nicolson, GLS, VMS, projection, dynamic "
        "Smagorinsky, DDES. Chapter 17 explains why the oracle " +
        it("refuses") + " these rather than letting them fall through to a "
        "different method silently, and Chapter 39 lists them honestly as "
        "declared-but-absent.",
    ])

    section("Who this manual is for")
    p("It is written to be read by someone who has never seen this code. "
      "Part II builds the mathematics from the conservation laws, assuming "
      "only vector calculus and linear algebra — if you know what a "
      "divergence is and what solving " + mono("Ax = b") + " means, you have "
      "enough. Part III is the numerics. Part IV takes each physics module "
      "in turn. Part V is the evidence: what has been verified, against what, "
      "and to what tolerance. Part VI is the command and API reference you "
      "will actually keep open while working.")

    p("Throughout, source locations appear as " +
      code_ref("femlib/fem/solver.py:412") + ". Those line numbers are real and "
      "were taken from the files at build time, so you can open the file at "
      "that line. Longer listings are excerpted directly from the source by "
      "the build script rather than copied by hand, for the same reason.")

    warn(bd("A note on the tone of Part V.") + " The verification chapters "
         "record failures as prominently as passes, including several cases "
         "where a wrong implementation produced smooth, plausible, "
         "publishable-looking output. That is deliberate. In CFD the "
         "dangerous errors are not the ones that crash.")


# =============================================================================
def _ch_quick_start():
    chapter("Running It: A Guided First Session", label="ch:quickstart")

    p("This chapter assumes nothing is installed and nothing is known. By the "
      "end of it you will have verified the installation and reproduced a "
      "published benchmark result.")

    section("Requirements and layout")
    p("Python 3.8 or newer, with three packages: " + mono("numpy") + ", " +
      mono("scipy") + ", " + mono("matplotlib") + ". Building this manual "
      "additionally needs " + mono("reportlab") + ". There is nothing to "
      "compile and nothing to configure.")

    shell("pip install numpy scipy matplotlib\n"
          "cd \"…/FEM Solver/UnifiedSolver\"\n"
          "python run.py list",
          "Everything is run from the UnifiedSolver directory.")

    section("The user interface: run.py")
    p(mono("run.py") + " is the front door. It does not solve anything "
      "itself; it dispatches to the driver or module that owns each case, "
      "which is why a benchmark's reference values live in exactly one place. "
      "Run it with no arguments for an interactive prompt, or give it a "
      "command.")

    table([
        ["Command", "What it does"],
        [mono("python run.py"), "Interactive menu"],
        [mono("python run.py list"),
         "Catalogue of every benchmark and gate"],
        [mono("python run.py gates"),
         "Run all 17 verification gates, print a PASS/FAIL table"],
        [mono("python run.py gates --fast"),
         "The same, skipping the gates measured slow"],
        [mono("python run.py check &lt;name&gt;"),
         "One gate, with its full verbose output"],
        [mono("python run.py bench &lt;name&gt;"),
         "One benchmark; extra flags pass through to the driver"],
        [mono("python run.py validate …"),
         "Check a configuration against the oracle without running it"],
        [mono("python run.py explain &lt;topic&gt;"),
         "Show which oracle rules apply to a topic, and why"],
    ], widths=[190, None], caption="The run.py command set. Exit code 0 means "
       "everything run passed, 1 means something failed, 2 is a usage error.")

    section("Step 1 — is the installation sound?")
    p("Run the gates. Each module in this project carries its own "
      "verification against properties it must satisfy identically — element "
      "partition of unity, exact quadrature of monomials, discrete "
      "conservation, an analytic solution. The suite takes a few minutes, "
      "most of it in the VOF rotation test.")

    shell("$ python run.py gates --fast\n"
          "==============================================================\n"
          "  VERIFICATION GATES  (fast only -- 16 of 17)\n"
          "==============================================================\n"
          "    PASS   references        0.0 s   bibliography integrity\n"
          "    PASS   config            0.0 s   validity oracle\n"
          "    PASS   elements          0.1 s   partition of unity, quadrature\n"
          "    PASS   assembly          0.4 s   assembly kernel identities\n"
          "    PASS   mesh              9.1 s   domain area exact\n"
          "    PASS   export            0.2 s   npz/VTK round-trip\n"
          "    PASS   porous            0.0 s   Darcy-Brinkman-Forchheimer\n"
          "    PASS   mhd               0.0 s   Lorentz force vs closed form\n"
          "    PASS   adjoint           0.5 s   gradient vs finite differences\n"
          "    PASS   levelset         33.0 s   reinitialisation, transport\n"
          "    PASS   vof             200.0 s   conservation, Zalesak rotation\n"
          "    PASS   les               0.0 s   Galilean invariance\n"
          "    PASS   rans              0.0 s   Spalart-Allmaras constants\n"
          "    PASS   twoeq             0.0 s   k-epsilon and SST constants\n"
          "    PASS   compressible      0.3 s   incompressible limit\n"
          "    PASS   shocktube        25.1 s   exact Riemann solver\n"
          "==============================================================\n"
          "  16 of 16 gates passed",
          "Actual output. A gate that raises is reported ERROR and counts as "
          "a failure — silence is never a pass.")

    p("If a gate fails, run it alone with " + mono("python run.py check "
      "&lt;name&gt;") + " to see the full diagnostic. Each gate prints the "
      "quantity it measured, the value it required and the tolerance.")

    section("Step 2 — reproduce a published benchmark")
    p("The cylinder benchmark of Schäfer and Turek is the primary case. A "
      "cylinder " + cite("SchaferTurek96") + " of diameter " + mono("D = 0.1") + " sits in a channel of "
      "height " + mono("0.41") + ", slightly off-centre so the symmetry is "
      "broken; at " + mono("Re = 20") + " the flow is steady and the "
      "published drag coefficient, pressure drop and lift coefficient are "
      "known to four digits.")

    shell("$ python run.py bench cylinder\n"
          "  BENCHMARK: cylinder\n"
          "  reference: Schafer & Turek (1996)   expected: ~1-2 min (steady)\n"
          "  …\n"
          "  cylinder: PASSED (14 s)")

    p("For the fully converged result quoted throughout this manual, ask for "
      "the quadratic element pair and a finer mesh:")

    shell("python run.py bench cylinder --element P2 --formulation mixed --h 0.010")

    keyresult(bd("What that run produces.") + " Drag coefficient " +
              mono("C_D = 5.5802") + " against a reference band of " +
              mono("5.5700–5.5900") + ", and pressure drop " +
              mono("Δp = 0.1174") + " against " + mono("0.1172–0.1176") +
              " — both inside the band. Two independent force calculations, "
              "a variational reaction and a surface-traction integral, agree "
              "to 0.07%. Chapter 29 gives the full table and the seven bugs "
              "that had to be found first.")

    section("Step 3 — ask the solver what is allowed")
    p("Before running an unfamiliar configuration, ask. The oracle answers in "
      "a second, where a solve would take minutes and might produce a "
      "plausible wrong number.")

    shell("$ python run.py validate --turbulence smagorinsky --time-scheme steady\n"
          "  1 ERROR(S) -- configuration rejected:\n"
          "  [ERROR  ] (les/steady) turbulence model 'smagorinsky' is\n"
          "  scale-resolving: it represents the large eddies EXPLICITLY in\n"
          "  time and models only the subgrid scales. A steady solve has no\n"
          "  time-dependent content for it to resolve, so the combination is\n"
          "  not an approximation but a contradiction. Select a transient\n"
          "  scheme (BDF2 or GENERALIZED_ALPHA), or use a RANS closure.\n"
          "            Reference: Sagaut, P. (2006). Large Eddy Simulation…",
          "Every rejection carries a reason and a citation. Exit code 1.")

    p("The companion command browses the rule set by keyword, which makes the "
      "oracle usable as documentation rather than only as an obstacle:")

    shell("python run.py explain inf-sup\n"
          "python run.py explain added-mass\n"
          "python run.py explain shedding")

    section("Step 4 — the rest of the benchmarks")
    p("In rough order of cost. The last is long enough to plan around.")

    table([
        ["Command", "Case", "Cost"],
        [mono("run.py bench shocktube"), "Sod shock tube, exact Riemann "
         "comparison", "~25 s"],
        [mono("run.py bench bubble --laplace"),
         "Static bubble, Laplace pressure jump", "~30 s"],
        [mono("run.py bench cylinder --study"),
         "Mesh-independence study with Richardson extrapolation", "minutes"],
        [mono("run.py bench channel --model all"),
         "Turbulent channel log law " + cite("MoserKimMansour99") + ", every closure", "minutes"],
        [mono("run.py bench mms"),
         "Manufactured solutions, measured convergence orders", "minutes"],
        [mono("run.py bench bubble"),
         "Hysing rising bubble to T = 3", "~40 min"],
        [mono("run.py bench shedding"),
         "Unsteady vortex shedding, Strouhal number", "~50 min"],
    ], widths=[215, None, 60],
       caption="The benchmark suite. Each owns its own reference values.")

    note("Two of these — " + mono("shocktube") + " and " + mono("mms") +
         " — run inside the " + mono("run.py") + " process rather than as a "
         "subprocess. Their entry points print results but never set an exit "
         "code, so a subprocess would report success for a failed gate. The "
         "dispatcher reads their return value instead.")


# =============================================================================
def _ch_architecture():
    chapter("How the Code Is Organised", label="ch:arch")

    p("Twenty-eight modules in four groups. The organising principle is that "
      "there is one kernel and many registered modules, replacing the "
      "clone-per-variant pattern of the earlier solvers in this project — "
      "roughly 67,000 lines across some twenty near-duplicate files, each a "
      "full copy of the solver with one physics module added.")

    section("The tree")
    shell("UnifiedSolver/\n"
          "├── run.py                  the user interface (Chapter 2)\n"
          "├── run_cylinder.py         Schafer-Turek driver\n"
          "├── run_channel.py          turbulent channel driver\n"
          "├── run_bubble.py           Hysing rising-bubble driver\n"
          "├── femlib/\n"
          "│   ├── config.py           RunConfig + the 30-rule validity oracle\n"
          "│   ├── elements.py         shape functions, quadrature, Jacobians\n"
          "│   ├── mesh.py             geometry, generation, grading, studies\n"
          "│   ├── assembly.py         element matrices, sparse scatter, BCs\n"
          "│   ├── solver.py           formulations, Picard/Newton, time, forces\n"
          "│   ├── export.py           npz / CSV / VTK output\n"
          "│   ├── references.py       92-entry annotated bibliography\n"
          "│   ├── cli.py              configuration front end\n"
          "│   ├── physics/\n"
          "│   │   ├── scalar.py       advection-diffusion-reaction core\n"
          "│   │   ├── levelset.py     conservative level set (Olsson-Kreiss)\n"
          "│   │   ├── vof.py          algebraic VOF with FEM-FCT\n"
          "│   │   ├── fsi.py          structure, ALE, partitioned coupling, VIV\n"
          "│   │   ├── porous.py       Darcy-Brinkman-Forchheimer\n"
          "│   │   ├── mhd.py          quasi-static magnetohydrodynamics\n"
          "│   │   ├── adjoint.py      discrete adjoint sensitivity\n"
          "│   │   └── euler.py        compressible Euler core\n"
          "│   ├── turbulence/\n"
          "│   │   ├── rans.py         mixing length, Spalart-Allmaras\n"
          "│   │   ├── twoeq.py        k-epsilon, k-omega SST\n"
          "│   │   └── les.py          Smagorinsky, WALE, Vreman\n"
          "│   └── verification/\n"
          "│       ├── mms.py          manufactured solutions\n"
          "│       ├── channel.py      log-law closure gates\n"
          "│       ├── shedding.py     unsteady 2D-2 benchmark\n"
          "│       ├── shocktube.py    Sod\n"
          "│       └── compressible.py artificial-compressibility gates\n"
          "└── docs/                   this manual's source")

    section("The dependency direction")
    p("Dependencies flow one way, which is what keeps the kernel free of "
      "physics-specific special cases.")

    shell("  config  ──────────────►  everything (enums, RunConfig, oracle)\n"
          "  references  ──────────►  everything (citation keys)\n"
          "         elements  ─────►  mesh  ─────►  assembly  ─────►  solver\n"
          "                                                            │\n"
          "                            physics/*, turbulence/*  ◄──────┘\n"
          "                                        │\n"
          "                            verification/*  ◄───────────────┘")

    p("The one deliberate reuse worth noting early: " +
      code_ref("femlib/physics/scalar.py") + " implements a single "
      "advection-diffusion-reaction assembler, and the turbulence closures, "
      "the level-set transport and the VOF transport are all instantiations "
      "of it rather than separate solvers. When Chapter 21 says the "
      "Spalart-Allmaras equation is assembled by the scalar kernel, that is "
      "literal.")

    section("Every module is independently runnable")
    p("Each module carries its own gate and can be executed directly. This is "
      "how you check one subsystem without running a benchmark.")

    shell("python -m femlib.references          # the bibliography, 92 entries\n"
          "python -m femlib.config              # oracle demo, incl. deliberate errors\n"
          "python -m femlib.elements            # element + quadrature verification\n"
          "python -m femlib.mesh                # mesh self-test + convergence study\n"
          "python -m femlib.physics.fsi         # FSI gates 1-3 + a falsification test\n"
          "python -m femlib.physics.porous      # Darcy-Brinkman-Forchheimer\n"
          "python -m femlib.physics.mhd         # Lorentz braking vs Hartmann flow\n"
          "python -m femlib.physics.adjoint     # gradient vs finite differences\n"
          "python -m femlib.verification.mms    # convergence study\n"
          "python -m femlib.verification.shedding   # 2D-2 (slow: ~50 min)")

    note("These are the same entry points " + mono("run.py") + " dispatches "
         "to. The interface adds a uniform PASS/FAIL contract on top — the "
         "modules themselves return three different things (a dict with a "
         "verdict key, a plain boolean, an exit code), and the dispatcher "
         "normalises them.")


# =============================================================================
def _ch_two_ideas():
    chapter("The Two Ideas the Architecture Rests On", label="ch:ideas")

    p("Two decisions shape everything else. Neither is common, and both cost "
      "real effort, so this chapter argues for them before Part II starts "
      "using them.")

    section("Idea one: the validity oracle")
    p("Multiplying out the options gives roughly 9,000 configurations. Most "
      "are not merely inaccurate — they are mathematically inadmissible. "
      "Penalty with a Taylor-Hood element pair asks a method that eliminates "
      "pressure to use an element designed to interpolate it. Steady large "
      "eddy simulation asks a model that resolves time-dependent eddies to "
      "run without time. A structured quadrilateral mesh cannot conform to a "
      "circular cylinder.")

    p("The oracle encodes 30 such rules in " + code_ref("femlib/config.py") +
      ". Each carries a severity, a reason written for a learner, and a "
      "citation. Errors are refused; warnings run but are recorded. That "
      "distinction is deliberate: refusing a warned case would be "
      "paternalistic, running an errored case would be dishonest.")

    table([
        ["Requested configuration", "Verdict"],
        ["penalty + Taylor-Hood", bd("rejected") + " — penalty eliminates "
         "pressure; Taylor-Hood exists to interpolate it"],
        ["unstabilised mixed Q1/Q1", bd("rejected") + " — inf-sup violation; "
         "chequerboard pressure modes"],
        ["steady LES", bd("rejected") + " — a steady scale-resolving model is "
         "a contradiction, not an approximation"],
        ["penalty on P1 triangles", bd("rejected") + " — volumetric locking; "
         "measured L2 order −0.27, the error " + it("grows") + " under "
         "refinement"],
        ["loose FSI coupling at m* &lt; 1", bd("rejected") + " — "
         "unconditionally unstable; no time step rescues it"],
        ["MHD at Rm &gt; 1", bd("rejected") + " — the quasi-static model "
         "treats B as imposed"],
        ["an unimplemented time scheme", bd("rejected") + " — the enum "
         "documents five, the solver implements four"],
        ["any LES in two dimensions", bd("warned") + " — the cascade "
         "reverses; output is a numerics demonstration, not turbulence"],
        ["turbulence model at Re &lt; 1000", bd("warned") + " — adds eddy "
         "viscosity to a flow that has none"],
        ["backward Euler for a limit cycle", bd("warned") + " — its damping "
         "can cancel the physical instability outright"],
        ["cylinder at Re ≥ 47 with h &gt; 0.03", bd("warned") + " — too "
         "coarse to sustain shedding; reports a silent null result"],
    ], widths=[175, None],
       caption="A sample of the rule set. Chapter 17 gives all 30.")

    p("The Phase-6 rules go further: each " + bd("encodes a measurement") +
      " and quotes it in the message — the m* = 1 added-mass threshold, "
      "backward Euler's −2π²/N damping per period, the h = 0.03 shedding "
      "floor. A rule that cannot cite a measurement or a theorem is a "
      "preference, and preferences that refuse configurations are just "
      "obstacles.")

    h3("The rule that matters most")
    warn(bd("Two-dimensional LES.") + " Three-dimensional turbulence cascades "
         "energy from large scales to small. Two-dimensional turbulence has "
         "an " + it("inverse") + " cascade — energy to large scales, "
         "enstrophy to small " + cite("Kraichnan67") + ". Every subgrid-scale model "
         "assumes the forward cascade, so a 2-D LES applies a model against "
         "its own premise. It will converge, and it will produce beautiful "
         "pictures. Those pictures are a numerics demonstration, not a "
         "turbulence prediction. The solver says so at run time rather than "
         "leaving it to a footnote — because this is the failure mode that is "
         "completely invisible in the output.")

    section("Idea two: verification before physics")
    p("Every physics extension and both turbulence models in the "
      + it("earlier") + " solvers in this project carry zero quantitative "
      "verification. Building the verification infrastructure first is what "
      "stops this becoming 25,000 more unverified lines.")

    p("Each module verifies itself against properties it must satisfy " +
      it("identically") + ", so a failure is unambiguous rather than a matter "
      "of judgement. Not 'the plot looks right' but 'the discrete area equals "
      "the analytic area to 1e-8, or this is a bug'.")

    table([
        ["Module", "Property that must hold exactly"],
        ["elements", "Partition of unity, cardinality, gradient partition, "
         "linear reproduction; quadrature against the closed-form Dirichlet "
         "integral " + mono("i! j! / (i+j+2)!")],
        ["mesh", "Total element area equals the analytic domain area, for "
         "every geometry × mesh type × element combination"],
        ["assembly", "Row sums of the stiffness matrix vanish; convection is "
         "skew-symmetric in skew form; penalty element rank ≤ 2"],
        ["porous", "Darcy assembly and Forchheimer scaling against the closed "
         "form — exact to " + mono("0.0e+00")],
        ["mhd", "Lorentz force against the analytic expression; flow along B "
         "feels no force"],
        ["adjoint", "Discrete gradient against central differences, at the "
         "correct order"],
        ["level set", "Enclosed area and curvature of a known circle; mass "
         "conservation under reinitialisation and advection"],
        ["VOF", "Row sums of the transport operator vanish; the FCT solution "
         "stays inside [0,1] by limiting, not clipping"],
    ], widths=[95, None], caption="What each gate actually checks.")

    keyresult(bd("The area check has earned its place.") + " It caught three "
              "real bugs during development: a backward-step hole placed "
              "entirely outside the domain, triangles spanning a block's "
              "corners, and an inverted tolerance sign that admitted mesh "
              "nodes 0.35h " + it("inside") + " the obstacle. None of the "
              "three would have been visible in a contour plot.")

    section("The lesson that cost the most time")
    p("Recorded here because it recurs throughout Part V. During the advanced "
      "physics phase, four separate 'physics failures' turned out to be "
      "test-harness or reference errors:")

    bullets([
        "A non-shedding wake was blamed in turn on backward-Euler damping, "
        "SUPG diffusion, and mesh resolution — each with " + it("correct") +
        " supporting arithmetic, all three wrong. The cause was an unseeded, "
        "too-short run.",
        "A vortex-induced-vibration sweep was centred on the textbook lock-in "
        "band when channel blockage had moved it from U_r ≈ 5–6 down to 3.6.",
        "A 1.26% drag 'error' was a convention mismatch: peak versus period "
        "mean. Corrected, it was 0.17%.",
        "Reference values entered from memory — two of three wrong, which "
        "moved a reported deficit by a full percentage point.",
    ])

    warn("None of these errored. Each produced a plausible number. " +
         bd("A believable mechanism with correct calculation behind it is "
            "still not evidence that the mechanism is the one operating") +
         ", and a gate is only as good as its reference data.")

    p("This is why Part V quotes tolerances, states what was " + it("not") +
      " claimed, and reports non-monotonic convergence sequences as "
      "non-monotonic rather than pushing them through Richardson "
      "extrapolation to produce a number that looks like an order of "
      "accuracy and is not one.")

