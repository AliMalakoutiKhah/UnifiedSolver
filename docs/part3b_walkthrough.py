# -*- coding: utf-8 -*-
"""
PART III-B -- CODE WALKTHROUGH

One steady solve, traced from the command line to the drag coefficient,
through the real source.  Placed after the numerics chapters so that every
line encountered has already been explained in theory.
"""

from style import (cite, bd, bullets, chapter, code_ref, eq, h3, it, keyresult, mono,
                   note, numbered, p, part, section, shell, sp, source_excerpt,
                   table, warn)


def build():
    _ch_walkthrough()
    _ch_walkthrough_transient()


# =============================================================================
def _ch_walkthrough():
    chapter("Code Walkthrough: One Steady Solve", label="ch:walk")

    p("This chapter follows a single command from the shell prompt to a "
      "printed drag coefficient, through the actual source. Every mechanism "
      "here has been explained in Chapters 10 to 17; the purpose now is to see "
      "where each one physically lives.")

    shell("python run.py bench cylinder --element P2 --formulation mixed --h 0.010")

    section("Step 0 — dispatch")
    p(mono("run.py") + " resolves the name " + mono("cylinder") + " in its "
      "benchmark registry, prints the reference and expected cost, flushes "
      "its own buffered output, and hands the terminal to a subprocess "
      "running " + mono("run_cylinder.py") + " with the remaining flags. It "
      "does not solve anything and it does not own a single reference value.")

    section("Step 1 — configuration and the oracle")
    p("The driver builds a " + mono("RunConfig") + " and validates it before "
      "anything expensive happens. This ordering is the whole point of the "
      "oracle: a rejection here costs a second, whereas the same rejection "
      "discovered after meshing and twenty Picard iterations costs minutes "
      "and may not announce itself at all.")

    shell("cfg = RunConfig(formulation=Formulation.MIXED,\n"
          "                element=ElementPair.P2_P1,\n"
          "                mesh_type=MeshType.UNSTRUCTURED_TRI,\n"
          "                geometry=Geometry.CYLINDER_CHANNEL,\n"
          "                reynolds=20.0, mesh_size=0.010)\n"
          "validate(cfg)          # raises ConfigurationError on any error")

    p("For this configuration the oracle returns one warning — "
      + mono("redundant-stabilisation") + ", because SUPG/PSPG is not needed "
      "with an inf-sup-stable pair — and no errors. The run proceeds and the "
      "warning is recorded.")

    section("Step 2 — mesh")
    p(mono("meshmod.generate") + " dispatches on mesh type, builds the "
      "unstructured triangulation with a size function that clusters cells "
      "near the cylinder, then elevates to P2 " + cite("Shewchuk02") +
      " and projects the new mid-side "
      "nodes onto the true arc. The returned " + mono("Mesh") + " carries "
      "coordinates, connectivity, the element type and the boundary sets.")

    shell(">>> m = meshmod.generate(Geometry.CYLINDER_CHANNEL,\n"
          "...                      MeshType.UNSTRUCTURED_TRI, \"P2\",\n"
          "...                      h_target=0.010)\n"
          ">>> m.n_nodes, m.n_elements\n"
          "(24732, 12193)\n"
          ">>> sorted(m.sets)\n"
          "['hole', 'inlet', 'noslip', 'outlet', 'wall_bottom', 'wall_top']")

    note("The boundary sets are computed once, at construction, by "
         + mono("geom.classify_boundary") + ". The corner convention is that "
         + bd("no-slip wins") + ": a node belonging to both the inlet and the "
         "top wall is a wall node. Getting that backwards puts a nonzero "
         "velocity at a wall corner and quietly changes the drag.")

    section("Step 3 — degree-of-freedom maps")
    p("With the mesh fixed, " + mono("AssemblyMaps") + " precomputes every "
      "index the assembly will need — the velocity rows for each element "
      "node, the pressure rows, and the COO triplet arrays. This is done once "
      "and reused for every one of the fifteen Picard iterations.")

    shell("vel_name, p_name = el.elements_for(ElementPair.P2_P1)\n"
          "maps = asm.AssemblyMaps(m, pressure_element=el.ELEMENTS[p_name],\n"
          "                        formulation=Formulation.MIXED)")

    p("For P2/P1 the pressure connectivity is the first three columns of the "
      "element connectivity — the vertices — while velocity uses all six "
      "nodes. That single line is the Taylor-Hood pairing.")

    section("Step 4 — inside one Picard iteration")
    p("The nonlinear loop is " + mono("picard_solve") + " at " +
      code_ref("femlib/fem/solver.py:302") + ". Each pass does five things.")

    numbered([
        bd("Assemble") + " the operator about the current velocity, in "
        + mono("assemble_full") + ".",
        bd("Add the pseudo-transient term") + " to the velocity block only.",
        bd("Apply boundary conditions") + " by elimination.",
        bd("Solve") + " the linear system.",
        bd("Relax, measure, adapt") + " — under-relax the update, measure the "
        "increment and the residual, and adjust ω and the pseudo-step.",
    ])

    h3("4a. The formulation becomes a matrix")
    source_excerpt("femlib/fem/solver.py", 232, 242,
                   caption="assemble_full dispatch, femlib/fem/solver.py:187. "
                           "MIXED and SUPG_PSPG share the pressure coupling; "
                           "only the pp block differs.")

    p("Note that " + mono("vp") + " is literally the transpose of " +
      mono("pv") + ". That is not an optimisation — it is the discrete "
      "statement that the pressure gradient and the velocity divergence are "
      "adjoint operators, which is what makes the saddle-point matrix "
      "symmetric.")

    h3("4b. Pseudo-transient continuation")
    source_excerpt("femlib/fem/solver.py", 358, 369,
                   caption="femlib/fem/solver.py:355. The mass term goes on the "
                           "velocity block only.")

    keyresult("The comment above those lines states the reason: the "
              "continuity equation has " + bd("no time derivative") + " in an "
              "incompressible formulation, so adding mass to the pressure "
              "block would be adding a term that does not exist. This is the "
              "same zero block that Chapter 11 was about, showing up as a "
              "practical constraint on where a stabilising term may be put.")

    h3("4c. Scatter")
    source_excerpt("femlib/fem/assembly.py", 252, 261,
                   caption="AssemblyMaps.scatter, femlib/fem/assembly.py:235.")

    p("Every element block is concatenated into one long triplet list and "
      "converted once. The duplicate entries — the same global row and column "
      "arriving from several elements — are " + bd("summed by the "
      "conversion") + ". That summation is the finite element superposition.")

    h3("4d. Solve and relax")
    source_excerpt("femlib/fem/solver.py", 370, 379,
                   caption="femlib/fem/solver.py:370. The increment is measured "
                           "on the ACCEPTED, under-relaxed step.")

    p("Measuring the increment on the relaxed step matters: measuring the raw "
      "Newton-like step instead would report a large increment even when the "
      "iteration is deliberately taking a small one, and the convergence test "
      "would never fire.")

    section("Step 5 — pressure, forces, coefficients")
    p("After convergence, pressure is extracted from the solution vector, "
      "with P2 mid-side values interpolated. Forces are then computed " +
      bd("twice") + ":")

    shell("p_nodal = solver.recover_pressure(m, maps, u, mu,\n"
          "                                  Formulation.MIXED)\n"
          "F_reac  = solver.body_force_reaction(m, maps, u, mu,\n"
          "                                     Formulation.MIXED,\n"
          "                                     body_set=\"hole\")\n"
          "F_trac  = solver.body_force_traction(m, maps, u, p_nodal, mu,\n"
          "                                     body_set=\"hole\")\n"
          "cd, cl  = solver.force_coefficients(F_reac[\"Fx\"], F_reac[\"Fy\"],\n"
          "                                    rho=1.0, u_ref=0.2, l_ref=0.1)")

    keyresult("The two methods share no code beyond the mesh and the "
              "solution: one sums residual entries at the body nodes, the "
              "other integrates stress along the surface with its own "
              "quadrature. They agree to " + bd("0.07%") + ". That agreement "
              "is the evidence; either number alone would be an assertion.")

    section("The whole chain")
    shell("run.py bench cylinder\n"
          "  └─ run_cylinder.py main()\n"
          "       ├─ RunConfig(...)  →  config.validate()      ← oracle\n"
          "       ├─ mesh.generate()                            ← Ch. 6\n"
          "       │    ├─ unstructured_tri_mesh()  size fn, Lloyd, Delaunay\n"
          "       │    └─ elevate_to_p2()          mid-side → arc\n"
          "       ├─ assembly.AssemblyMaps()                    ← Ch. 7\n"
          "       ├─ assembly.velocity_bcs()       no-slip wins at corners\n"
          "       ├─ solver.picard_solve()                      ← Ch. 10\n"
          "       │    └─ per iteration:\n"
          "       │         ├─ solver.assemble_full()           ← Ch. 8\n"
          "       │         │    ├─ assembly.viscous_matrix()\n"
          "       │         │    ├─ assembly.convection_matrix()\n"
          "       │         │    ├─ assembly.gradient_matrix()\n"
          "       │         │    └─ maps.scatter()   COO→CSR sums duplicates\n"
          "       │         ├─ DirichletBC.apply()   D @ A @ D\n"
          "       │         ├─ solver.solve_linear()            ← Ch. 11\n"
          "       │         └─ adapt omega and the pseudo-step\n"
          "       ├─ solver.recover_pressure()\n"
          "       ├─ solver.body_force_reaction()  ┐ two independent\n"
          "       ├─ solver.body_force_traction()  ┘ methods            ← Ch. 12\n"
          "       └─ report vs Schafer-Turek")


# =============================================================================
def _ch_walkthrough_transient():
    chapter("Code Walkthrough: An Unsteady Run", label="ch:walk2")

    p("The shedding benchmark differs from the steady solve in four ways, "
      "each of which was a bug at some point in this project's history.")

    section("1. The time loop carries two history levels")
    shell("u_n, u_nm1 = u0, None\n"
          "for step in range(n_steps):\n"
          "    u_np1, info = solver.transient_momentum_step(\n"
          "        m, maps, u_n, mu, rho, formulation, bc, dt,\n"
          "        scheme=\"bdf2\", u_nm1=u_nm1, tau_scale=0.0)\n"
          "    u_nm1, u_n = u_n, u_np1")

    warn("The two-line rotation at the end must assign " + bd("both") + " "
         "levels in the right order. Writing " + mono("u_n = u_np1") + " "
         "first and " + mono("u_nm1 = u_n") + " second gives BDF2 the same "
         "vector twice, which silently degrades it to backward Euler — and "
         "backward Euler, as Chapter 14 showed, can cancel the shedding "
         "instability outright.")

    section("2. The wake needs a seed")
    p("At Re = 100 the steady wake is unstable, but it is an " + it("exact") +
      " solution of the discrete equations. Started from a symmetric state, "
      "the computation can sit on that unstable equilibrium indefinitely, "
      "growing only from round-off. The gate applies a finite transverse "
      "perturbation of 0.05U.")

    keyresult("With the seed, C_L peak-to-peak grows 0.347 → 1.397 over ten "
              "periods, with growth ratios 1.20, 1.23, 1.41, 1.34, 1.15, "
              "1.11, 1.07, 1.04, 1.01, then " + bd("1.000") + " — saturation. "
              "Two frequency estimators agree: zero crossings 0.2794 and a "
              "refined FFT peak 0.2814, a 0.35% spread.")

    warn("Without the seed the run produces a steady wake, no error, and no "
         "warning. Three different physical mechanisms were blamed for that "
         "before the harness was examined — see Chapter 34.")

    section("3. Saturation must be verified, not assumed")
    p("A measurement taken before the limit cycle saturates is a lower bound, "
      "not a result. The gate requires the period-to-period amplitude ratio "
      "to reach 1.0 and reports " + mono("saturated") + " as part of its "
      "verdict. The VIV sweep of Chapter 33 reports one point as " +
      bd("still growing") + " rather than quoting it as a peak.")

    section("4. CFL must be re-established on each mesh")
    p("Time-step independence demonstrated on one mesh does not transfer to a "
      "finer one. At fixed steps-per-period, refining the mesh raises the CFL "
      "number, and the h = 0.015 run at CFL 0.95 came out " + it("worse") +
      " than the coarser mesh until the step count was raised to restore "
      "CFL 0.63.")

    section("What the run produces")
    shell("$ python -m femlib.verification.shedding 0.015 90\n"
          "  ...\n"
          "  St        0.3004   ref 0.30188   dev -0.49%\n"
          "  C_D max   3.1982   ref 3.2200    dev -0.68%\n"
          "  C_L max   0.9210   ref 0.9859    dev -6.58%\n"
          "  saturated: yes    (ratio 1.001)\n"
          "  GATE: PASSED")

    note("The lift deviation is reported even though the gate passes, because "
         "the tolerance for C_L is looser than for drag and Chapter 30 "
         "explains exactly where the remaining 6.6% comes from. A gate that "
         "printed only PASS would hide a known, quantified, understood "
         "deficiency.")
