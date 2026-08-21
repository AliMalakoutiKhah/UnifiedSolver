# -*- coding: utf-8 -*-
"""
PART VI -- REFERENCE

The part to keep open while working: every command, every configuration
field, every enumeration value, the Python API, a troubleshooting guide, the
roadmap, and the bibliography.
"""

from style import (cite, bd, bib_entry, bullets, chapter, code_ref, eq, h3, it,
                   keyresult, mono, note, numbered, p, part, section, shell,
                   sp, source_excerpt, table, warn)


def build():
    part("Reference",
         "Command syntax, the full configuration space, the Python API, and "
         "a troubleshooting guide organised by symptom. The final chapters "
         "record what is planned and what is deliberately absent, so that a "
         "reader can tell the difference between a feature that is missing "
         "and one that was never intended.")

    _ch_commands()
    _ch_config()
    _ch_api()
    _ch_troubleshooting()
    _ch_roadmap()


# =============================================================================
def _ch_commands():
    chapter("Command Reference", label="ch:commands")

    section("run.py")
    table([
        ["Command", "Effect", "Exit code"],
        [mono("python run.py"), "Interactive prompt", "0"],
        [mono("run.py --help"), "Full usage text", "0"],
        [mono("run.py list"), "Catalogue of benchmarks and gates", "0"],
        [mono("run.py gates"), "Every gate, PASS/FAIL table with times",
         "0 all pass, 1 any fail"],
        [mono("run.py gates --fast"), "Skips the gates measured slow", "as above"],
        [mono("run.py check &lt;name&gt;"), "One gate, verbose", "0 / 1"],
        [mono("run.py bench &lt;name&gt; [args]"),
         "One benchmark; extra flags pass through", "0 / 1"],
        [mono("run.py validate [args]"), "Oracle check without running",
         bd("1 = inadmissible")],
        [mono("run.py explain &lt;topic&gt;"), "Oracle rules on a topic", "0"],
    ], widths=[168, None, 82])

    p("Names accept aliases and ignore hyphens: " + mono("level-set") + " = " +
      mono("levelset") + ", " + mono("sod") + " = " + mono("shocktube") + ", " +
      mono("viv") + " = " + mono("fsi") + ", " + mono("loglaw") + " = " +
      mono("channel") + ".")

    section("Gate names")
    p("This table is " + bd("generated from the registry") + " in " +
      code_ref("femlib/gates.py") + " at build time, not transcribed. The "
      "hand-written version had drifted to seventeen entries and was missing "
      "seven gates, which is the same failure the registry itself exists to "
      "prevent — and the same reason the bibliography is generated. The times "
      "are the measured values the registry carries; " + mono("slow") + " is "
      "derived from them, so the manual cannot disagree with the code about "
      "which gates " + mono("--fast") + " skips.")
    from femlib.gates import GATES, SLOW_SECONDS

    def _t(secs):
        return "&lt;1 s" if secs < 1.0 else f"{secs:.0f} s"

    rows = [["Name", "What it verifies", "Time"]]
    for g in GATES:
        t = _t(g["secs"])
        rows.append([mono(g["name"]), g["what"].capitalize(),
                     bd(t) if g["slow"] else t])
    table(rows, widths=[92, None, 55])
    p("Slow means at or above " + mono(f"{SLOW_SECONDS:g} s") + ", the "
      "threshold " + mono("--fast") + " applies; the bold entries are the ones "
      "it skips. Total " +
      mono(f"{sum(g['secs'] for g in GATES):.0f} s") + " for the full set, " +
      mono(f"{sum(g['secs'] for g in GATES if not g['slow']):.0f} s") +
      " for " + mono("--fast") + ".")

    section("Benchmark drivers and their flags")
    h3("run_cylinder.py")
    shell("python run_cylinder.py [--element P1|P2|Q1|Q2]\n"
          "                       [--formulation supg_pspg|mixed|penalty]\n"
          "                       [--re 20] [--h 0.012]\n"
          "                       [--study]    mesh-independence study\n"
          "                       [--compare]  P1 vs P2 geometric error\n"
          "                       [--gmres]    GMRES+ILU instead of direct")

    h3("run_channel.py")
    shell("python run_channel.py [--model mixing_length|sa|sst|all]\n"
          "                      [--re-tau 395]   DNS data at 180/395/590\n"
          "                      [--ny 48] [--nx 16] [--element P1|P2]\n"
          "                      [--yplus 1.0]    target first-node y+")

    h3("run_bubble.py")
    shell("python run_bubble.py [--laplace]      static Laplace check only\n"
          "                     [--refine]       joint h/eps refinement study\n"
          "                     [--h 0.025] [--dt 0.005] [--tend 3.0]\n"
          "                     [--eps-factor 0.5] [--reinit-steps 2]")

    h3("Vortex shedding")
    shell("python -m femlib.verification.shedding [h_target] [steps_per_period]\n"
          "#  positional, defaults 0.02 and 120.  ~50 minutes.")

    section("The configuration front end")
    shell("python -m femlib.cli --list        every available choice\n"
          "python -m femlib.cli --check ...   validate, do not run\n"
          "python -m femlib.cli --explain TOPIC\n"
          "python -m femlib.cli --gates [--fast]   the same registry")


# =============================================================================
def _ch_config():
    chapter("Configuration Reference", label="ch:config")

    p("Every field of " + mono("RunConfig") + " (" +
      code_ref("femlib/config.py:614") + ") and every enumeration value. "
      "Defaults are those in the dataclass.")

    section("RunConfig fields")
    table([
        ["Field", "Type", "Default", "Notes"],
        [mono("formulation"), "Formulation", mono("SUPG_PSPG"), "—"],
        [mono("element"), "ElementPair", mono("P1_P1"), "—"],
        [mono("mesh_type"), "MeshType", mono("UNSTRUCTURED_TRI"), "—"],
        [mono("geometry"), "Geometry", mono("CYLINDER_CHANNEL"), "—"],
        [mono("mesh_size"), "float", "0.02", "Target element size h"],
        [mono("refine"), "float", "1.0", "Divides mesh_size"],
        [mono("reynolds"), "float", "20.0", "Warned below 1000 with a model"],
        [mono("turbulence"), "TurbulenceModel", mono("NONE"), "—"],
        [mono("physics"), "list", "[]", "Physics modules to enable"],
        [mono("coupling"), "CouplingStrategy", mono("SEGREGATED"), "—"],
        [mono("tau_scale"), "float", "1.0",
         bd("Set 0 when element Peclet < 1") + " (Chapter 12)"],
        [mono("mass_ratio"), "float", "10.0",
         "m*; below 1 loose coupling is refused"],
        [mono("damping_ratio"), "float", "0.01", "ζ"],
        [mono("reduced_velocity"), "float", "5.0",
         "U_r; sweeps stiffness, not speed"],
        [mono("fsi_coupling"), "str", mono("aitken"),
         mono("aitken") + " or " + mono("explicit")],
        [mono("magnetic_reynolds"), "float", "1.0e-3", "Rejected above 1"],
        [mono("hartmann_number"), "float", "0.0", "—"],
        [mono("time_scheme"), "TimeScheme", mono("STEADY"), "—"],
        [mono("rho_inf"), "float", "0.5",
         "Generalised-α spectral radius, [0,1]"],
        [mono("dt"), "float", "0.01", "—"],
        [mono("t_end"), "float", "1.0", "Must exceed dt"],
        [mono("max_picard"), "int", "250", "—"],
        [mono("tol_increment"), "float", "1.0e-5", "—"],
        [mono("tol_residual"), "float", "1.0e-4", "—"],
        [mono("omega0"), "float", "0.55", "Initial relaxation, in (0,1]"],
        [mono("linear_solver"), "LinearSolver", mono("SPSOLVE"), "—"],
        [mono("linear_tol"), "float", "1.0e-10",
         bd("Must be ≤ 0.01 × tol_residual")],
        [mono("penalty_C"), "float", "1.0e7",
         "Range [1e4,1e12]; recommended [1e7,1e8]"],
        [mono("outdir"), "str", mono("results"), "—"],
        [mono("verbose"), "bool", "True", "—"],
        [mono("save_figures"), "bool", "True", "—"],
        [mono("export_data"), "bool", "True", "—"],
    ], widths=[112, 88, 68, None], fontsize=7.5)

    section("Enumerations")
    table([
        ["Enum", "Members", "Implemented?"],
        [mono("Formulation"),
         mono("penalty, mixed, supg_pspg, gls, vms, projection, "
              "artificial_compressibility"),
         bd("4 of 7") + " — gls, vms, projection raise"],
        [mono("ElementPair"),
         mono("Q1/Q0, Q1/Q1, Q2/Q1, Q2/P1dc, P1/P1, P2/P1, P1b/P1"), "All"],
        [mono("MeshType"),
         mono("structured_quad, unstructured_quad, structured_tri, "
              "unstructured_tri"),
         bd("3 of 4") + " — unstructured_quad raises"],
        [mono("Geometry"),
         mono("cylinder_channel, block_channel, lid_cavity, backward_step, "
              "plane_channel, unit_square, bubble_channel"), "All"],
        [mono("TimeScheme"),
         mono("steady, backward_euler, bdf2, crank_nicolson, "
              "generalized_alpha"),
         bd("4 of 5") + " — crank_nicolson is refused"],
        [mono("TurbulenceModel"),
         mono("none, mixing_length, spalart_allmaras, sa_neg, k_epsilon, "
              "k_omega, k_omega_sst, smagorinsky, dynamic_smagorinsky, wale, "
              "vms_les, ddes"),
         bd("7 of 12") + " — sa_neg, dynamic_smagorinsky, vms_les, ddes, "
         "k_omega absent"],
        [mono("PhysicsModule"),
         mono("heat, species, level_set, vof, porous, mhd, fsi, "
              "conjugate_heat, particles, adjoint"),
         bd("9 of 10") + " — particles not implemented"],
        [mono("CouplingStrategy"), mono("segregated, monolithic, one_way"),
         "—"],
        [mono("LinearSolver"), mono("spsolve, gmres_ilu"), "Both"],
    ], widths=[105, 195, None], fontsize=7.5,
       caption="Where the enum names more than the solver implements, the "
               "oracle REFUSES the selection rather than silently "
               "substituting a different method.")

    keyresult("That last column is the honest answer to 'what can this solver "
              "do'. The enums were written as a design space; the "
              "implementation covers most of it. The oracle is what keeps the "
              "gap from becoming a silent wrong answer.")


# =============================================================================
def _ch_api():
    chapter("Python API Cookbook", label="ch:api")

    p("Recipes for driving the solver from Python rather than the command "
      "line. Each is complete and runnable.")

    section("A steady solve, end to end")
    shell("from femlib import mesh as meshmod, assembly as asm, solver\n"
          "from femlib.config import Geometry, MeshType, Formulation\n"
          "from femlib.config import ElementPair, LinearSolver\n\n"
          "#  1. mesh\n"
          "m = meshmod.generate(Geometry.CYLINDER_CHANNEL,\n"
          "                     MeshType.UNSTRUCTURED_TRI, \"P2\",\n"
          "                     h_target=0.012)\n\n"
          "#  2. dof maps -- pressure element is one order lower\n"
          "from femlib import elements as el\n"
          "vel_e, p_e = el.elements_for(ElementPair.P2_P1)\n"
          "maps = asm.AssemblyMaps(m, pressure_element=el.ELEMENTS[p_e],\n"
          "                        formulation=Formulation.MIXED)\n\n"
          "#  3. boundary conditions\n"
          "bc = asm.velocity_bcs(m, maps, geom=m.geom)\n\n"
          "#  4. solve.  mu = rho*U*D/Re with the benchmark's mean velocity\n"
          "u, hist = solver.picard_solve(m, maps, mu=1e-3,\n"
          "                              formulation=Formulation.MIXED,\n"
          "                              bc=bc, rho=1.0, tau_scale=0.0)\n\n"
          "#  5. pressure and forces\n"
          "pn = solver.recover_pressure(m, maps, u, 1e-3, Formulation.MIXED)\n"
          "F  = solver.body_force_traction(m, maps, u, pn, 1e-3,\n"
          "                                body_set=\"hole\")\n"
          "cd, cl = solver.force_coefficients(F[\"Fx\"], F[\"Fy\"],\n"
          "                                   rho=1.0, u_ref=0.2, l_ref=0.1)\n"
          "print(f\"C_D = {cd:.4f}   C_L = {cl:.6f}\")")

    section("Checking a configuration before committing to it")
    shell("from femlib.config import (RunConfig, Formulation, ElementPair,\n"
          "                           validate, report, ConfigurationError)\n\n"
          "cfg = RunConfig(formulation=Formulation.MIXED,\n"
          "                element=ElementPair.P1_P1)\n\n"
          "issues = validate(cfg, raise_on_error=False)\n"
          "print(report(cfg, issues))\n"
          "if any(i.severity == \"error\" for i in issues):\n"
          "    raise SystemExit(\"inadmissible\")")

    section("A transient run with BDF2")
    shell("u_n, u_nm1 = u0, None\n"
          "for step in range(n_steps):\n"
          "    u_np1, info = solver.transient_momentum_step(\n"
          "        m, maps, u_n, mu, rho, Formulation.SUPG_PSPG, bc, dt,\n"
          "        scheme=\"bdf2\", u_nm1=u_nm1, tau_scale=0.0)\n"
          "    u_nm1, u_n = u_n, u_np1     # BDF2 needs two history levels")

    note("The first step self-starts as backward Euler because " +
         mono("u_nm1") + " is None. That is correct — BDF2 has no second "
         "level to use — and it costs one first-order step out of thousands.")

    section("Mesh independence with Richardson extrapolation")
    shell("def drag(mesh):\n"
          "    ...            # solve on `mesh`, return C_D\n"
          "    return cd\n\n"
          "study = meshmod.mesh_independence_study(\n"
          "    Geometry.CYLINDER_CHANNEL, MeshType.UNSTRUCTURED_TRI, \"P2\",\n"
          "    drag, h_base=0.02, n_levels=4)\n\n"
          "print(study[\"richardson\"])   # order p and the extrapolated value")

    section("Exporting for ParaView")
    shell("from femlib import export\n"
          "export.save_all(\"results/run01\", mesh, maps, u,\n"
          "                meta={\"Re\": 100.0, \"scheme\": \"bdf2\"})\n"
          "#  writes .npz (lossless), .csv (point data), .vtk (legacy ASCII)")

    warn("VTK defines its own node order per cell type. A mismatch still "
         "loads, still renders, and produces scrambled cells " + bd("with no "
         "error anywhere") + ". This project's P2 and Q2 happen to match VTK "
         "exactly, but that is a fact about the current elements, not a "
         "guarantee — so " + mono("_check_vtk_ordering") + " verifies it from "
         "the reference coordinates at call time and raises rather than "
         "writing a corrupt file.")


# =============================================================================
def _ch_troubleshooting():
    chapter("Troubleshooting by Symptom", label="ch:trouble")

    p("Organised by what you observe, because that is what you have when "
      "something is wrong.")

    section("The solver refuses to run")
    table([
        ["Message", "Meaning", "Action"],
        [mono("ConfigurationError"), "The oracle rejected the configuration",
         "Read the message — it names the rule and cites a source. " +
         mono("run.py explain &lt;topic&gt;") + " for context"],
        [mono("NotImplementedError: formulation …"),
         "GLS, VMS or projection", "Not implemented; use supg_pspg or mixed"],
        [mono("ValueError: unknown time scheme"), "Crank-Nicolson",
         "Use " + mono("bdf2") + " or " + mono("galpha")],
        [mono("ValueError: detJ ≤ 0"), "Inverted or tangled element",
         "Usually a mesh-motion step too large, or clockwise node ordering"],
    ], widths=[125, 105, None], fontsize=7.6)

    section("The nonlinear iteration will not converge")
    numbered([
        "Lower " + mono("omega0") + " to 0.3–0.5 and let the adaptive "
        "schedule recover it.",
        "Check the element Péclet number. If Pe > 1 and " +
        mono("tau_scale = 0") + ", the convective term is unstabilised.",
        "Check y⁺ if a turbulence model is active — " + mono("solver.y_plus") +
        " reports the regime and states plainly what it is adequate for. The "
        "buffer layer (5 < y⁺ < 30) is adequate for " + bd("nothing") + ".",
        "For SST, verify you are on the log(ω) form. The direct form spans "
        "16 to 8e12 across a channel and the residual is dominated by a "
        "handful of wall nodes.",
    ])

    section("It converged, but the answer looks wrong")
    table([
        ["Symptom", "Likely cause"],
        ["Chequerboard pressure, sensible velocity",
         "inf-sup violation. Equal-order pair without stabilisation, or "
         "artificial compressibility on an equal-order pair"],
        ["Drag a few per cent high, order stuck near 1",
         "Stabilisation is the error floor. Measure Pe; if below 1, set " +
         mono("tau_scale=0") + " (Chapter 12)"],
        ["Drag or Δp off by a round factor (25, 4, 2.25)",
         "Non-dimensionalisation. Check mean vs peak inlet velocity, and the "
         "reference length"],
        ["Unsteady case converges to a steady answer",
         "Backward Euler damping cancelling the instability; or the mesh is "
         "coarser than h = 0.03; or no seed perturbation; or too few periods"],
        ["Two force methods disagree",
         "Pressure at P2 mid-side nodes, or a straight-chord traction "
         "integral on a curved boundary"],
        ["Interface loses mass",
         "Reinitialisation pseudo-step above the stability limit " +
         mono("0.0149h²/ε") + ", or clipping instead of limiting"],
        ["Plume sinks instead of rising", "Buoyancy sign"],
        ["Turbulence model gives κ ≈ 0.43 not 0.41",
         bd("Not a bug") + " for k-ε — its own constants imply 0.4327"],
    ], widths=[145, None], fontsize=7.6)

    section("A gate fails")
    p("Run it alone with " + mono("python run.py check &lt;name&gt;") + " for "
      "the full diagnostic. Each gate prints the measured quantity, the "
      "required value and the tolerance. Before assuming the solver is wrong, "
      "consider in this order: is the " + bd("reference value") + " right; is "
      "the " + bd("convention") + " the same (peak vs mean, signed vs "
      "amplitude); is the " + bd("tolerance") + " derived from a real "
      "mechanism; and only then, is the code wrong. In this project that "
      "ordering would have saved the most time.")


# =============================================================================
def _ch_roadmap():
    chapter("Roadmap and Known Limitations", label="ch:roadmap")

    section("Scope")
    p("As of August 2026 the solver's focus is " + bd("multiphase and "
      "turbulent flow") + ". The other modules — porous media, MHD, adjoint, "
      "compressible — remain verified and working, but are not being "
      "extended.")

    section("Planned work")
    h3("Multiphase, in dependency order")
    table([
        ["Item", "Why it is ordered here"],
        ["Balanced-force surface tension, height-function curvature",
         bd("First.") + " Spurious currents corrupt every droplet result "
         "downstream. Current baseline: max|u| = 4.97e-03, 0.2% of the "
         "capillary velocity"],
        ["Microfluidic geometries: T-junction, flow-focusing, co-flow",
         "No droplet-generator domain exists in the Geometry enum yet"],
        ["Multi-region level set (two fields, no-overlap constraint)",
         "Core-shell is three phases and two interfaces; both current methods "
         "track one"],
        ["Dynamic contact angle and wall adhesion",
         "Wetting sets the generation regime in a T-junction"],
        ["Adaptive time stepping (TR-BDF2)",
         "Pinch-off is a violent transient inside a slow run"],
        ["Surfactant transport; Marangoni stress",
         "The standard core-shell stabiliser"],
        ["Conservative level set / CLSVOF; ghost-fluid sharp jumps",
         "Mass conservation at long times; robustness at 1000:1 density ratio"],
        ["Phase change (enthalpy–porosity); interfacial evaporation",
         "Sits on porous + scalar + multiphase simultaneously"],
        ["Ca–We–Oh regime map; narrow-band interface refinement; Lagrangian "
         "particles", "Dripping/jetting/squeezing as a verifiable output"],
    ], widths=[175, None], fontsize=7.6)

    h3("Turbulence")
    table([
        ["Item", "Note"],
        ["Turbulence statistics module",
         bd("The cheapest high-leverage item.") + " Time-averaging, Reynolds "
         "stresses, TKE budget, spectra. A turbulence run currently produces "
         "fields but no quotable statistics — and the same machinery gives "
         "droplet-size distributions"],
        ["Quasi-3D via spanwise Fourier modes",
         "The honest fix for the 2-D LES category error"],
        ["Transition (γ-Re_θ) or a Reynolds-stress model",
         "RSM also gives anisotropy that LES cannot at this cost"],
        ["Dynamic Smagorinsky; DDES/IDDES; VMS-LES; wall functions",
         "All named in the enum, none implemented"],
        ["Synthetic turbulent inflow (SEM or digital filter)",
         "Prerequisite for any non-periodic LES"],
        ["Turbulent atomisation",
         "The intersection of both research interests"],
    ], widths=[175, None], fontsize=7.6)

    h3("Numerics and infrastructure")
    bullets([
        bd("Goal-oriented adaptivity (dual-weighted residual)") + " — refine "
        "for the quantity of interest. The verified adjoint is half of it, "
        "and it would retire the hard-coded " + mono("h_wall") + ".",
        bd("Checkpoint/restart") + " — the VIV peak is still growing at 14 "
        "periods; droplet runs will be longer.",
        bd("Grid Convergence Index") + " — formalise the existing Richardson "
        "machinery with a safety factor so every reported quantity carries an "
        "uncertainty band.",
        bd("Pressure-robustness (grad-div or Scott–Vogelius)") + " — matters "
        "once density ratios reach water/air, where pressure error "
        "contaminates interface velocity.",
    ])

    section("Known limitations, collected")
    table([
        ["Limitation", "Consequence"],
        ["Two-dimensional", "No physical LES; the cascade reverses"],
        [mono("h_wall") + " hard-coded to 0.25·h_target",
         "Cylinder surface under-resolved ~4× for lift; −5.5% on C_L max"],
        ["One material property per element",
         "First-order interface coupling; the leading candidate for improving "
         "the bubble benchmark"],
        ["FEM-FCT restricted to P1", mono("∫N_vertex = 0") + " on P2 makes "
         "the lumped mass singular"],
        [mono("c_alpha") + " defaults to 0", "VOF interface compression is "
         "unstable in this discretisation; 'safe but not yet useful'"],
        ["Spalart-Allmaras coupled channel",
         "Passes frozen-velocity, fails the marched channel; SUPG suspected"],
        ["No Neumann or Robin scalar BCs",
         "Only Dirichlet; natural condition is zero flux"],
        ["Adjoint limited to Stokes",
         "A Navier-Stokes adjoint needs the SUPG derivative"],
        ["No optimisation loop",
         "A verified gradient is not a demonstrated design capability"],
    ], widths=[150, None], fontsize=7.6)
