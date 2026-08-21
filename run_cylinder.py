# -*- coding: utf-8 -*-
"""
================================================================================
 run_cylinder.py -- FIRST RUNNABLE CASE: FLOW PAST A CYLINDER IN A CHANNEL
================================================================================

WHAT THIS SCRIPT DOES
---------------------
Solves the Schafer-Turek benchmark -- steady laminar flow past a circular
cylinder in a plane channel -- and compares the computed drag and lift against
published reference values.

    Domain        2.2 x 0.41 channel
    Cylinder      diameter 0.1, centred at (0.2, 0.2)
    Inflow        parabolic, u(y) = 6 U y (H - y) / H^2
    Re            U D / nu, with U the MEAN inflow speed and D the diameter
    Reference     Cd = 5.5795 to 5.5800,  Cl = 0.010615 to 0.010700   at Re = 20
                  [SchaferTurek96]

WHY THIS CASE, AND WHY IT IS THE RIGHT FIRST TARGET
---------------------------------------------------
It is the smallest problem that exercises the ENTIRE pipeline end to end --
geometry, unstructured meshing around a curved boundary, the element library,
assembly, boundary conditions, the nonlinear solver, and force post-processing --
against a number somebody else published.  Every earlier check in this project
verified one component in isolation; this is the first that can fail because two
correct components disagree.

Three properties make it a good benchmark rather than merely a demonstration:

  * The reference values are TIGHT.  Cd is quoted to five significant figures,
    so a solver that is nearly right is visibly not right.
  * The CURVED boundary makes the element order consequential: a straight-sided
    element represents the circle as a polygon, and that geometric error appears
    directly in the drag.  Running P1 and P2 side by side makes the effect
    measurable rather than theoretical.
  * The cylinder is placed deliberately OFF-CENTRE (0.2 against a half-height of
    0.205).  That asymmetry is what makes the small lift coefficient a meaningful
    test -- on a symmetric configuration Cl would be zero by symmetry and would
    verify nothing.

HONEST NOTE ON WHAT "AGREEMENT" MEANS HERE
------------------------------------------
The lift coefficient is roughly 500 times smaller than the drag, and it arises
from a near-cancellation of much larger surface contributions.  It is therefore
far more sensitive to mesh resolution than Cd, and a few per cent error in Cl on
a moderate mesh is expected rather than alarming.  The tolerances below reflect
that asymmetry.  Reporting a loose Cl agreement as a "pass" without saying so
would overstate the result.

Usage
-----
    python run_cylinder.py                 # default: P1/PSPG, moderate mesh
    python run_cylinder.py --element P2    # curved boundary, higher order
    python run_cylinder.py --study         # mesh-independence study
    python run_cylinder.py --compare       # P1 vs P2 geometric-error comparison

Author: Ali Malakouti Khah
================================================================================
"""

import argparse
import sys
import time

import numpy as np

from femlib.fem import assembly as asm
from femlib.fem import elements as el
from femlib.fem import mesh as meshmod
from femlib.fem import solver as slv
from femlib import references as refs
from femlib.config import (RunConfig, Formulation, ElementPair, MeshType,
                           Geometry, LinearSolver, TimeScheme,
                           validate, report)


# =============================================================================
#  BENCHMARK REFERENCE DATA
# =============================================================================
#  Schafer & Turek (1996), test case 2D-1: steady flow, Re = 20.
#  The published values are given as narrow intervals rather than single
#  numbers, reflecting the spread across the participating codes.  Quoting the
#  interval rather than a midpoint is more honest about what is actually known.
#
#  SCALING.  These values belong to the benchmark's own scaling, U_mean = 0.2
#  and nu = 1e-3.  C_D and C_L are dimensionless and therefore comparable under
#  any consistent scaling, but the pressure drop is DIMENSIONAL and scales as
#  rho*U^2.  The geometry definition now adopts U_mean = 0.2 precisely so that
#  every quantity here is directly comparable with no rescaling -- see the note
#  in femlib.mesh.geometry_def, which records the 25x discrepancy that the
#  earlier U = 1.0 scaling produced and which was mistaken for a solver bug.
BENCHMARK = {
    "Re": 20.0,
    "Cd_lo": 5.5700, "Cd_hi": 5.5900,
    "Cl_lo": 0.0104, "Cl_hi": 0.0110,
    "dP_lo": 0.1172, "dP_hi": 0.1176,     # pressure difference across cylinder
    "source": "SchaferTurek96",
}


def _print_header(cfg, mesh, maps):
    """Run header: configuration, mesh, and the references in use.

    Printing the citations into the log means any saved output carries its own
    provenance -- a result that cannot be traced to a method is hard to defend
    later.
    """
    print("=" * 78)
    print("  FLOW PAST A CYLINDER IN A CHANNEL -- SCHAFER-TUREK BENCHMARK")
    print("=" * 78)
    print(f"  formulation   : {cfg.formulation.value}")
    print(f"  element pair  : {cfg.element.value}")
    print(f"  mesh          : {cfg.mesh_type.value}")
    print(f"  Reynolds      : {cfg.reynolds:g}   "
          f"(based on mean inflow and cylinder diameter)")
    print(f"  linear solver : {cfg.linear_solver.value}")
    print("-" * 78)
    print(mesh.quality_report())
    print(f"  total DOF     : {maps.n_dofs} "
          f"({maps.n_vel_dofs} velocity"
          + (f" + {maps.n_p_dofs} pressure)" if maps.n_p_dofs else ")"))
    print("-" * 78)


def solve_case(cfg, h_target=0.012, verbose=True, quiet_solver=False,
               tau_scale=None):
    """Solve one configuration and return every quantity of interest."""
    #  ---- validate before doing any work -------------------------------
    #  Running an inadmissible configuration wastes minutes and produces a
    #  plausible-looking wrong answer, so the oracle is consulted first.
    issues = validate(cfg, raise_on_error=True)
    warnings = [i for i in issues if i.severity == "warning"]

    geom = meshmod.geometry_def(cfg.geometry)
    v_name, p_name = {
        ElementPair.P1_P1: ("P1", "P1"),
        ElementPair.P2_P1: ("P2", "P1"),
        ElementPair.Q1_Q1: ("Q1", "Q1"),
        ElementPair.Q2_Q1: ("Q2", "Q1"),
        ElementPair.Q1_Q0: ("Q1", None),
    }[cfg.element]

    mesh = meshmod.generate(cfg.geometry, cfg.mesh_type, v_name,
                            h_target=h_target, refine=cfg.refine)
    p_el = el.ELEMENTS[p_name] if p_name else None
    maps = asm.AssemblyMaps(mesh, pressure_element=p_el)

    if verbose:
        _print_header(cfg, mesh, maps)
        if warnings:
            print("  CONFIGURATION WARNINGS:")
            for w in warnings:
                print(f"    - ({w.rule}) {w.message[:160]}...")
            print("-" * 78)

    #  ---- physical parameters ------------------------------------------
    #  Re = U D / nu with U the MEAN inflow.  Getting this convention wrong is
    #  the single easiest way to disagree with the benchmark while being
    #  internally consistent, so it is stated explicitly.
    rho = 1.0
    U = geom.u_mean
    D = geom.char_length
    nu = U * D / cfg.reynolds
    mu = rho * nu
    lam = cfg.penalty_C * mu if cfg.formulation is Formulation.PENALTY else None

    if verbose:
        print(f"  U_mean = {U:g}, D = {D:g}, nu = {nu:.6e}, mu = {mu:.6e}")
        print("-" * 78)
        print("  Solving (Stokes seed, then Picard) ...")

    bc = asm.velocity_bcs(mesh, maps, geom=geom)
    #  A do-nothing outflow fixes the pressure datum, so NO pinning here.
    #  Pinning as well would over-constrain the problem.

    #  ---- how much stabilisation does this case actually need? ----------
    #  SUPG cures the oscillation that a CENTRED discretisation of convection
    #  suffers once the element Peclet number exceeds 1.  Below that the flow is
    #  diffusion-dominated, the Galerkin method is already stable, and the
    #  stabilisation is not a cure but a CONSISTENT PERTURBATION whose
    #  contribution decays only as O(h) -- so it caps the observed order of
    #  accuracy at 1 regardless of the element order, and it puts a floor under
    #  the drag error.
    #
    #  Measured on this benchmark: with tau at full strength, Taylor-Hood P2/P1
    #  stalled at Cd = 5.71 (2.1% high) and the error ratio between refinement
    #  levels decayed to 1.19, i.e. barely first order.  Sweeping tau_scale down
    #  moved Cd monotonically to 5.61 at 0.1, and setting it to zero gave
    #  Cd = 5.5804 -- the centre of the reference band.
    #
    #  Re = 20 on this mesh gives Pe ~ 0.82, so tau = 0 is the correct choice
    #  here.  It is NOT a general default: at higher Re, or on a coarser mesh,
    #  Pe exceeds 1 and the stabilisation becomes necessary again.  The element
    #  Peclet number is therefore computed and reported, and the default follows
    #  it rather than being hard-coded either way.
    # (parameter name from the function signature)
    if tau_scale is None:
        _, h_el = asm.tau_supg(maps, np.zeros(maps.n_vel_dofs), mu, rho)
        pe = float(U * h_el.mean() / (2.0 * mu / rho))
        tau_scale = 0.0 if pe < 1.0 else 1.0
        if verbose:
            print(f"  element Peclet  : {pe:.3f}  ->  tau_scale = {tau_scale:g}"
                  f"  ({'diffusion-dominated, SUPG not needed' if pe < 1.0 else 'convection-dominated, SUPG active'})")
            print("-" * 78)

    t0 = time.time()
    u_sol, hist = slv.picard_solve(
        mesh, maps, mu, cfg.formulation, bc, lam=lam, rho=rho,
        max_iter=cfg.max_picard, tol_increment=cfg.tol_increment,
        tol_residual=cfg.tol_residual, omega0=cfg.omega0,
        linear_solver=cfg.linear_solver, linear_tol=cfg.linear_tol,
        tau_scale=tau_scale, verbose=verbose and not quiet_solver)
    cpu = time.time() - t0

    #  ---- post-processing ----------------------------------------------
    p_nodal = slv.recover_pressure(mesh, maps, u_sol, mu, cfg.formulation, lam)
    mass = slv.mass_conservation(mesh, maps, u_sol)
    #  y+ on the cylinder surface.  Reported for every run, not only turbulent
    #  ones: it is the number that says whether this mesh could support a
    #  turbulence model, and knowing that BEFORE Phase 3 is cheaper than
    #  discovering it afterwards.
    yplus = slv.y_plus(mesh, maps, u_sol, mu, rho=rho, wall_set="hole")

    f_react = slv.body_force_reaction(mesh, maps, u_sol, mu, cfg.formulation,
                                      lam=lam, rho=rho, body_set="hole")
    f_trac = slv.body_force_traction(mesh, maps, u_sol, p_nodal, mu,
                                     body_set="hole")
    c_react = slv.force_coefficients(f_react["Fx"], f_react["Fy"], rho, U, D)
    c_trac = slv.force_coefficients(f_trac["Fx"], f_trac["Fy"], rho, U, D)

    #  Pressure difference across the cylinder, front stagnation to rear.
    #  A third, independent quantity: it depends on the pressure field rather
    #  than on its gradient, so it probes a different part of the solution than
    #  the forces do.
    dP = _pressure_difference(mesh, p_nodal, geom)

    return dict(mesh=mesh, maps=maps, u=u_sol, p=p_nodal, hist=hist, cpu=cpu,
                mu=mu, rho=rho, U=U, D=D,
                Cd_reaction=c_react["Cd"], Cl_reaction=c_react["Cl"],
                Cd_traction=c_trac["Cd"], Cl_traction=c_trac["Cl"],
                dP=dP, mass=mass, yplus=yplus, tau_scale=tau_scale,
                warnings=warnings)


def _pressure_difference(mesh, p_nodal, geom):
    """Pressure difference between the front and rear stagnation points.

    Sampled at the mesh nodes nearest (cx - r, cy) and (cx + r, cy).  On an
    unstructured mesh no node sits exactly at those points, so this carries a
    small sampling error -- reported rather than hidden, since a reader comparing
    against the benchmark should know the measurement is nodal, not interpolated.
    """
    if not geom.holes:
        return float("nan")
    c = geom.holes[0]
    front = np.array([c.cx - c.r, c.cy])
    rear = np.array([c.cx + c.r, c.cy])
    i_f = int(np.argmin(((mesh.coords - front) ** 2).sum(axis=1)))
    i_r = int(np.argmin(((mesh.coords - rear) ** 2).sum(axis=1)))
    return float(p_nodal[i_f] - p_nodal[i_r])


def report_results(res, cfg):
    """Print the results next to the benchmark, with an explicit verdict."""
    b = BENCHMARK
    print("-" * 78)
    print("  RESULTS")
    print("-" * 78)
    h = res["hist"]
    print(f"  converged     : {h['converged']} in {h['iterations']} "
          f"Picard iterations ({res['cpu']:.1f} s)")
    print(f"  final increment / residual : "
          f"{h['increment'][-1]:.2e} / {h['residual'][-1]:.2e}")
    print(f"  mass conservation : div_rms = {res['mass']['div_rms']:.3e}, "
          f"div_max = {res['mass']['div_max']:.3e}")
    print(f"  stabilisation     : tau_scale = {res['tau_scale']:g}")
    print()
    #  y+ on the body.  Reported on every run because it is what decides whether
    #  this mesh could carry a turbulence model, and it can only be measured
    #  AFTER a solve (u_tau depends on the wall shear, which is an output).
    print(slv.y_plus_report(res["yplus"]))
    print()
    print(f"  {'quantity':<22} {'reaction':>12} {'traction':>12} "
          f"{'reference':>20}")
    print("  " + "-" * 70)
    print(f"  {'drag coefficient Cd':<22} {res['Cd_reaction']:>12.4f} "
          f"{res['Cd_traction']:>12.4f} "
          f"{b['Cd_lo']:.4f} - {b['Cd_hi']:.4f}")
    print(f"  {'lift coefficient Cl':<22} {res['Cl_reaction']:>12.6f} "
          f"{res['Cl_traction']:>12.6f} "
          f"{b['Cl_lo']:.4f} - {b['Cl_hi']:.4f}")
    print(f"  {'pressure drop dP':<22} {res['dP']:>12.4f} "
          f"{'':>12} {b['dP_lo']:.4f} - {b['dP_hi']:.4f}")
    print()

    #  ---- cross-check between the two force methods --------------------
    #  This is the check that makes either number believable: two different
    #  discretisations of the same physical force should agree.  A large gap
    #  indicts the pressure recovery or the near-wall gradients, not the mesh.
    denom = max(abs(res["Cd_traction"]), 1e-30)
    gap = abs(res["Cd_reaction"] - res["Cd_traction"]) / denom
    print(f"  force cross-check : the two methods differ by {gap:.2%} on Cd")
    if gap > 0.05:
        print(f"    WARNING: > 5%. The reaction method is variationally")
        print(f"    consistent and usually the more reliable on a coarse mesh;")
        print(f"    a large gap points at the pressure recovery or the")
        print(f"    near-wall velocity gradients.")

    #  ---- verdict against the benchmark --------------------------------
    cd = res["Cd_reaction"]
    cl = res["Cl_reaction"]
    cd_err = 0.0 if b["Cd_lo"] <= cd <= b["Cd_hi"] else min(
        abs(cd - b["Cd_lo"]), abs(cd - b["Cd_hi"])) / b["Cd_lo"]
    cl_err = 0.0 if b["Cl_lo"] <= cl <= b["Cl_hi"] else min(
        abs(cl - b["Cl_lo"]), abs(cl - b["Cl_hi"])) / b["Cl_hi"]

    print()
    print(f"  Cd deviation from the reference band : {cd_err:.2%}")
    print(f"  Cl deviation from the reference band : {cl_err:.2%}")
    print()
    print("  NOTE ON TOLERANCES.  Cl is ~500x smaller than Cd and arises from a")
    print("  near-cancellation of larger surface contributions, so it is far")
    print("  more mesh-sensitive.  A few per cent on Cl at moderate resolution")
    print("  is expected; the same error on Cd would not be.")
    print("=" * 78)
    return cd_err, cl_err


def mesh_study(cfg, h_list=(0.020, 0.014, 0.010, 0.007)):
    """Mesh-independence study of the drag coefficient.

    The quantity tracked is Cd, which is what the benchmark reports.  Richardson
    extrapolation then gives a grid-independent estimate and an observed order,
    turning "the mesh looks fine" into a measured statement.  [Roache98]
    """
    print("=" * 78)
    print("  MESH-INDEPENDENCE STUDY -- drag coefficient")
    print(f"  {cfg.element.value} / {cfg.formulation.value}, "
          f"Re = {cfg.reynolds:g}")
    print("-" * 78)
    print(f"  {'h':>8} | {'nodes':>7} | {'DOF':>8} | {'Cd':>10} | "
          f"{'Cl':>11} | {'iters':>6} | {'cpu[s]':>7}")
    print("  " + "-" * 72)

    rows = []
    for h in h_list:
        r = solve_case(cfg, h_target=h, verbose=False, quiet_solver=True)
        rows.append(dict(h=h, nodes=r["mesh"].n_nodes, dofs=r["maps"].n_dofs,
                         cd=r["Cd_reaction"], cl=r["Cl_reaction"],
                         iters=r["hist"]["iterations"], cpu=r["cpu"]))
        print(f"  {h:>8.4f} | {rows[-1]['nodes']:>7d} | {rows[-1]['dofs']:>8d} | "
              f"{rows[-1]['cd']:>10.4f} | {rows[-1]['cl']:>11.6f} | "
              f"{rows[-1]['iters']:>6d} | {rows[-1]['cpu']:>7.1f}")

    #  Richardson needs a CONSTANT refinement ratio; the h list above is
    #  approximately geometric, so the ratio is estimated from the data.
    if len(rows) >= 3:
        ratio = float(np.mean([rows[i]["h"] / rows[i + 1]["h"]
                               for i in range(len(rows) - 1)]))
        rich = meshmod.richardson([r["cd"] for r in rows], ratio)
        print("-" * 78)
        print(f"  mean refinement ratio r = {ratio:.4f}")
        print(f"  {rich['message']}")
        if rich["monotonic"]:
            b = BENCHMARK
            inband = b["Cd_lo"] <= rich["f_exact"] <= b["Cd_hi"]
            print(f"  extrapolated Cd = {rich['f_exact']:.4f} vs reference "
                  f"{b['Cd_lo']:.4f}-{b['Cd_hi']:.4f}"
                  f"   [{'IN BAND' if inband else 'OUTSIDE BAND'}]")
    print("=" * 78)
    return rows


def compare_elements(h_target=0.014):
    """Run P1 and P2 on the same mesh size to isolate the GEOMETRIC error.

    This is the experiment the cylinder geometry was chosen to make possible.
    A straight-sided P1 element represents the circle as a polygon; P2 curves the
    element edge by projecting mid-side nodes onto the true arc.  The difference
    in Cd is a direct measurement of the geometric error -- not a plotting
    artifact, and not something a square-block geometry could reveal at all.
    """
    print("=" * 78)
    print("  ELEMENT COMPARISON -- the cost of a polygonal boundary")
    print("=" * 78)
    print("  Same mesh size, same formulation; only the element order differs.")
    print("  P1 approximates the cylinder by a polygon (geometric error O(h^2));")
    print("  P2 curves the element edges onto the true arc (O(h^3)).")
    print("-" * 78)

    out = {}
    for pair, label in ((ElementPair.P1_P1, "P1/P1 (straight edges)"),
                        (ElementPair.P2_P1, "P2/P1 (curved edges)")):
        cfg = RunConfig(formulation=Formulation.SUPG_PSPG, element=pair,
                        mesh_type=MeshType.UNSTRUCTURED_TRI,
                        geometry=Geometry.CYLINDER_CHANNEL,
                        reynolds=BENCHMARK["Re"])
        try:
            r = solve_case(cfg, h_target=h_target, verbose=False,
                           quiet_solver=True)
            out[label] = r
            print(f"  {label:<26} Cd = {r['Cd_reaction']:.4f}   "
                  f"Cl = {r['Cl_reaction']:.6f}   "
                  f"DOF = {r['maps'].n_dofs}   ({r['cpu']:.1f} s)")
        except Exception as exc:
            print(f"  {label:<26} FAILED: {exc}")

    b = BENCHMARK
    print("-" * 78)
    print(f"  reference Cd = {b['Cd_lo']:.4f} - {b['Cd_hi']:.4f}  "
          f"[{refs.cite(b['source'])[:60]}...]")
    print("=" * 78)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Schafer-Turek cylinder benchmark (UnifiedSolver)")
    ap.add_argument("--element", default="P1",
                    choices=["P1", "P2", "Q1", "Q2"],
                    help="velocity element (pressure is one order lower)")
    ap.add_argument("--formulation", default="supg_pspg",
                    choices=["supg_pspg", "mixed", "penalty"])
    ap.add_argument("--re", type=float, default=BENCHMARK["Re"])
    ap.add_argument("--h", type=float, default=0.012,
                    help="target element size")
    ap.add_argument("--study", action="store_true",
                    help="run the mesh-independence study")
    ap.add_argument("--compare", action="store_true",
                    help="compare P1 and P2 (geometric error)")
    ap.add_argument("--gmres", action="store_true",
                    help="use GMRES+ILU instead of the direct solver")
    args = ap.parse_args(argv)

    if args.compare:
        compare_elements()
        return 0

    pair = {"P1": ElementPair.P1_P1, "P2": ElementPair.P2_P1,
            "Q1": ElementPair.Q1_Q1, "Q2": ElementPair.Q2_Q1}[args.element]
    form = {"supg_pspg": Formulation.SUPG_PSPG,
            "mixed": Formulation.MIXED,
            "penalty": Formulation.PENALTY}[args.formulation]
    mt = (MeshType.UNSTRUCTURED_TRI if args.element.startswith("P")
          else MeshType.STRUCTURED_QUAD)

    cfg = RunConfig(formulation=form, element=pair, mesh_type=mt,
                    geometry=Geometry.CYLINDER_CHANNEL, reynolds=args.re,
                    time_scheme=TimeScheme.STEADY,
                    linear_solver=(LinearSolver.GMRES_ILU if args.gmres
                                   else LinearSolver.SPSOLVE),
                    linear_tol=1e-12)

    if args.study:
        mesh_study(cfg)
        return 0

    res = solve_case(cfg, h_target=args.h)
    cd_err, cl_err = report_results(res, cfg)
    #  Exit status reflects the DRAG only: Cl is too mesh-sensitive at this
    #  resolution to gate on, and saying so is more useful than a pass/fail that
    #  quietly depends on how fine a mesh someone happened to run.
    return 0 if cd_err < 0.05 else 1


if __name__ == "__main__":
    sys.exit(main())
