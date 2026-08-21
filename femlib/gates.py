# -*- coding: utf-8 -*-
"""
================================================================================
 femlib/gates.py -- THE GATE REGISTRY
================================================================================

WHY THE REGISTRY LIVES IN THE LIBRARY
-------------------------------------
Because there used to be two of them.  ``run.py`` grew the authoritative table
of 21 gates; ``femlib/cli.py --gates`` kept a hand-written list of 8 and was
never updated as modules were added.  Both printed a confident summary, and the
shorter one silently omitted thirteen modules -- including every finite-volume
module and the whole front end.

``run.py`` itself states the rule that this violated, about the benchmark
numbers it declined to duplicate: *"duplicating them here would create two
places for a benchmark number to live"*.  A registry is no different.  So the
registry lives here, in the library, and the two drivers present it:

    run.py               human catalogue, PASS/FAIL table, `check <name>`
    femlib/cli.py        --gates, for scripting

TWO DESIGN CHOICES WORTH THE WORDS
----------------------------------
1. ``slow`` IS DERIVED, NOT DECLARED.  Each entry records ``secs``, a MEASURED
   runtime, and ``slow`` is computed from it against :data:`SLOW_SECONDS`.  A
   hand-set boolean is free to disagree with reality, and did -- in BOTH
   directions.  ``vof`` was marked fast and measures 322 s.  ``fsi`` was the one
   gate marked slow, annotated "~2 min", and measures **1.9 s**.  So
   ``gates --fast`` skipped a two-second gate and ran a five-minute one: it did
   essentially nothing, while reporting that it had economised.

   ONE NUMBER STILL WENT STALE, AND "VISIBLE" WAS NOT ENOUGH.  This paragraph
   used to end by saying the table prints each gate's elapsed time beside its
   name, "so a stale ``secs`` is visible on every run".  It was visible and it
   was not seen: ``viscous_operator`` sat at a declared 4.9 s while measuring
   523 s -- 107x, ten minutes inside the *fast* suite -- across several full
   runs, because nobody reading thirty rows for PASS/FAIL diffs two columns.
   Deriving one number from another removes the drift BETWEEN them; it does not
   check either against the world.  So :func:`runtime_drift` now compares
   declared against the clock mechanically and the table prints a stale-runtime
   block.  It found a second one on its first run (``closure``, declared 27 s,
   measuring 3.2 s after the active-set and PTC fixes made Newton converge).

2. COVERAGE IS CHECKED, NOT TRUSTED.  :func:`verify_registry_coverage` walks
   the package with ``ast`` and requires every module to fall in exactly one
   category: registered here, registered as a benchmark, or explicitly declared
   ungated WITH A REASON.  A module that is none of those FAILS the gate, so
   the next module added cannot quietly go unverified the way thirteen did.
   The declaration is checked in both directions -- a module listed as ungated
   that later grows a ``_self_test`` also fails, because that is the same drift
   running the other way.

Author: Ali Malakouti Khah
================================================================================
"""

import ast
import contextlib
import importlib
import inspect
import io
import os
import sys
import time


# =============================================================================
#  SECTION 1 -- RUNNING ONE GATE
# =============================================================================
#  A "gate" is a module's own self-test, run in-process so its return value can
#  be read.  The project uses three return contracts (a dict carrying a verdict
#  key, a plain bool, an int exit code); _status() normalises them so the table
#  is uniform and a gate that returns nothing cannot claim a pass.
# -----------------------------------------------------------------------------

#  A gate at or above this runtime is "slow" and is skipped by --fast.  Chosen
#  from the MEASURED distribution (full run, 2026-08-17, 1068 s over 30 gates):
#  nineteen finish under 1 s, then 1.0, 1.4, 2.6, 3.2, 14.8, 28.1, 39.3, 48.6,
#  81.7, and then vof at 322 and viscous_operator at 523.  The widest gap in the
#  tail is the 3.9x between fvm_transient and vof, so any threshold in 82..320
#  gives that partition; 60 additionally sheds fvm_transient, which is the
#  intent.  The exact value is not delicate.
#
#  The --fast budget is NOT written here, because it is derived from `secs` and
#  would be a second place for the same number to live -- run.py and cli.py print
#  it from the registry.  That is also why `secs` is compared against the clock
#  on every run: viscous_operator was declared 4.9 s while measuring 523 s, which
#  put a ten-minute gate in the fast set and made a hand-written "about 90 s"
#  claim in this very comment wrong by a factor of six.
SLOW_SECONDS = 60.0

#  Thresholds for the declared-vs-measured comparison in `runtime_drift`.  A
#  gate must exceed the floor AND be off by more than the ratio: the registry
#  spans 0.01 s to 580 s, so an absolute tolerance would either miss a 107x
#  drift or flag every sub-second gate on scheduler noise.  3x survives a loaded
#  machine -- the drift this was built for was two orders of magnitude.
DRIFT_RATIO = 3.0
DRIFT_FLOOR_S = 2.0


def runtime_drift(entry, measured):
    """Is this gate's declared ``secs`` stale?  Returns a tuple or None.

    WHY THIS IS A FUNCTION AND NOT TWO COPIES OF AN `if`.  There are two gate
    tables -- ``run.py cmd_gates`` and ``femlib.cli.run_gates`` -- and this
    module exists because they once kept separate REGISTRIES and drifted to 8
    entries against 21 while both reported full coverage.  Writing the same
    comparison inline in each would recreate that in miniature, so the rule
    lives here and both callers ask it.
    """
    declared = entry.get("secs", 0.0)
    #  The floor is on the LARGER of the two, not on `measured`.  Flooring the
    #  measured time alone would only catch UNDER-declaration, and the drift this
    #  registry documents ran both ways: `fsi` was annotated "~2 min" and
    #  measures 1.9 s, so --fast skipped a two-second gate.  That case has a
    #  small measured value and a large declared one, and a measured-only floor
    #  makes it invisible -- catching exactly the direction already fixed while
    #  missing the direction still possible.
    if max(measured, declared) <= DRIFT_FLOOR_S or declared <= 0:
        return None
    r = measured / declared
    if r > DRIFT_RATIO or r < 1.0 / DRIFT_RATIO:
        return (entry["name"], declared, measured, r)
    return None


def drift_lines(drift):
    """Format the stale-runtime report shared by both gate tables."""
    if not drift:
        return []
    out = ["",
           f"  DECLARED RUNTIME IS STALE (>{DRIFT_RATIO:g}x off, over "
           f"{DRIFT_FLOOR_S:g} s) -- update `secs` in femlib/gates.py:"]
    for name, declared, measured, r in drift:
        out.append(f"    {name:<14} declared {declared:7.1f} s  measured "
                   f"{measured:7.1f} s  ({r:.1f}x)")
    out.append("    this also mis-sorts --fast, which skips by DECLARED time")
    return out



def _module_gate(module_name, attrs):
    """Build a gate callable that imports `module_name` and walks `attrs`.

    Walking an attribute chain lets the registry express both plain module
    functions (``("_self_test",)``) and class methods
    (``("SpalartAllmaras", "verify_constants")``).  A class is instantiated
    before the next lookup.  A gate that does not accept ``verbose=`` is called
    bare rather than raising -- every gate in the table now takes it, but the
    fallback is what makes adding one a one-line change instead of two.
    """
    def run(verbose):
        obj = importlib.import_module(module_name)
        for attr in attrs:
            if inspect.isclass(obj):
                obj = obj()
            obj = getattr(obj, attr)
        if inspect.isclass(obj):
            obj = obj()
        if "verbose" in inspect.signature(obj).parameters:
            return obj(verbose=verbose)
        return obj()
    return run


def _status(result):
    """Normalise the three return contracts used by this project to a bool.

    A dict without any verdict key cannot claim a pass -- returning a report
    with no verdict is not a pass, it is an unverified result.

    NumPy scalars are unwrapped FIRST.  Under NumPy 2.x, ``np.bool_`` is
    neither a Python ``bool`` nor an ``int``, so an isinstance ladder silently
    falls through and reports a PASSING gate as FAIL -- which is exactly what
    happened here: levelset printed "MODULE VERIFIED" while this function
    returned False.  Gates that accumulate a verdict with ``ok &= ...`` over
    NumPy comparisons return ``np.bool_``, so this is the common case, not an
    edge case.
    """
    if hasattr(result, "item") and getattr(result, "shape", None) == ():
        result = result.item()          # np.bool_ / np.int64 -> Python scalar
    if isinstance(result, dict):
        for key in ("passed", "ok", "success"):
            if key in result:
                verdict = result[key]
                if hasattr(verdict, "item") and \
                        getattr(verdict, "shape", None) == ():
                    verdict = verdict.item()
                #  Truthiness, NOT the exit-code rule below: inside a results
                #  dict, passed=0 means it did not pass.
                return bool(verdict)
        return False
    if isinstance(result, bool):
        return result
    if isinstance(result, int):
        return result == 0
    return False


def run_gate(info, verbose=False):
    """Run one gate, returning (passed, status, seconds, exception).

    A gate that raises is an ERROR, not a pass: silence is how a module quietly
    loses its verification.
    """
    t0 = time.perf_counter()
    #  NOT `except Exception as exc` with an outer `exc = None`: Python unbinds
    #  the name at the end of the except block, so returning it would raise
    #  UnboundLocalError on exactly the failure path this reporting exists for.
    err = None
    #  Gates print their own detail, which in the summary table would bury the
    #  PASS/FAIL lines under someone else's output.  Every gate honours
    #  `verbose`, so this sink is a belt-and-braces guard for the one that
    #  forgets -- `check <name>` passes verbose=True and captures nothing.
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sys.stdout if verbose else sink):
            result = info["run"](verbose)
        ok = _status(result)
        status = "PASS" if ok else "FAIL"
    except Exception as caught:                    # noqa: BLE001
        ok, status, err = False, "ERROR", caught
    return ok, status, time.perf_counter() - t0, err


# =============================================================================
#  SECTION 2 -- THE REGISTRY
# =============================================================================
#  `secs` is a MEASURED runtime, not an estimate.  `slow` is derived from it
#  (see SLOW_SECONDS) rather than declared, so the two cannot disagree.
# -----------------------------------------------------------------------------

def _rans_constants(verbose):
    """SA closure constants plus the quadrature-point gradient kernels.

    The module now exposes a module-level ``_self_test``, so the dispatcher calls
    that rather than reaching into the class -- which is also what
    ``verify_registry_coverage`` requires once a gate-shaped name exists.
    """
    from femlib.turbulence.rans import _self_test
    return _self_test(verbose=verbose)


def _twoeq_constants(verbose):
    """Constants and log-layer identities for all three two-equation closures.

    Wilcox k-omega is checked by REDUCTION as well as by its own constants: it is
    implemented as SST with F1 == 1 and no shear-stress limiter, so the useful
    check is that it agrees with SST exactly where the limiter is inactive and
    differs (upward) where it is not.  A subclass that merely LOOKED like the
    parent would pass a constants check and fail that one.
    """
    from femlib.turbulence.twoeq import KEpsilon, KOmegaSST, KOmegaWilcox
    ok = KEpsilon().verify_constants(verbose=verbose)
    ok &= KOmegaSST().verify_constants(verbose=verbose)
    ok &= KOmegaSST().log_layer_check(verbose=verbose)
    wil = KOmegaWilcox()
    ok &= wil.log_layer_check(verbose=verbose)
    ok &= wil.verify_reduction(verbose=verbose)
    return ok


GATES = [
    #  ---- kernel -----------------------------------------------------------
    #  The 'what' string carries NO entry count, deliberately. It read "115
    #  entries well formed" while references.py held 121, because a number
    #  written into a description has no mechanism to follow the thing it
    #  describes. The gate itself counts and prints; this line says what is
    #  checked, not how much of it there is.
    dict(name="references", aliases=("refs",), module="femlib.references",
         attrs=("_self_test",), secs=0.01,
         what="bibliography integrity: every entry well formed, every key "
              "resolvable, no orphans"),
    dict(name="config", aliases=("oracle",), module="femlib.config",
         attrs=("_self_test",), secs=0.01,
         what="validity oracle: rules fire and refuse as designed"),
    dict(name="capabilities", aliases=("available", "implemented"),
         module="femlib.capabilities", attrs=("_self_test",), secs=0.05,
         what="every enum member is implemented (resolvably) or planned "
              "(with an obstacle named); 6 falsifications refused"),
    dict(name="case", aliases=("runconfig", "json"), module="femlib.config",
         attrs=("_case_round_trip",), secs=0.01,
         what="RunConfig JSON round-trip is exact; bad field/value refused"),
    dict(name="registry", aliases=("coverage", "gates"), module="femlib.gates",
         attrs=("_self_test",), secs=0.1,
         what="every module is gated, or declared ungated with a reason"),
    dict(name="elements", aliases=(), module="femlib.fem.elements",
         attrs=("verify_all",), secs=0.11,
         what="partition of unity, cardinality, gradients, quadrature"),
    dict(name="assembly", aliases=(), module="femlib.fem.assembly",
         attrs=("_self_test",), secs=0.44,
         what="assembly kernel identities"),
    dict(name="viscous_operator", aliases=("stress_div", "varvisc"),
         module="femlib.verification.operators", attrs=("_self_test",),
         #  579 s, MEASURED 2026-08-17.  Was declared 4.9 s, which predated the
         #  periodic-BC constraint algebra (Phase 3 #5) being added to this same
         #  gate -- a 107x drift.  It also silently broke --fast, which skips by
         #  DECLARED time: this gate ran in the "fast" set at ten minutes.
         secs=579.0,
         what="variable-viscosity MMS: both viscous operators at full order "
              "with their own source, the Laplacian STALLS on the physical one "
              "(order -0.04); and the traction-free natural BC, which differs "
              "even for constant mu"),
    dict(name="mesh", aliases=(), module="femlib.fem.mesh",
         attrs=("_self_test",), secs=10.2,
         what="domain area exact for every geometry x mesh type; grading "
              "self-similarity; GCI recovers a known order and its band "
              "contains the true value"),
    dict(name="csg", aliases=("geometry", "sdf"), module="femlib.fem.csg",
         #  0.13 s, MEASURED WARM 2026-08-17 -- i.e. with numpy and femlib.fem.mesh
         #  already imported, which is the condition inside a suite run (csg runs
         #  after mesh).  A first attempt at this number read 1.1 s because the
         #  cold numpy import sat inside the timed region: 8x, from measuring the
         #  right thing under the wrong conditions.  The suite's own clock on the
         #  pre-extension gate agreed at 0.1 s.
         attrs=("verify_csg",), secs=0.13,
         what="|grad sdf| = 1 per primitive; min/max never OVERestimates and is "
              "exactly tight outside, measured at the joins against a "
              "closed-form reference; De Morgan and involution exact; "
              "reproduces GeometryDef inside/wall_distance/wall sets to 0.0 on "
              "all 7 geometries"),
    #  ---- the finite volume path -------------------------------------------
    dict(name="fvm_mesh", aliases=("fvmmesh",), module="femlib.fvm.mesh",
         attrs=("verify_fvm_mesh",), secs=0.03,
         what="face connectivity: closed surface, areas, boundary tagging"),
    dict(name="fvm_core", aliases=("simple", "fvm"), module="femlib.fvm.core",
         attrs=("verify_poiseuille",), secs=17.6,
         what="SIMPLE + Rhie-Chow vs exact Poiseuille"),
    dict(name="fvm_transient", aliases=("piso", "pimple"),
         module="femlib.fvm.transient", attrs=("verify_transient",), #  81.7 s, MEASURED 2026-08-17 (was 196.0).  Within the 3x drift
         #  tolerance, so not flagged -- corrected because a measurement was in
         #  hand, since --fast advertises this number.
         secs=81.7,
         what="PISO/PIMPLE vs Taylor-Green: BE/BDF2 order in isolation, "
              "transient flux correction, continuity to 1e-16"),
    #  secs MEASURED at 23.8 s. Dominated by LVIRA, which is a 1-D angle search
    #  costing ~52 offset solves per interface cell against one for a gradient
    #  normal -- paid deliberately, because gate 2 shows it is the difference
    #  between reproducing a straight interface and not.
    dict(name="plic", aliases=("geometric-vof", "lvira", "vof-fvm"),
         module="femlib.fvm.plic", attrs=("verify_plic",), secs=23.8,
         what="PLIC on unstructured triangles: offset solve exact to 3.7e-14 "
              "with NO iteration (A(d) piecewise quadratic, verified at a 4th "
              "point); LVIRA recovers a straight interface to 8.5e-09 rad where "
              "gradient normals leave 0.31-0.69; circle segment error order "
              "2.81; single-phase limit exact to 1.8e-13; conservation exact; "
              "boundedness excursion 8.8e-03 MEASURED, not assumed"),
    #  ---- front end --------------------------------------------------------
    dict(name="explain", aliases=("descriptions",), module="femlib.explain",
         attrs=("_self_test",), secs=0.01,
         what="every model description resolves its citations"),
    dict(name="results", aliases=("resultsdir",), module="femlib.results",
         attrs=("_self_test",), secs=0.03,
         what="results root is outside the tree; delete guards refuse"),
    dict(name="wizard", aliases=("guided",), module="femlib.wizard",
         attrs=("_self_test",), secs=0.03,
         what="menu tree resolves; no-terminal path prints the catalogue"),
    dict(name="export", aliases=(), module="femlib.export",
         attrs=("verify_export",), secs=0.15,
         what="npz/VTK round-trip fidelity, node-ordering guard"),
    #  ---- physics ----------------------------------------------------------
    dict(name="scalar", aliases=("transport", "heat"),
         module="femlib.physics.scalar", attrs=("_self_test",), secs=1.4,
         what="scalar/two-field Jacobian vs numerical directional derivative"),
    dict(name="porous", aliases=(), module="femlib.physics.porous",
         attrs=("verify_porous",), secs=0.02,
         what="Darcy-Brinkman-Forchheimer exactness"),
    dict(name="mhd", aliases=(), module="femlib.physics.mhd",
         attrs=("verify_mhd",), secs=0.01,
         what="Lorentz force vs closed form; flow along B unforced"),
    dict(name="adjoint", aliases=(), module="femlib.physics.adjoint",
         attrs=("verify_adjoint",), secs=0.48,
         what="discrete gradient vs finite differences, order 2.00"),
    #  secs is the IN-SUITE measurement (1.4 s), not the standalone one (3.8 s):
    #  the standalone number included interpreter start-up and module import,
    #  which the aggregator has already paid before it reaches this entry.
    #  Recorded because declaring the wrong one is how a gate's cost drifts.
    dict(name="multiphase_time", aliases=("twophase-time", "trbdf2-2p"),
         module="femlib.verification.multiphase_time",
         attrs=("verify_multiphase_time",), secs=222.0,
         what="two-phase momentum: TR-BDF2 order 2.09 vs backward Euler 1.25, "
              "78x more accurate at equal cost; adaptive control tracks tol; "
              "coupled order 1.37 once the interface moves"),
    dict(name="timestep", aliases=("trbdf2", "adaptive-dt"),
         module="femlib.timestep", attrs=("verify_timestep",), secs=0.07,
         what="TR-BDF2: coefficients exact, order 2 with a 3rd-order embedded "
              "estimate, L-stable, stiff filter bounded; PI step controller "
              "delivers the requested tolerance"),
    dict(name="iso_p2", aliases=("isop2", "fct-p2"),
         module="femlib.physics.vof", attrs=("verify_iso_p2",), secs=1.4,
         what="FEM-FCT on the P1 medial subdivision of P2: 92 negative lumped "
              "entries on the parent, 0 on the sub-mesh"),
    #  secs MEASURED at 0.8 s. Cheap because almost everything it checks is an
    #  OPERATOR IDENTITY rather than a solve -- the trilemma table needs one small
    #  linear solve per scheme and nothing else. A gate this cheap for a claim
    #  this central is the pattern worth repeating.
    #  secs MEASURED at 2.0 s. The dissipation refinement study in gate 3 is the
    #  only part that solves anything at three mesh levels.
    #  secs MEASURED at 1.2 s. Cheap because the surface problem is one-dimensional
    #  and its operators are closed forms -- no solve larger than the interface.
    #  secs MEASURED at 2.3 s. No solves at all -- the study evaluates phi
    #  analytically and reconstructs, which is the point: it measures the
    #  RECONSTRUCTION with every other error source removed.
    #  secs MEASURED at 7.6 s, after caching the PLIC reconstruction per mesh --
    #  the four sections each need it and it was being rebuilt about eight times,
    #  which made the gate too slow to run interactively.
    #  secs MEASURED at 152.6 s -- SLOW, and correctly classified as such. The cost
    #  is intrinsic: a stability boundary is found by scanning, 15 step multiples x
    #  30 steps x 2 schemes = 900 momentum solves, and shrinking the scan is what
    #  made an earlier version report the top of its range as the boundary.
    dict(name="capillary_dt", aliases=("semi-implicit", "capillary"),
         module="femlib.verification.capillary_dt",
         attrs=("verify_capillary_dt",), secs=152.6,
         what="C1: the semi-implicit surface-tension claim, finally measured. "
              "Explicit stability boundary 8x dt_cap; semi-implicit stable at "
              "EVERY multiple tested to 4096x, so NO capillary limit exists for "
              "it -- ratio >= 512x. The absence of a boundary is the result, since "
              "K is symmetric PSD and its implicit treatment is unconditionally "
              "stable"),
    dict(name="clsvof", aliases=("fvm-curvature", "fvm-surface-tension"),
         module="femlib.fvm.clsvof", attrs=("verify_clsvof",), secs=7.6,
         what="curvature and surface tension on the FVM path: signed distance "
              "EXACT to 0.0e+00 vs brute force with the sign following alpha; "
              "circle-fit curvature 0.16% of 1/R at best against "
              "divergence-of-normal's 32% (no order quoted, sequence "
              "non-monotone and tracks polyline coverage); net force exactly zero "
              "for constant kappa; total force within 19% of the co-area value "
              "2 pi sigma with the sign positive"),
    dict(name="interface_order", aliases=("eps-scaling", "position-order"),
         module="femlib.verification.interface_order",
         attrs=("verify_interface_order",), secs=2.3,
         what="interface POSITION order vs the eps scaling: fitted "
              "displacement ~ h^2.52/eps^0.90, so the 1/eps dependence is "
              "confirmed and the h exponent measured; eps=0.5h gives 1.57 and "
              "eps fixed 2.47, so the convention costs 0.9 order but does NOT cap "
              "at first order as predicted; area converges faster than position, "
              "so an area study would have hidden it"),
    dict(name="surfactant", aliases=("marangoni", "interface-scalar"),
         module="femlib.physics.surfactant", attrs=("verify_surfactant",),
         secs=1.2,
         what="interface-confined scalar: contour merges to a CLOSED 1-D mesh "
              "(valence 2 everywhere), K annihilates constants to 8e-17 so total "
              "surfactant is conserved to 1e-15, Laplace-Beltrami eigenvalue "
              "k^2/R^2 at order ~2.9; constant sigma reproduces the scalar force "
              "BIT-IDENTICALLY; and the weak identity showing Marangoni is "
              "already in the Laplace-Beltrami force, checked with TWO test "
              "fields because each suppresses one term"),
    dict(name="wetting", aliases=("contact-angle", "navier-slip", "slip"),
         module="femlib.physics.wetting", attrs=("verify_wetting",), secs=2.0,
         what="contact angle n_G.n_w = -cos(theta) exact to 6e-12 over a sweep "
              "with a flipped-normal falsification; Navier slip vs exact "
              "Poiseuille-with-slip to 4e-14, both limits recovered, operator "
              "symmetric PSD; no-slip dissipation diverges LOGARITHMICALLY "
              "(constant increment per halving) where Navier converges; "
              "capillary jump 2 sigma cos(theta)/W within 1.7%"),
    #  secs MEASURED at 0.2 s. Cheap for the same reason mass_momentum is: no
    #  solve anywhere in it. The payoff measurement is an interface reconstruction
    #  compared against the exact circle area, which needs geometry and no physics.
    dict(name="refine", aliases=("adaptive", "red-green", "narrow-band"),
         module="femlib.fem.refine",
         attrs=("verify_refine",), secs=0.2,
         what="red-green narrow-band refinement: conforming (control leaves 34 "
              "hanging nodes), area exact, red preserves angles to 3e-14 and "
              "green degradation SATURATES, band costs O(1/h); and the finding "
              "that prolongation alone gives bit-identical interface error"),
    #  A SECOND entry rather than a second attr: `attrs` is an attribute LOOKUP
    #  CHAIN (module.a.b), not a list of callables, so ("verify_refine",
    #  "verify_refine_reinit") resolved to verify_refine.verify_refine_reinit and
    #  raised. Two entries also report the two measurements separately, which is
    #  what they are.
    dict(name="refine_reinit", aliases=("refine-reinit", "adaptive-levelset"),
         module="femlib.fem.refine", attrs=("verify_refine_reinit",), secs=0.2,
         what="#17b: refine + reinitialise recovers only 1.18x of the 2.31x "
              "achievable interface gain (prolongation alone gives 1.00x), so "
              "interface-adapted refinement pays DURING a run and is close to "
              "worthless applied to a finished coarse field"),
    dict(name="mass_momentum", aliases=("consistent-transport", "massmom"),
         module="femlib.physics.mass_momentum",
         attrs=("verify_mass_momentum",), secs=0.8,
         what="consistency identity exact to 2.9e-16 with 3 falsifications; the "
              "trilemma measured (no form satisfies free-stream + momentum + "
              "uniform density); the density-ratio amplification REFUTED (1.04x "
              "across 1000x); convective momentum defect non-monotone above 4%, "
              "consistent density defect O(h^2.00)"),
    #  secs MEASURED standalone at 20.4 s; the four static-drop meshes dominate
    #  and none of their work is shared with any earlier gate, so the in-suite
    #  cost is the same number rather than a smaller one (contrast iso_p2).
    dict(name="cutfem", aliases=("enriched-pressure", "xfem"),
         module="femlib.physics.cutfem", attrs=("verify_cutfem",), secs=20.4,
         what="cut quadrature exact to 2e-15 against levelset's sharp area; "
              "shifted-Heaviside pressure holds a constant jump exactly; "
              "small-cut guard necessary (18/76 dropped at h=0.05, unguarded "
              "raises); dp error 1.58% -> 0.01% but the current only 1.3-3x, "
              "which REFUTES the pressure-defect diagnosis"),
    dict(name="surface_tension", aliases=("laplace-beltrami", "surftens"),
         module="femlib.physics.surface_tension",
         attrs=("verify_surface_tension",), secs=62.3,
         what="Laplace-Beltrami: F = -grad(sigma L) at order 2, exact zero net "
              "force, K = Hessian + tangential, dp within 0.07-0.46%"),
    dict(name="levelset", aliases=("level-set",),
         module="femlib.physics.levelset", attrs=("_self_test",), secs=34.0,
         what="exact-answer checks: reinitialisation, transport"),
    #  ---- turbulence -------------------------------------------------------
    dict(name="les", aliases=(), module="femlib.turbulence.les",
         attrs=("_self_test",), secs=0.03,
         what="zero-uniform, Galilean invariance, WALE wall scaling"),
    dict(name="rans", aliases=("sa",), module="femlib.turbulence.rans",
         run=_rans_constants, attrs=("_self_test",), secs=1.2,
         what="SA closure constants; quadrature-point gradient exactness "
              "and the (Ne,ngp) shape contract; the (2/3)rho k pressure "
              "convention -- zero net force for constant k, and both correction "
              "routes agree exactly"),
    dict(name="closure", aliases=("channel_frozen", "loglayer"),
         module="femlib.verification.channel", attrs=("_self_test",),
         #  3.5 s, MEASURED 2026-08-17.  Was 27.0 s, and the 8x is a REAL
         #  speedup, not a shrunken gate: all four closures still run (SA,
         #  k-epsilon, SST-omega, SST-log-omega) and Newton now converges in 4-5
         #  iterations rather than grinding, because of the active-set fix and
         #  PTC.  Checked before updating the number -- a gate that got faster
         #  because it quietly stopped checking something looks identical here.
         secs=3.5,
         what="frozen-velocity closure gates: SA / k-epsilon / SST recover their "
              "own kappa; log(omega) no worse than omega. 46% of nodes are "
              "PRESCRIBED, so this is the easy half -- see run_channel"),
    dict(name="twoeq", aliases=("k-epsilon", "k-omega", "sst"),
         module="femlib.turbulence.twoeq", run=_twoeq_constants, secs=0.01,
         what="k-epsilon / k-omega SST / Wilcox k-omega constants and log-layer identities; Wilcox verified as SST's inner branch"),
    #  ---- compressible -----------------------------------------------------
    dict(name="compressible", aliases=(),
         module="femlib.verification.compressible", attrs=("_self_test",),
         secs=0.29,
         what="incompressible limit, no pressure pin, inf-sup not cured"),
    dict(name="shocktube", aliases=("sod",),
         module="femlib.verification.shocktube", attrs=("_self_test",),
         secs=26.3,
         what="exact Riemann solver; Sod conservation"),
    #  ---- slow, by measurement (see SLOW_SECONDS) --------------------------
    dict(name="vof", aliases=(), module="femlib.physics.vof",
         attrs=("_self_test",), #  321.6 s, MEASURED 2026-08-17 (was 206.7).  As above: inside
         #  tolerance, corrected from a measurement rather than left to drift.
         secs=321.6,
         what="geometry, conservation, Zalesak rotation"),
    dict(name="fsi", aliases=("viv",), module="femlib.physics.fsi",
         attrs=("_self_test",), secs=1.9,
         what="structure (Newmark), ALE/GCL, added-mass gates"),
]


def _finalise(registry):
    """Fill in the derived keys: `run` from module/attrs, `slow` from `secs`.

    Deriving `run` means the module a gate covers is DATA, which is what makes
    :func:`verify_registry_coverage` able to check the table against the
    package at all -- with only an opaque callable there is nothing to compare.
    """
    for entry in registry:
        entry.setdefault("aliases", ())
        if "run" not in entry:
            entry["run"] = _module_gate(entry["module"], entry["attrs"])
        entry["slow"] = entry["secs"] >= SLOW_SECONDS
    return registry


_finalise(GATES)


# =============================================================================
#  SECTION 3 -- COVERAGE
# =============================================================================
#  Every module in the package must fall in exactly one category.  The third
#  one carries a reason, because "this module has no gate" is a claim that
#  should have to be argued in writing.
# -----------------------------------------------------------------------------

#  Modules whose verification is a BENCHMARK rather than a gate: it exists and
#  is runnable, but it is too slow for a health check, so `run.py bench` owns
#  it.  A `_self_test` here is expected, not drift.
_BENCHMARK_GATED = {
    "femlib.verification.mms":
        "convergence study, minutes: `run.py bench mms`",
    "femlib.verification.shedding":
        "unsteady 2D-2 benchmark, ~50 min: `run.py bench shedding`",
}

#  Modules with NO verification of their own, and the argument for why that is
#  acceptable.  Anything listed here must define no module-level gate function;
#  if one appears, this is no longer the truth and the gate says so.
_UNGATED = {
    "femlib.cli":
        "argument-parsing front end over config/explain, both of which are "
        "gated; --check IS the config oracle, so a gate here would test "
        "argparse",
    "femlib.fem.solver":
        "the linear/nonlinear drive itself has no closed form on these "
        "domains; verified end to end by the cylinder, channel and shedding "
        "benchmarks, and its Jacobian by the scalar and adjoint gates",
    "femlib.physics.twophase_time":
        "the TR-BDF2 two-phase stepper. Its verification is a CONVERGENCE STUDY "
        "on the coupled system, which belongs with the other convergence studies "
        "in femlib.verification -- see the `multiphase_time` gate, which "
        "exercises every function here (both steppers and the adaptive march). A "
        "second gate inside this module would either duplicate that or test the "
        "steppers in isolation, where they have no reference to be right against",
    "femlib.physics.euler":
        "compressible flux and EOS routines, exercised by the shocktube gate "
        "against the exact Riemann solution",
}

#  A module-level function is gate-shaped if it is named like one.  Matching on
#  the name is deliberate: the point is to notice a module that GAINED a check
#  nobody wired up, and at that moment the name is all there is to go on.
_GATE_PREFIXES = ("verify_",)
_GATE_NAMES = ("_self_test",)


def _is_gate_name(name):
    return name in _GATE_NAMES or name.startswith(_GATE_PREFIXES)


def discover_module_gates(package_dir=None):
    """Statically map every module in the package to the gates it defines.

    Parsed with ``ast`` rather than imported: discovery must not depend on
    every module importing cleanly, must not pay the import cost, and must not
    run module-level side effects merely to ask what a file contains.  (The
    manual build uses ``ast`` the same way, for the same reason.)

    Returns ``{dotted_module_name: [gate function names]}`` for every module,
    including those that define none.
    """
    if package_dir is None:
        package_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(package_dir)
    found = {}
    for dirpath, dirnames, filenames in os.walk(package_dir):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in sorted(filenames):
            if not fn.endswith(".py") or fn == "__init__.py":
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root)
            dotted = rel[:-3].replace(os.sep, ".").replace("/", ".")
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    tree = ast.parse(fh.read(), filename=path)
            except (OSError, SyntaxError) as exc:
                #  Unparseable is not "no gates" -- record it so the caller
                #  fails loudly instead of counting the module as clean.
                found[dotted] = [f"<unparseable: {type(exc).__name__}>"]
                continue
            found[dotted] = sorted(
                node.name for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and _is_gate_name(node.name))
    return found


def verify_registry_coverage(verbose=True, discovered=None, registered=None,
                             benchmarked=None, ungated=None):
    """Gate: every module is registered, benchmarked, or declared ungated.

    Six failure modes, all of which have happened in this project or are one
    edit away:

    1. a module with a gate that no registry runs (thirteen of them, once);
    2. a module with no verification at all and no argument for why;
    3. a module declared ungated that has since grown a ``_self_test``;
    4. a module in two categories at once;
    5. a registry entry naming a module that no longer exists;
    6. a module whose source will not parse, where coverage is unknowable.

    The four inputs default to the real package and the real tables.  They are
    parameters so that :func:`_self_test` can feed DOCTORED ones and require a
    failure -- a coverage check that cannot fail would certify anything.
    """
    lines = []

    def say(msg=""):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 78)
    say("  GATE REGISTRY COVERAGE")
    say("=" * 78)

    discovered = discover_module_gates() if discovered is None else discovered
    if registered is None:
        registered = {g["module"]: g["name"] for g in GATES}
    benchmarked = _BENCHMARK_GATED if benchmarked is None else benchmarked
    ungated = _UNGATED if ungated is None else ungated

    unparseable = {m: v for m, v in discovered.items()
                   if any(x.startswith("<unparseable") for x in v)}
    #  A module named in the table but absent from the package.
    stale = sorted(set(registered) - set(discovered))
    #  Has a gate, is in no category.
    orphan_gates = sorted(
        m for m, gs in discovered.items()
        if gs and m not in registered and m not in benchmarked
        and m not in ungated)
    #  No gate, and no category either.
    unaccounted = sorted(
        m for m, gs in discovered.items()
        if not gs and m not in registered and m not in benchmarked
        and m not in ungated)
    #  Declared ungated, but a gate has appeared since.
    contradicted = sorted(
        m for m in ungated if discovered.get(m))
    #  Declared ungated/benchmarked AND registered as a gate: pick one.
    double = sorted((set(ungated) | set(benchmarked)) & set(registered))

    say(f"\n  {len(discovered)} modules in the package, "
        f"{len(registered)} gate entries")
    say(f"    registered as gates      {len(registered)}")
    say(f"    verified by a benchmark  {len(benchmarked)}")
    say(f"    declared ungated         {len(ungated)}")

    ok = True
    for label, group, detail in (
            ("HAS A GATE THAT NOTHING RUNS", orphan_gates,
             "add it to GATES, or to _BENCHMARK_GATED with its runtime"),
            ("NO VERIFICATION AND NO REASON", unaccounted,
             "add a gate, or declare it in _UNGATED with the argument"),
            ("DECLARED UNGATED BUT HAS A GATE", contradicted,
             "the declaration is stale: register it"),
            ("IN TWO CATEGORIES AT ONCE", double,
             "a module is gated or it is not"),
            ("REGISTERED BUT NOT IN THE PACKAGE", stale,
             "the entry names a module that does not exist"),
            ("UNPARSEABLE", sorted(unparseable),
             "coverage cannot be established for a file that will not parse"),
    ):
        if group:
            ok = False
            say(f"\n  {label}:")
            for m in group:
                extra = discovered.get(m) or ""
                say(f"    {m}" + (f"   {extra}" if extra else ""))
            say(f"    -> {detail}")

    if ok:
        say("\n  Every module accounted for.")
        say("  Ungated, with the reason recorded:")
        for m in sorted(ungated):
            say(f"    {m}")
        say("  Verified by a benchmark rather than a gate:")
        for m in sorted(benchmarked):
            say(f"    {m}   {benchmarked[m]}")

    say("\n" + "-" * 78)
    say(f"  >>> REGISTRY COVERAGE {'PASSED' if ok else 'FAILED'} <<<")
    say("=" * 78)
    return dict(passed=bool(ok), report="\n".join(lines),
                discovered=discovered, registered=registered)


def _self_test(verbose=True):
    """Module gate: coverage, plus the registry's own invariants.

    The coverage check is only as good as the table it reads, so the table is
    checked too: unique names, unique aliases, no alias colliding with a name,
    and a `run` on every entry.  An alias silently shadowed by another gate's
    name would make `check <alias>` run the wrong gate.
    """
    lines = []

    def say(msg=""):
        lines.append(msg)
        if verbose:
            print(msg)

    ok = True
    names = [g["name"] for g in GATES]
    dup_names = sorted({n for n in names if names.count(n) > 1})
    all_aliases = [a for g in GATES for a in g["aliases"]]
    dup_aliases = sorted({a for a in all_aliases if all_aliases.count(a) > 1})
    #  `gates` is a legitimate alias of the registry gate AND a run.py command;
    #  only a collision with another GATE's name is a defect here.
    shadowed = sorted(set(all_aliases) & set(names)
                      - {a for g in GATES for a in g["aliases"]
                         if g["name"] == a})
    missing_run = sorted(g["name"] for g in GATES if not callable(g.get("run")))
    missing_secs = sorted(g["name"] for g in GATES
                          if not isinstance(g.get("secs"), (int, float)))

    say("=" * 78)
    say("  REGISTRY SELF-TEST")
    say("=" * 78)
    for label, group in (("duplicate gate names", dup_names),
                         ("duplicate aliases", dup_aliases),
                         ("alias shadowing another gate's name", shadowed),
                         ("entry without a callable `run`", missing_run),
                         ("entry without a measured `secs`", missing_secs)):
        say(f"    {label:<42s} {'-- ' + ', '.join(group) if group else 'none'}")
        if group:
            ok = False

    n_slow = sum(1 for g in GATES if g["slow"])
    say(f"\n    {len(GATES)} gates, {n_slow} slow at "
        f"{SLOW_SECONDS:g} s: "
        + ", ".join(f"{g['name']} ({g['secs']:.0f} s)"
                    for g in GATES if g["slow"]))
    say(f"    --fast budget: {sum(g['secs'] for g in GATES if not g['slow']):.0f} s"
        f"  |  full: {sum(g['secs'] for g in GATES):.0f} s")
    say("")

    cov = verify_registry_coverage(verbose=verbose)
    lines.append(cov["report"])
    ok = ok and cov["passed"]

    #  ---- the control: coverage must FAIL on each kind of drift -------------
    #  Testing only that coverage passes would certify a checker that returns
    #  True unconditionally.  Each case below is a real drift, fed as doctored
    #  inputs, and each MUST be refused.  This is the discipline config._self_test
    #  uses: configurations that must be rejected, not only ones accepted.
    real = discover_module_gates()
    reg = {g["module"]: g["name"] for g in GATES}
    a_gated = next(m for m, n in reg.items() if real.get(m))
    cases = [
        ("a module with a gate that nothing runs",
         dict(discovered=real, registered={k: v for k, v in reg.items()
                                           if k != a_gated})),
        ("a new module with no gate and no reason",
         dict(discovered={**real, "femlib.brand_new": []}, registered=reg)),
        ("a gated module declared ungated instead",
         dict(discovered=real,
              registered={k: v for k, v in reg.items() if k != a_gated},
              ungated={**_UNGATED, a_gated: "claims to have no gate"})),
        ("a module in two categories at once",
         dict(discovered=real, registered=reg,
              ungated={**_UNGATED, a_gated: "also registered as a gate"})),
        ("a registry entry naming a module that is gone",
         dict(discovered=real, registered={**reg, "femlib.deleted": "ghost"})),
        ("a module whose source will not parse",
         dict(discovered={**real, "femlib.broken": ["<unparseable: SyntaxError>"]},
              registered=reg)),
    ]
    say("")
    say("  CONTROL -- coverage must REFUSE each of these:")
    for label, kwargs in cases:
        refused = not verify_registry_coverage(verbose=False, **kwargs)["passed"]
        say(f"    {'refused' if refused else 'ACCEPTED -- BUG':<16} {label}")
        ok = ok and refused

    say("\n" + "-" * 78)
    say(f"  >>> REGISTRY SELF-TEST {'PASSED' if ok else 'FAILED'} <<<")
    say("=" * 78)
    return dict(passed=bool(ok), report="\n".join(lines))


if __name__ == "__main__":
    sys.exit(0 if _self_test(verbose=True)["passed"] else 1)
