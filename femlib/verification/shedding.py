# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.verification.shedding -- VORTEX-SHEDDING GATE (SCHAFER-TUREK 2D-2)
================================================================================

WHAT THIS IS FOR
----------------
The gate any UNSTEADY computation must pass before its output is quoted, and
specifically the prerequisite for vortex-induced vibration: a VIV amplitude is
meaningless unless the solver first reproduces the shedding of a FIXED cylinder.

It solves the Schafer-Turek 2D-2 benchmark [SchaferTurek96] -- laminar flow
past a circular cylinder in a channel at Re = 100 -- and measures the saturated
limit cycle against the maintained FeatFlow reference values (Level 6,
k = 1/200):

    St        0.30188        shedding frequency, f D / U_mean
    C_D max   3.2200         PEAK drag coefficient over a period
    C_L max   0.9859         peak lift coefficient
    C_L mean  -0.0173        (max+min)/2 -- the asymmetry, a sharp extra check

Note the MAX convention on both force coefficients, and that the benchmark's
"mean" and "amp" are (max+min)/2 and (max-min) -- not the obvious definitions.
See SECTION 1, which also records that two of these three were remembered WRONG
before being checked.

Re is built on the MEAN inflow and the cylinder DIAMETER.  The geometry adopts
the benchmark's own scaling (see ``mesh.geometry_def``), so C_D, C_L and St are
directly comparable with no rescaling.  A pressure difference would NOT be --
it is dimensional and scales as rho U^2.

WHY A LIMIT CYCLE IS A GOOD TEST
--------------------------------
The shedding frequency is an OUTPUT of the Navier-Stokes solution, not an input.
Nothing in the discretisation is tuned to produce 0.3.  It emerges from the
balance between the growth of the wake instability and its nonlinear saturation,
so it tests the convective operator, the time integrator, the mesh resolution in
the wake and the force integration JOINTLY.  A steady benchmark (2D-1, Re = 20)
exercises none of the unsteady machinery -- which is exactly why passing it, as
this project already had, said nothing about whether the solver could shed.

WHAT WENT WRONG THE FIRST TIME, AND WHY THIS MODULE IS SHAPED THIS WAY
----------------------------------------------------------------------
The first several attempts all reported a STEADY wake at Re = 100, which is
wrong: the flow is linearly unstable and must shed.  Three physically plausible
causes were investigated, each with supporting arithmetic, and ALL THREE WERE
WRONG:

  1.  BACKWARD-EULER DAMPING.  BE's amplitude decay is -2 pi^2 / N per
      oscillation period (-0.327 at N = 60), which very nearly cancels the
      physical growth rate of about +0.33.  The arithmetic is correct and was
      confirmed numerically; BDF2 (186x less damping) was implemented because of
      it and is worth having.  It was NOT why the wake stayed steady.
  2.  SUPG ARTIFICIAL DIFFUSION.  The estimate nu_art/nu ~ 2.6 is an UPPER
      BOUND, not literal added viscosity -- SUPG is residual-based and therefore
      consistent, vanishing on the exact solution.  Setting tau = 0 did not by
      itself produce shedding.
  3.  MESH UNDER-RESOLUTION as a blocker.  h = 0.03 sheds perfectly well.

The actual cause was the TEST HARNESS, with two independent defects either of
which alone fakes a steady wake:

  *   NO SEED.  A run started from rest must grow the instability out of
      round-off.  At sigma*T ~ 0.2 that takes 60+ shedding periods.
  *   TOO SHORT.  Twelve to twenty-two periods is marginal even when seeded.

Hence the two non-negotiable features below.  ``seed_amplitude`` defaults to a
FINITE perturbation, and ``run_to_saturation`` reports the lift envelope EVERY
period with its period-on-period ratio, rather than a single verdict at the end.
That per-period ratio column is what made the answer obvious in three minutes
after hours of end-of-run verdicts had read "steady".

The general lesson, which is sharper than "test the harness": every wrong
hypothesis above was plausible AND had confirming arithmetic.  A believable
mechanism with a correct calculation behind it is still not evidence that the
mechanism is the one operating.

ON ATTRIBUTING A REMAINING GAP
------------------------------
Numerical damping and wake under-resolution move St, C_D and C_L in the SAME
direction -- all downward.  The saturated amplitude sits where nonlinear
saturation balances the NET growth rate, so temporal error depresses it exactly
as spatial error does.  A refinement study in h alone therefore cannot attribute
a benchmark gap to the mesh, and both refinements are reported side by side.

References
----------
[SchaferTurek96]  the 2D-2 benchmark definition, the max/mean/amp conventions,
                  and the FeatFlow reference values this gate is judged against
[Gresho90]        BDF2, and why a first-order scheme's numerical damping can
                  cancel a physical growth rate outright
[Jansen00]        generalised-alpha, the tunable-damping alternative
[Williamson04]    the physics of the cylinder wake: the Re ~ 47 onset of
                  shedding, and the Strouhal-Reynolds relation
[Roache02]        the refinement methodology used to separate spatial from
                  temporal error

Author: Ali Malakouti Khah
================================================================================
"""

import time

import numpy as np

from ..fem import assembly as asm
from ..fem import elements as el
from ..fem import mesh as meshmod
from ..fem import solver as slv
from ..config import Formulation, Geometry, MeshType


# =============================================================================
#  SECTION 1 -- BENCHMARK REFERENCE DATA
# =============================================================================
#  Schafer & Turek (1996) [SchaferTurek96], test case 2D-2: UNSTEADY laminar
#  flow, Re = 100.  The maintained FeatFlow benchmark page (DFG benchmark
#  2D-2, computed Q2/P1disc + Crank-Nicolson) [SchaferTurek96] is the
#  reference for this case.
#
#  VERIFIED 2026-08-10 against the FeatFlow benchmark page (the maintained
#  reference for this case, computed Q2/P1disc + Crank-Nicolson, Level 6,
#  k = 1/200), NOT from memory.  The earlier values in this file WERE from
#  memory and two of the three were wrong:
#
#      quantity     remembered        actual (Lv6)   verdict
#      max(C_D)     3.2200-3.2400     3.2200         band invented; 3.22 is the
#                                                    VALUE, not a lower bound
#      max(C_L)     0.9900-1.0100     0.9859         band was too HIGH
#      St           0.2950-0.3050     0.30188        remembered band was fine
#
#  Getting max(C_L) wrong by +0.5% inflated this solver's apparent lift deficit.
#  A gate is only as good as its reference data.
#
#  DEFINITIONS, which are the benchmark's own and are NOT the obvious ones:
#      amp  = max - min                 (NOT (max-min)/2)
#      mean = (max + min)/2             (NOT the time average)
#      St   = f D / U_mean,  U_mean = 1.0, L = D = 0.1, nu = 0.001
#  The C_D convention is the MAX over a shedding period, not the period mean.
#
#  The reference itself moves with refinement -- max(C_D) runs 3.1624 -> 3.2200
#  across Levels 3-6 -- so a tolerance tighter than about 0.5% would be judging
#  this solver against a number the reference has not itself converged to that
#  precision.  ``TOL`` is set accordingly and stated rather than implied.
BENCHMARK_2D2 = {
    "Re": 100.0,
    "St": 0.30188,          # Lv6 k=1/200; spread over Lv3-6: 0.29411 - 0.30303
    "Cd_max": 3.2200,       # spread over Lv3-6: 3.1624 - 3.2200
    "Cl_max": 0.9859,       # spread over Lv3-6: 0.9805 - 0.9860
    "Cl_min": -1.0206,      # the signal is OFFSET: |min| > max, physically, as
                            # the cylinder sits 0.005 below mid-height
    "Cl_mean": -0.0173,     # (max+min)/2 -- a sharp test of the asymmetry
    "cycle_length": 0.33125,
    "source": "SchaferTurek96 / FeatFlow DFG benchmark 2D-2",
    "verified_against_paper": True,
    "TOL": 0.02,            # 2%: looser than the solver's own convergence, and
                            # honest about the reference's own level-to-level
                            # spread of ~1.8% in max(C_D) [SchaferTurek96]
}

#  Used only to size the time step and the seed before the true frequency is
#  known.  The MEASURED value replaces it everywhere downstream, so an error
#  here costs efficiency, never correctness.
ST_ESTIMATE = 0.30


# =============================================================================
#  SECTION 2 -- FREQUENCY AND ENVELOPE MEASUREMENT
# =============================================================================

def strouhal_from_signal(signal, dt, u_ref, l_ref, method="both"):
    """Shedding Strouhal number from a lift history.

    Two independent estimators are computed and BOTH returned, because they fail
    differently: zero crossings are insensitive to spectral leakage but need a
    clean mean removal, while the FFT peak is robust to a drifting mean but is
    quantised by the frequency bin unless refined.  Agreement between them is
    the evidence that the measurement is trustworthy; a disagreement means the
    signal is not yet a clean limit cycle.

    The FFT peak is refined by parabolic interpolation on the three samples
    around the maximum, which removes the 1/(N dt) bin quantisation -- without
    it the measured St is discretised far more coarsely than the difference
    being resolved against the benchmark band.
    """
    s = np.asarray(signal, float)
    s = s - s.mean()
    out = {}

    if method in ("both", "zero"):
        zc = [i + s[i] / (s[i] - s[i + 1]) for i in range(len(s) - 1)
              if s[i] < 0.0 <= s[i + 1]]
        if len(zc) >= 2:
            T = float(np.mean(np.diff(zc)) * dt)
            out["St_zero"] = l_ref / (T * u_ref)
            out["f_zero"] = 1.0 / T
        else:
            out["St_zero"] = float("nan")
            out["f_zero"] = float("nan")

    if method in ("both", "fft"):
        w = np.hanning(len(s))
        S = np.abs(np.fft.rfft(s * w))
        f = np.fft.rfftfreq(len(s), dt)
        if len(S) > 3:
            k = int(np.argmax(S[1:])) + 1
            if 0 < k < len(S) - 1:
                a, b, c = S[k - 1], S[k], S[k + 1]
                denom = a - 2.0 * b + c
                shift = 0.5 * (a - c) / denom if denom != 0.0 else 0.0
            else:
                shift = 0.0
            f_pk = f[k] + shift * (f[1] - f[0])
            out["St_fft"] = f_pk * l_ref / u_ref
            out["f_fft"] = f_pk
        else:
            out["St_fft"] = float("nan")
            out["f_fft"] = float("nan")

    if "St_zero" in out and "St_fft" in out:
        a, b = out["St_zero"], out["St_fft"]
        out["St"] = float(np.nanmean([a, b]))
        out["St_spread"] = float(abs(a - b) / abs(out["St"])) \
            if out["St"] else float("nan")
    return out


# =============================================================================
#  SECTION 3 -- THE RUN ITSELF
# =============================================================================

def seeded_field(maps, u_ref, amplitude=0.05, seed=20260810):
    """A rest field with a finite TRANSVERSE perturbation.

    THE SEED IS NOT OPTIONAL, and this is the module's central lesson.  Starting
    from rest leaves the shedding instability to grow out of round-off, which at
    a growth rate of sigma*T ~ 0.2 per period takes 60+ periods -- far beyond any
    run length anybody chooses by eye.  Every early "the wake is steady" result
    in this project came from exactly that.

    Only the v component is seeded: the instability is antisymmetric, so a
    transverse perturbation projects onto it directly, whereas a streamwise one
    mostly excites the symmetric (decaying) modes and wastes the amplitude.

    ``amplitude`` is a fraction of the reference speed.  The default 0.05 is
    deliberately LARGE -- it puts the limit cycle only ~1.5 decades away, so even
    a slow instability (sigma*T ~ 0.1) is unmistakable inside 30 periods.  The
    saturated state is an attractor and does not remember the seed, which is
    checkable: two different seeds must give the same limit cycle.
    """
    rng = np.random.default_rng(seed)
    u = np.zeros(maps.n_dofs)
    nv = maps.n_vel_dofs
    idx = np.arange(1, nv, 2)
    u[idx] = amplitude * u_ref * rng.standard_normal(idx.size)
    return u


def run_to_saturation(mesh, maps, bc, mu, rho, u_ref, l_ref, dt,
                      n_step_per_period, max_periods=30,
                      seed_amplitude=0.05, seed=20260810,
                      tau_scale=0.0, scheme="bdf2",
                      saturation_tol=0.002, min_periods=10,
                      u_init=None, u_init_prev=None, verbose=True):
    """March until the lift limit cycle saturates; return its history.

    Saturation is declared when the period-on-period ratio of the lift envelope
    sits within ``saturation_tol`` of 1.0, after at least ``min_periods``.
    Reporting that ratio EVERY period is the other half of this module's lesson:
    a single end-of-run verdict cannot distinguish "steady" from "still growing",
    and those demand opposite responses (change the discretisation, or just wait).

    tau_scale defaults to 0.0 because P2/P1 is Taylor-Hood -- inf-sup stable, so
    PSPG is not needed for pressure, and SUPG is not needed for convection once
    the wake is resolved.  It is exposed rather than hard-coded so its effect
    stays measurable.

    ``u_init``/``u_init_prev`` warm-start from a saved developed state, which
    skips the ~14 periods of growth; the two-level start is what BDF2 needs to
    avoid falling back to a first-order step.
    """
    if u_init is None:
        u = seeded_field(maps, u_ref, seed_amplitude, seed)
        u_prev = None
    else:
        u = np.array(u_init, dtype=float).copy()
        u_prev = None if u_init_prev is None \
            else np.array(u_init_prev, dtype=float).copy()

    cl_all, cd_all = [], []
    prev_pp, saturated_at = None, None
    t0 = time.time()

    if verbose:
        print(f"  {'period':>7} {'Cl_pp':>10} {'ratio':>8} {'Cd_mean':>9}",
              flush=True)

    for per in range(1, max_periods + 1):
        cl_p, cd_p = [], []
        for _ in range(n_step_per_period):
            u_new, _ = slv.transient_momentum_step(
                mesh, maps, u, mu, rho, Formulation.SUPG_PSPG, bc, dt,
                max_sub=3, tol=1e-9, tau_scale=tau_scale,
                u_nm1=u_prev, scheme=scheme)
            u_prev, u = u, u_new
            p = slv.recover_pressure(mesh, maps, u, mu, Formulation.SUPG_PSPG)
            f = slv.body_force_traction(mesh, maps, u, p, mu, body_set="hole")
            c = slv.force_coefficients(f["Fx"], f["Fy"], rho, u_ref, l_ref)
            cl_p.append(c["Cl"])
            cd_p.append(c["Cd"])

        cl_p = np.array(cl_p)
        cd_p = np.array(cd_p)
        cl_all.append(cl_p)
        cd_all.append(cd_p)
        pp = float(cl_p.max() - cl_p.min())
        ratio = pp / prev_pp if prev_pp else float("nan")
        prev_pp = max(pp, 1e-300)

        if verbose:
            r = f"{ratio:8.3f}" if ratio == ratio else f"{'--':>8}"
            print(f"  {per:7d} {pp:10.5f} {r} {cd_p.mean():9.4f}", flush=True)

        if (per >= min_periods and ratio == ratio
                and abs(ratio - 1.0) < saturation_tol):
            saturated_at = per
            if verbose:
                print(f"  saturated at period {per}", flush=True)
            break

    return dict(
        cl=np.concatenate(cl_all), cd=np.concatenate(cd_all),
        u=u, u_prev=u_prev, periods_run=len(cl_all),
        saturated_at=saturated_at, saturated=saturated_at is not None,
        n_step_per_period=n_step_per_period, dt=dt,
        wall_time=time.time() - t0)


def measure(res, u_ref, l_ref, n_tail_periods=8):
    """Reduce a saturated history to the three benchmark quantities.

    EIGHT tail periods, not four.  The two frequency estimators do not fail the
    same way: zero crossings are exact on a clean limit cycle regardless of
    window length, while the windowed FFT suffers spectral leakage when the
    window holds a non-integer number of periods.  Measured on a real saturated
    history, the two agree to 1.37% over 4 periods, 0.71% over 6 and 0.35% over
    8, with the zero-crossing value pinned at 0.2794 throughout -- i.e. the
    entire drift is the FFT converging toward it.  Taking the shorter window
    would make a clean limit cycle look SUSPECT under the spread check for a
    reason that has nothing to do with the flow.
    """
    n = res["n_step_per_period"] * n_tail_periods
    n = min(n, len(res["cl"]))
    cl, cd = res["cl"][-n:], res["cd"][-n:]
    out = strouhal_from_signal(cl, res["dt"], u_ref, l_ref)
    out.update(
        Cd_mean=float(cd.mean()), Cd_max=float(cd.max()),
        Cl_max=float(cl.max()), Cl_min=float(cl.min()),
        Cl_amplitude=float((cl.max() - cl.min()) / 2.0),
        saturated=bool(res["saturated"]),
        periods_run=int(res["periods_run"]),
        n_step_per_period=int(res["n_step_per_period"]),
    )
    return out


# =============================================================================
#  SECTION 4 -- THE GATE
# =============================================================================

def shedding_gate(h_target=0.02, n_step_per_period=120, max_periods=30,
                  element="P2", tau_scale=0.0, scheme="bdf2",
                  seed_amplitude=0.05, verbose=True):
    """Run the Schafer-Turek 2D-2 case and compare against published values.

    The defaults are the SETTLED ones, not the cheapest: h and dt both refined
    to where the measured quantities stop moving.  A coarser run is legitimate
    for a smoke test but must not be quoted as a benchmark comparison.
    """
    geom = meshmod.geometry_def(Geometry.CYLINDER_CHANNEL)
    mesh = meshmod.generate(Geometry.CYLINDER_CHANNEL,
                            MeshType.UNSTRUCTURED_TRI, element,
                            h_target=h_target, verbose=False)
    p_el = el.ELEMENTS["P1"]
    maps = asm.AssemblyMaps(mesh, pressure_element=p_el)
    bc = asm.velocity_bcs(mesh, maps, geom=geom)

    rho = 1.0
    U, D = geom.u_mean, geom.char_length
    mu = rho * U * D / BENCHMARK_2D2["Re"]
    T_est = D / (ST_ESTIMATE * U)
    dt = T_est / n_step_per_period

    if verbose:
        print("=" * 78)
        print("  VORTEX SHEDDING GATE -- SCHAFER-TUREK 2D-2  (Re = 100)")
        print("=" * 78)
        print(f"  element {element}/P1   h = {h_target}   dofs = {maps.n_dofs}"
              f"   hole nodes = {int(mesh.sets['hole'].sum())}")
        print(f"  U = {U:g}  D = {D:g}  mu = {mu:.4e}   "
              f"dt = {dt:.6f}  ({n_step_per_period}/period)")
        print(f"  scheme = {scheme}   tau_scale = {tau_scale:g}   "
              f"seed = {seed_amplitude:g} U")
        print("-" * 78)

    res = run_to_saturation(mesh, maps, bc, mu, rho, U, D, dt,
                            n_step_per_period, max_periods=max_periods,
                            seed_amplitude=seed_amplitude,
                            tau_scale=tau_scale, scheme=scheme,
                            verbose=verbose)
    m = measure(res, U, D)
    m["h_target"] = h_target
    m["dofs"] = int(maps.n_dofs)
    m["wall_time"] = res["wall_time"]

    b = BENCHMARK_2D2
    tol = b["TOL"]
    m["Cl_bench_mean"] = 0.5 * (m["Cl_max"] + m["Cl_min"])   # benchmark's mean
    m["Cl_bench_amp"] = m["Cl_max"] - m["Cl_min"]            # benchmark's amp
    m["dev_St"] = (m["St"] - b["St"]) / b["St"]
    m["dev_Cd"] = (m["Cd_max"] - b["Cd_max"]) / b["Cd_max"]
    m["dev_Cl"] = (m["Cl_max"] - b["Cl_max"]) / b["Cl_max"]
    m["dev_Cl_mean"] = (m["Cl_bench_mean"] - b["Cl_mean"]) / abs(b["Cl_mean"])
    m["St_ok"] = bool(abs(m["dev_St"]) <= tol)
    m["Cd_ok"] = bool(abs(m["dev_Cd"]) <= tol)
    m["Cl_ok"] = bool(abs(m["dev_Cl"]) <= tol)
    #  Sheds at all?  Reported separately from benchmark agreement, because
    #  they are different claims: a solver can shed convincingly and still be
    #  under-resolved, and saying so is more useful than one merged verdict.
    m["sheds"] = bool(m["Cl_amplitude"] > 0.3 and res["saturated"])
    m["passed"] = bool(m["St_ok"] and m["Cd_ok"] and m["Cl_ok"]
                       and res["saturated"])
    if verbose:
        report(m)
    return m


def _band(lo, hi, val):
    """Signed relative deviation from the nearer edge of a reference band."""
    if val < lo:
        return (val - lo) / lo
    if val > hi:
        return (val - hi) / hi
    return 0.0


def report(m, verbose=True):
    """Printable verdict for one shedding run."""
    b = BENCHMARK_2D2
    lines = ["-" * 78]
    lines.append("  LIMIT CYCLE")
    lines.append(f"    saturated              : {m['saturated']}"
                 f"   (after {m['periods_run']} periods)")
    lines.append(f"    sheds                  : {m['sheds']}"
                 f"   [{'OK' if m['sheds'] else 'FAIL -- steady wake'}]")
    lines.append(f"    C_L amplitude          : {m['Cl_amplitude']:.4f}"
                 f"   (min {m['Cl_min']:+.4f}, max {m['Cl_max']:+.4f})")
    lines.append("  FREQUENCY -- two independent estimators")
    lines.append(f"    zero crossings         : St = {m['St_zero']:.4f}"
                 f"   (the reliable one; exact on a clean limit cycle)")
    lines.append(f"    FFT peak (refined)     : St = {m['St_fft']:.4f}"
                 f"   (leakage-limited on a short window)")
    lines.append(f"    spread between them    : {m['St_spread']:.2%}"
                 f"   [{'OK' if m['St_spread'] < 0.01 else 'SUSPECT -- lengthen the window or the run'}]")
    lines.append(f"  AGAINST [{b['source']}] 2D-2"
                 f"{'' if b.get('verified_against_paper') else '   (!! reference values UNVERIFIED against the paper)'}")
    lines.append(f"    period-mean C_D = {m['Cd_mean']:.4f}  "
                 f"(context only; the benchmark compares the MAX)")
    lines.append(f"    {'quantity':<14}{'computed':>11}{'reference':>12}"
                 f"{'deviation':>12}")
    for name, val, ref, ok in (
            ("St", m["St"], b["St"], m["St_ok"]),
            ("C_D max", m["Cd_max"], b["Cd_max"], m["Cd_ok"]),
            ("C_L max", m["Cl_max"], b["Cl_max"], m["Cl_ok"])):
        lines.append(f"    {name:<14}{val:>11.4f}{ref:>12.4f}"
                     f"{(val-ref)/ref:>11.2%}   [{'OK' if ok else 'OUT'}]")
    #  Not gated, but the sharpest single number here: the lift OFFSET.  It is
    #  a pure geometry/asymmetry effect (the cylinder sits 0.005 below
    #  mid-height), independent of the amplitude the solver may be losing.
    lines.append(f"    {'C_L mean':<14}{m['Cl_bench_mean']:>11.4f}"
                 f"{b['Cl_mean']:>12.4f}{m['dev_Cl_mean']:>11.2%}"
                 f"   (not gated; tests the ASYMMETRY)")
    lines.append("-" * 78)
    lines.append(f"  >>> SHEDDING GATE {'PASSED' if m['passed'] else 'FAILED'}"
                 f" <<<   ({m['wall_time']:.0f}s)")
    out = "\n".join(lines)
    if verbose:
        print(out)
    return out


if __name__ == "__main__":
    import sys
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    r = shedding_gate(h_target=h, n_step_per_period=n)
    sys.exit(0 if r["passed"] else 1)

