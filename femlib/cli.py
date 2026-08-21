# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.cli -- CONFIGURATION FRONT END DRIVING THE VALIDITY ORACLE
================================================================================

WHAT THIS IS FOR
----------------
The existing ``run_*.py`` scripts each hard-code one case.  That is right for a
benchmark whose configuration is part of its definition, and wrong for
exploration: it means trying a different element pair, formulation or physics
module requires editing Python.

This front end exposes the full option space on the command line and puts the
VALIDITY ORACLE at the entry point, so an inadmissible combination is refused
BEFORE any mesh is generated -- which is the difference between a two-line
explanation and a plausible wrong answer twenty minutes later.

    python -m femlib.cli --list                       what is available
    python -m femlib.cli --check --element P1 ...     validate, do not run
    python -m femlib.cli --explain penalty            why is this rejected?
    python -m femlib.cli --gates [--fast]             run the gates

WHY --check EXISTS AS A SEPARATE MODE
-------------------------------------
The oracle's value is educational as much as protective: every rejection carries
the reason and a citation.  ``--check`` makes that consultable on its own,
without committing to a run -- so the question "is Q1/Q1 with the mixed
formulation admissible, and why not?" is answered in a second rather than by
starting a solve and reading a traceback.

WHAT THIS DELIBERATELY DOES NOT DO
----------------------------------
It does not become a second implementation of the benchmark drivers.  Those own
their reference values and their comparison logic; duplicating that here would
create two places for a benchmark number to live, and they would drift.  ``--run``
therefore dispatches to the existing driver rather than reimplementing it, and
says so when a requested combination has no driver yet.

Author: Ali Malakouti Khah
================================================================================
"""

import argparse
import sys

from . import capabilities as _caps
from . import references as R
from .config import (RunConfig, NumericalMethod, Formulation, ElementPair,
                     ViscousOperator, StreamwiseEnds, FvmCoupling,
                     MeshType, Geometry,
                     TimeScheme, TurbulenceModel, PhysicsModule,
                     CouplingStrategy, LinearSolver, validate, report)


# =============================================================================
#  SECTION 1 -- ENUM PARSING
# =============================================================================
#  Enums are matched by their VALUE (the lowercase string), because that is what
#  a user would type and what the enum docstrings already use.  An unknown value
#  lists the permitted set rather than raising a bare KeyError: the point of the
#  front end is that a mistake teaches something.
# -----------------------------------------------------------------------------

_ENUMS = {
    #  ``method`` is first because it decides which of the rest are meaningful.
    "method": NumericalMethod,
    "formulation": Formulation,
    "element": ElementPair,
    "viscous_operator": ViscousOperator,
    "streamwise_ends": StreamwiseEnds,
    "fvm_coupling": FvmCoupling,
    "mesh_type": MeshType,
    "geometry": Geometry,
    "time_scheme": TimeScheme,
    "turbulence": TurbulenceModel,
    "coupling": CouplingStrategy,
    "linear_solver": LinearSolver,
    "physics": PhysicsModule,
}

#  Which method each option belongs to, for the --list annotation.  Read from the
#  capability registry rather than restated here: this file already learned that
#  lesson once, when it carried a hand-written list of eight gates beside
#  run.py's twenty-one and printed "8 of 8 passed" while omitting thirteen
#  modules.  One source of truth, consulted twice.
_OWNER = _caps.METHOD_SPECIFIC


def parse_enum(kind, text):
    """Resolve a string to an enum member, or raise with the permitted set."""
    enum_cls = _ENUMS[kind]
    want = str(text).strip().lower()
    for member in enum_cls:
        if member.value.lower() == want or member.name.lower() == want:
            return member
    options = ", ".join(m.value for m in enum_cls)
    raise SystemExit(f"error: unknown {kind} '{text}'.\n"
                     f"       permitted: {options}")


def list_options(method=None, stream=sys.stdout):
    """Print every enumerated choice, marked with what is actually implemented.

    THE ANNOTATION IS THE POINT.  This listing previously printed the enums bare,
    which told a user that ``vms_les``, ``ddes``, ``dynamic_smagorinsky``,
    ``sa_neg``, ``unstructured_quad``, ``gls``, ``vms``, ``projection``,
    ``crank_nicolson``, ``monolithic``, ``particles`` and ``Q2/P1dc`` were
    available.  None of them is.  A menu that lists twelve unimplemented options
    beside forty-nine implemented ones, with nothing to distinguish them, sends
    the user to discover the difference by running -- which for BDF2 is exactly
    how this project spent real time.

    Markers:
        (nothing)   available for the method shown
        PLANNED     specified, no solver.  ``--explain`` names the obstacle
        n/a <m>     a concept of the OTHER method; nothing to implement
    """
    methods = [method] if method else list(NumericalMethod)
    print("=" * 78, file=stream)
    head = "  AVAILABLE CHOICES"
    if method:
        head += f"   (method = {method.value})"
    else:
        head += "   (both methods; select one with --method)"
    print(head, file=stream)
    print("=" * 78, file=stream)

    n_planned = 0
    for kind, enum_cls in _ENUMS.items():
        owner = _OWNER.get(enum_cls)
        flag = f"  --{kind.replace('_', '-')}"
        if owner is not None:
            flag += f"   [{owner.value} only]"
        print(f"\n{flag}", file=stream)
        #  Where the group header already names the owning method, annotating
        #  every row with "n/a <other method>" repeats it once per line and
        #  buries the one marker that carries information. Only the methods this
        #  group can apply to are shown.
        relevant = [m for m in methods if owner is None or m is owner]
        if enum_cls is NumericalMethod:
            #  Annotating the method list with the methods it supports is
            #  circular. Both are implemented; the note says so once.
            for member in enum_cls:
                note = (_caps.capability(member).note or "").split(".")[0]
                print(f"      {member.value:<26} {note[:44]}", file=stream)
            continue
        for member in enum_cls:
            marks = []
            for m in relevant:
                if _caps.is_implemented(member, m):
                    marks.append(m.value if len(relevant) > 1 else "")
                else:
                    marks.append(f"PLANNED ({m.value})"
                                 if len(relevant) > 1 else "PLANNED")
            tag = " ".join(t for t in marks if t)
            if any("PLANNED" in t for t in marks):
                n_planned += 1
            print(f"      {member.value:<26} {tag}", file=stream)

    print(f"\n  {n_planned} option(s) marked PLANNED: specified and documented, "
          f"no solver yet.", file=stream)
    print(f"  'python -m femlib.capabilities' states the obstacle for each.",
          file=stream)
    print(f"  Bibliography: {len(R.REFS)} entries in "
          f"{len(R.CATEGORIES)} categories "
          f"(python -m femlib.references)", file=stream)
    print("=" * 78, file=stream)


# =============================================================================
#  SECTION 2 -- BUILDING A CONFIGURATION FROM ARGUMENTS
# =============================================================================

def build_config(args):
    """Turn parsed arguments into a RunConfig, resolving every enum."""
    physics = []
    for name in (args.physics or []):
        physics.append(parse_enum("physics", name))

    #  METHOD-SPECIFIC OPTIONS USE A SENTINEL DEFAULT, and the reason is a wart
    #  this front end had for one revision.  --element defaults to P2/P1 here
    #  (the good FEM choice) while RunConfig defaults to P1/P1, so an FVM run
    #  launched from this CLI carried an explicitly-set element pair it would
    #  never use -- and the oracle correctly warned about a setting the USER had
    #  never chosen.  Leaving the flag unset now means "unset", so the
    #  not-applicable warning fires exactly when the user did select something
    #  the chosen method cannot honour.
    method = parse_enum("method", args.method)
    given = {}
    if args.formulation is not None:
        given["formulation"] = parse_enum("formulation", args.formulation)
    if args.element is not None:
        given["element"] = parse_enum("element", args.element)
    if args.viscous_operator is not None:
        given["viscous_operator"] = parse_enum("viscous_operator",
                                               args.viscous_operator)
    if args.streamwise_ends is not None:
        given["streamwise_ends"] = parse_enum("streamwise_ends",
                                              args.streamwise_ends)
    if args.fvm_coupling is not None:
        given["fvm_coupling"] = parse_enum("fvm_coupling", args.fvm_coupling)
    #  Where the user said nothing, supply this method's sensible default rather
    #  than the dataclass's -- P2/P1 for FEM, because that is the pair whose
    #  benchmark numbers are recorded.
    if method is NumericalMethod.FEM:
        given.setdefault("formulation", Formulation.SUPG_PSPG)
        given.setdefault("element", ElementPair.P2_P1)

    return RunConfig(
        method=method,
        **given,
        mesh_type=parse_enum("mesh_type", args.mesh_type),
        geometry=parse_enum("geometry", args.geometry),
        time_scheme=parse_enum("time_scheme", args.time_scheme),
        turbulence=parse_enum("turbulence", args.turbulence),
        coupling=parse_enum("coupling", args.coupling),
        linear_solver=parse_enum("linear_solver", args.linear_solver),
        physics=physics,
        mesh_size=args.mesh_size,
        refine=args.refine,
        reynolds=args.re,
        tau_scale=args.tau_scale,
        mass_ratio=args.mass_ratio,
        damping_ratio=args.damping_ratio,
        reduced_velocity=args.reduced_velocity,
        fsi_coupling=args.fsi_coupling,
        magnetic_reynolds=args.magnetic_reynolds,
        dt=args.dt,
        t_end=args.t_end,
        outdir=args.outdir,
        verbose=not args.quiet,
    )


def check_config(cfg, stream=sys.stdout):
    """Validate WITHOUT running.  Returns the exit code the CLI should use.

    Deliberately uses ``raise_on_error=False`` and prints the full report rather
    than letting an exception escape: the user asked to be TOLD what is wrong,
    and a traceback answers a different question.
    """
    issues = validate(cfg, raise_on_error=False)
    print(report(cfg, issues), file=stream)
    n_err = sum(1 for i in issues if i.severity == "error")
    return 1 if n_err else 0


def explain(topic, stream=sys.stdout):
    """Show every oracle rule mentioning a topic, with its citation.

    The oracle already carries a reason and a reference for every rule; this
    exposes them by keyword so the rules are browsable as documentation rather
    than only reachable by tripping over them.
    """
    from . import config as _cfg
    #  Match on a normalised form: rule FUNCTIONS use underscores
    #  (_rule_fsi_added_mass) while their REPORTED ids use hyphens
    #  (fsi/added-mass), and a user will type whichever they last saw.  Without
    #  this, '--explain added-mass' silently found nothing while the hint text
    #  advertised exactly that term.
    key = str(topic).strip().lower().replace("-", "_").replace("/", "_")

    def _norm(text):
        return text.lower().replace("-", "_").replace("/", "_")

    print("=" * 78, file=stream)
    print(f"  ORACLE RULES MENTIONING '{topic}'", file=stream)
    print("=" * 78, file=stream)

    found = 0
    for rule in _cfg._RULES:
        doc = (rule.__doc__ or "").strip()
        name = rule.__name__
        if key in _norm(name) or key in _norm(doc):
            found += 1
            print(f"\n  {name}", file=stream)
            for line in doc.splitlines():
                print(f"      {line.rstrip()}", file=stream)
    if not found:
        print(f"\n  no rule mentions '{topic}'.", file=stream)
        print(f"  try: penalty, inf-sup, les, turbulence, multiphase, fsi, "
              f"added-mass, mhd, adjoint, shedding, dissipation", file=stream)
    else:
        print(f"\n  {found} rule(s) of {len(_cfg._RULES)}.", file=stream)
    print("=" * 78, file=stream)
    return 0


def run_gates(stream=sys.stdout, fast_only=False):
    """Run the self-verifying gates from the shared registry and summarise.

    THIS FUNCTION USED TO KEEP ITS OWN LIST, and that is the whole story of
    :mod:`femlib.gates`.  It named 8 modules while ``run.py`` named 21, so
    thirteen -- both finite-volume modules, the whole front end, every
    multiphase and turbulence module -- were absent from the summary that a
    script would check.  It still printed a confident "8 of 8 gates passed".

    A single hand-maintained list drifts; two of them drift apart.  The table
    now lives in :mod:`femlib.gates`, which also refuses to pass unless every
    module in the package is registered, benchmarked, or declared ungated with
    a written reason -- so this summary cannot silently shrink again.
    """
    from . import gates as G

    selected = [g for g in G.GATES if not (fast_only and g["slow"])]
    print("=" * 78, file=stream)
    print(f"  GATES  ({'fast only' if fast_only else 'all'} -- "
          f"{len(selected)} of {len(G.GATES)})", file=stream)
    print("=" * 78, file=stream)

    failed, errors, drift = 0, [], []
    for g in selected:
        ok, status, dt, exc = G.run_gate(g, verbose=False)
        if not ok:
            failed += 1
            errors.append((g["name"], status, exc))
        #  Same stale-`secs` check as run.py's table, from the same shared rule
        #  in femlib.gates -- see runtime_drift() for why it is not inlined here.
        d = G.runtime_drift(g, dt)
        if d:
            drift.append(d)
        print(f"    {status:<6} {g['name']:<14} {dt:6.1f} s   {g['what']}",
              file=stream)
    for name, status, exc in errors:
        print(f"    {name}: {status}: {exc!r}", file=stream)
    for line in G.drift_lines(drift):
        print(line, file=stream)

    print("=" * 78, file=stream)
    print(f"  {len(selected) - failed} of {len(selected)} gates passed",
          file=stream)
    skipped = [g for g in G.GATES if g["slow"]]
    if fast_only and skipped:
        print("  --fast skipped "
              + ", ".join(f"{g['name']} (~{g['secs']:.0f} s)" for g in skipped)
              + ";  drop --fast to include them", file=stream)
    #  Named, not silently omitted: a summary that implies full coverage while
    #  leaving out the expensive checks is the comfortable half-truth this
    #  project avoids.
    print("  not covered here, by design:", file=stream)
    print("    python run.py bench mms         convergence study", file=stream)
    print("    python run.py bench shedding    ~50 min", file=stream)
    print("    python run.py bench channel     log law vs DNS", file=stream)
    print("=" * 78, file=stream)
    return 1 if failed else 0


# =============================================================================
#  SECTION 3 -- ENTRY POINT
# =============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m femlib.cli",
        description="Configure and validate a UnifiedSolver run. The validity "
                    "oracle runs first, so an inadmissible combination is "
                    "refused before any mesh is built.")

    mode = ap.add_argument_group("modes")
    mode.add_argument("--list", action="store_true",
                      help="list every available choice and exit")
    mode.add_argument("--check", action="store_true",
                      help="validate the configuration and exit without running")
    mode.add_argument("--explain", metavar="TOPIC",
                      help="show oracle rules mentioning TOPIC (e.g. inf-sup)")
    mode.add_argument("--gates", action="store_true",
                      help="run every self-verifying gate from the shared "
                           "registry (femlib/gates.py)")
    mode.add_argument("--fast", action="store_true",
                      help="with --gates, skip the gates whose MEASURED "
                           "runtime is over femlib.gates.SLOW_SECONDS")

    meth = ap.add_argument_group(
        "numerical method",
        "The first choice: it decides which of the options below are "
        "meaningful. --list annotates each one accordingly.")
    meth.add_argument("--method", default="fem",
                      help="fem (nodes, elements) or fvm (cell centres, faces)")

    disc = ap.add_argument_group("discretisation",
                                 "formulation and element are FEM-only; "
                                 "fvm-coupling is FVM-only")
    #  default=None means "the user said nothing"; see build_config.
    disc.add_argument("--formulation", default=None,
                      help="FEM only; default supg_pspg")
    disc.add_argument("--element", default=None,
                      help="FEM only; default P2/P1")
    disc.add_argument("--viscous-operator", dest="viscous_operator",
                      default=None,
                      help="FEM only; laplacian or stress_divergence. The two "
                           "are identical for constant mu and DIFFERENT "
                           "equations when mu varies -- the oracle refuses "
                           "laplacian with a closure or an interface")
    disc.add_argument("--streamwise-ends", dest="streamwise_ends",
                      default=None,
                      help="FEM only; inflow_outflow, traction_free or "
                           "periodic. A fully-developed channel IS periodic; "
                           "the other two invent a boundary there")
    disc.add_argument("--fvm-coupling", dest="fvm_coupling", default=None,
                      help="FVM only; pressure-velocity coupling, default simple")
    disc.add_argument("--mesh-type", dest="mesh_type",
                      default="unstructured_tri")
    disc.add_argument("--geometry", default="cylinder_channel")
    disc.add_argument("--mesh-size", dest="mesh_size", type=float, default=0.02)
    disc.add_argument("--refine", type=float, default=1.0)
    disc.add_argument("--tau-scale", dest="tau_scale", type=float, default=1.0)

    phys = ap.add_argument_group("physics")
    phys.add_argument("--re", type=float, default=100.0)
    phys.add_argument("--turbulence", default="none")
    phys.add_argument("--physics", nargs="*", default=None,
                      help="physics modules, e.g. --physics fsi porous")
    phys.add_argument("--coupling", default="segregated")
    phys.add_argument("--mass-ratio", dest="mass_ratio", type=float,
                      default=10.0)
    phys.add_argument("--damping-ratio", dest="damping_ratio", type=float,
                      default=0.01)
    phys.add_argument("--reduced-velocity", dest="reduced_velocity",
                      type=float, default=5.0)
    phys.add_argument("--fsi-coupling", dest="fsi_coupling", default="aitken",
                      choices=["aitken", "explicit"])
    phys.add_argument("--magnetic-reynolds", dest="magnetic_reynolds",
                      type=float, default=1.0e-3)

    time = ap.add_argument_group("time")
    time.add_argument("--time-scheme", dest="time_scheme", default="steady")
    time.add_argument("--dt", type=float, default=0.01)
    time.add_argument("--t-end", dest="t_end", type=float, default=1.0)

    misc = ap.add_argument_group("misc")
    misc.add_argument("--linear-solver", dest="linear_solver",
                      default="spsolve")
    misc.add_argument("--outdir", default="results")
    misc.add_argument("--quiet", action="store_true")

    args = ap.parse_args(argv)

    if args.list:
        #  If the user named a method, narrow the listing to it; otherwise show
        #  both, annotated, so the parity gap between the two paths is visible
        #  rather than something to be inferred by running each.
        chose_method = any(a.startswith("--method") for a in (argv or sys.argv[1:]))
        list_options(parse_enum("method", args.method) if chose_method else None)
        return 0
    if args.explain:
        return explain(args.explain)
    if args.gates:
        return run_gates(fast_only=args.fast)

    cfg = build_config(args)
    code = check_config(cfg)
    if args.check:
        return code
    if code:
        print("\nrefusing to run an inadmissible configuration.",
              file=sys.stderr)
        return code

    #  Deliberately NOT a second implementation of the benchmark drivers --
    #  see the module docstring.
    print("\nconfiguration is admissible.\n"
          "This front end validates and explains; to SOLVE, use the driver "
          "that owns the case and its reference values:\n"
          "    python run_cylinder.py     Schafer-Turek cylinder\n"
          "    python run_channel.py      turbulent channel / log law\n"
          "    python run_bubble.py       Hysing rising bubble\n"
          "    python -m femlib.verification.shedding    unsteady 2D-2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
