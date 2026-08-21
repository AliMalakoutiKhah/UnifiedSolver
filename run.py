#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 run.py -- UNIFIEDSOLVER USER INTERFACE
================================================================================

ONE COMMAND IN FRONT OF THE WHOLE SOLVER
----------------------------------------
Everything that can be run -- benchmark drivers, module verification gates,
the configuration oracle -- is reachable from here.  You never have to
remember which layer owns a check (a run_*.py script, femlib.verification, a
physics module) or what its invocation looks like:

    python run.py gates                    health check: PASS/FAIL table
    python run.py bench cylinder           the real benchmark suite

EXIT CODES
----------
    0   everything that was run passed
    1   a gate FAILED or ERRORED, or a benchmark exited nonzero
    2   usage error (unknown command or name)

COMMANDS
--------
    python run.py               GUIDED WIZARD: asks what to simulate, with
                                which method, then explains the model it is
                                about to run before running it.  With no
                                terminal attached it prints the full catalogue
                                instead of exiting silently.
    python run.py --help        this text
    python run.py list          catalogue of everything runnable, grouped
    python run.py gates [--fast]
                                every verification gate (~5 min).  --fast skips
                                the ones measured slow, currently vof alone,
                                and takes ~90 s.
    python run.py check <name>  one gate, full verbose output
    python run.py bench <name> [driver args...]
                                one benchmark; driver flags pass through
    python run.py validate [cfg args...]
                                oracle-check a configuration, do not run
    python run.py explain <topic>
                                explain a METHOD (fem, fvm), a MODEL
                                (k_omega_sst, level_set, ...), or an oracle
                                topic -- searched in that order
    python run.py results       where output is written, and what is there now
    python run.py clear_results [--yes]
                                delete every stored result.  Prints what would
                                go first, and refuses without a terminal
                                unless --yes is given.
    python run.py clear_all [--yes]
                                DELETE EVERY RESULT GENERATED SO FAR -- the
                                results directory AND any output that landed
                                inside the solver tree.  Same confirmation
                                discipline: what would go is printed first.

WHERE RESULTS GO
----------------
Outside the solver tree, in ``SolverResults/`` BESIDE the UnifiedSolver
directory rather than inside it.  Output is not source: keeping it out means a
results directory can be deleted wholesale without any chance of taking code
with it, and the solver tree stays clean.  ``python run.py results`` prints the
resolved path.

CLEARING RESULTS -- WHICH COMMAND
---------------------------------
    clear_results   empties SolverResults/.  That is where everything written
                    through ``results.path_for`` goes, so for a normal run this
                    is already everything.
    clear_all       the above, PLUS a sweep of the solver tree for output that
                    bypassed that convention -- an ad-hoc script's figure, or
                    the FSI warm-start cache, whose path its caller chooses.
                    Use this when the answer must be "there are no results
                    left anywhere".

Source is never at risk.  Only a fixed list of artifact extensions is matched
(.npz .vtk .vtu .csv .png .pdf .dat), directories are never removed by the
sweep, and ``docs/`` is skipped so the built manual PDF survives.

QUICK START -- IS THE SOLVER WORKING?
-------------------------------------
    python run.py gates            every module's own gate must say PASS
    python run.py bench cylinder   Schafer-Turek: C_D within 5% of 5.5793

Both must exit 0.  Then the remaining benchmarks, slowest last: bubble,
channel, shocktube, mms, shedding (~50 min -- plan for it).

NOTES
-----
* ``validate`` exits 1 when the configuration is inadmissible.  That is the
  oracle's answer, not a crash: an invalid combination is REFUSED before any
  mesh is built, and the report says why (see femlib/cli.py --check).
* ``bench shocktube`` and ``bench mms`` run in-process rather than as
  subprocesses, because those two entry points print their results but never
  sys.exit on failure -- a subprocess would report success for a failed gate.
* The gates table runs each module's OWN verification.  ``PASS`` means the
  gate returned True / passed=True / exit 0.  A gate that raises is ``ERROR``,
  which counts as a failure: silence is not a pass.
* Architecture: README.md.  Plan and phase evidence: ROADMAP.md, RESULTS_*.md.

Author: Ali Malakouti Khah
================================================================================
"""

import os
import subprocess
import sys
import time

# The package and the run_*.py drivers live beside this file; make them
# importable no matter where the user invokes run.py from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# =============================================================================
#  SECTION 1 -- GATE REGISTRY (imported, not defined here)
# =============================================================================
#  The registry used to live in this file, and femlib/cli.py kept a SECOND,
#  shorter copy that was never updated -- 8 entries against 21, silently
#  omitting thirteen modules.  The note in SECTION 2 below states the rule that
#  broke: duplicating something here creates two places for it to live.  It
#  applies to the table as much as to a benchmark number, so the table now lives
#  in femlib/gates.py and both front ends read it.
#
#  What this file still owns is PRESENTATION: the catalogue, the PASS/FAIL
#  table, and `check <name>`.
# -----------------------------------------------------------------------------

from femlib.gates import (            # noqa: E402  (after the sys.path fix above)
    GATES,
    SLOW_SECONDS,
    _module_gate,
    _status,                          # re-exported: tests and cli.py import it
    drift_lines,
    run_gate,
    runtime_drift,
)


# =============================================================================
#  SECTION 2 -- BENCHMARK REGISTRY
# =============================================================================
#  Benchmarks run as SUBPROCESSES with their own command lines: the run_*.py
#  drivers and femlib.verification.shedding own their reference values and
#  comparison logic, and duplicating them here would create two places for a
#  benchmark number to live (the cli.py rule, applied to this file too).
#  shocktube and mms are the exception -- their __main__ blocks never
#  sys.exit on failure, so their verdict can only be read in-process.
# -----------------------------------------------------------------------------

BENCHMARKS = [
    dict(name="cylinder", aliases=(), inproc=False,
         argv=lambda rest: [sys.executable, "run_cylinder.py", *rest],
         what="Schafer-Turek flow past a cylinder: C_D, delta-p, C_L",
         ref="Schafer & Turek (1996)",
         time="~1-2 min (steady)",
         args="[--element P2] [--formulation ...] [--h ...] [--re ...] "
              "[--study] [--compare] [--gmres]"),
    dict(name="channel", aliases=("loglaw",), inproc=False,
         argv=lambda rest: [sys.executable, "run_channel.py", *rest],
         what="turbulent channel log law: kappa recovered for each closure",
         ref="DNS 180/395/590; log law",
         time="minutes (--model all)",
         args="[--model mixing_length|sa|sst|all] [--re-tau 395] [--ny 48] "
              "[--nx 16] [--element P2] [--yplus 1.0]"),
    dict(name="bubble", aliases=("hysing",), inproc=False,
         argv=lambda rest: [sys.executable, "run_bubble.py", *rest],
         what="Hysing rising bubble: rise velocity, centre of mass",
         ref="Hysing et al. (2009)",
         time="longer (full run to T=3; --laplace is a quick check)",
         args="[--laplace] [--refine] [--h 0.025] [--dt 0.005] [--tend 3.0] "
              "[--eps-factor 0.5] [--reinit-steps 2]"),
    dict(name="shedding", aliases=("2d-2",), inproc=False,
         argv=lambda rest: [sys.executable, "-m",
                            "femlib.verification.shedding", *rest],
         what="unsteady vortex shedding, 2D-2: St, C_D max, C_L vs FeatFlow",
         ref="FeatFlow 2D-2",
         time="~50 min -- plan for it",
         args="[h_target=0.02] [n_step_per_period=120]   (positional)"),
    dict(name="shocktube", aliases=("sod",), inproc=True,
         run=_module_gate("femlib.verification.shocktube", ("_self_test",)),
         what="Sod shock tube: conservation 2.6e-15, L1(rho) order 0.82",
         ref="Sod (1978)",
         time="fast",
         args=""),
    dict(name="mms", aliases=(), inproc=True,
         run=_module_gate("femlib.verification.mms", ("_self_test",)),
         what="manufactured solutions: measured convergence orders",
         ref="Roache (2002)",
         time="minutes (convergence study)",
         args=""),
]


def _norm(text):
    """Normalise a command name for matching: case, hyphens, spaces ignored."""
    return text.strip().lower().replace("-", "").replace("_", "").replace(" ", "")


def _find(registry, text):
    """Resolve a name or alias to a registry entry, or None."""
    key = _norm(text)
    for entry in registry:
        if _norm(entry["name"]) == key or \
           any(_norm(a) == key for a in entry["aliases"]):
            return entry
    return None


# =============================================================================
#  SECTION 3 -- COMMANDS
# =============================================================================

def cmd_list(args, stream=sys.stdout):
    """Catalogue everything runnable, grouped by how it is invoked."""
    print("=" * 78, file=stream)
    print("  UNIFIEDSOLVER -- WHAT CAN BE RUN", file=stream)
    print("=" * 78, file=stream)

    print("\n  BENCHMARKS    python run.py bench <name> [driver args]",
          file=stream)
    for b in BENCHMARKS:
        print(f"    {b['name']:<11} {b['what']}", file=stream)
        print(f"                 ref {b['ref']}  |  {b['time']}", file=stream)

    print("\n  VERIFICATION GATES    python run.py gates / check <name>",
          file=stream)
    for g in GATES:
        #  The note comes from the entry's MEASURED runtime.  It used to be a
        #  hard-coded "(~2 min)" printed for any gate flagged slow, which was
        #  wrong twice over: the flag was hand-set and the figure was stale.
        note = f"  ({g['secs']:.0f} s)" if g["slow"] else ""
        print(f"    {g['name']:<14} {g['what']}{note}", file=stream)

    print("\n  CONFIGURATION", file=stream)
    print("    validate     oracle-check a configuration without running "
          "(exit 1 = inadmissible)", file=stream)
    print("    explain      which oracle rules mention a topic, and why",
          file=stream)
    print("    list         the full option space is also in "
          "`python -m femlib.cli --list`", file=stream)

    print("\n  REFERENCE BIBLIOGRAPHY", file=stream)
    print("    python -m femlib.references    annotated, 92 entries",
          file=stream)

    print("\n  NOTE: shocktube and mms run in-process because their __main__ "
          "blocks", file=stream)
    print("        never sys.exit on failure; the dispatcher reads their "
          "return value.", file=stream)
    print("=" * 78, file=stream)
    return 0


def cmd_gates(args, stream=sys.stdout):
    """Run every gate and print a PASS/FAIL table with elapsed times."""
    if args not in ([], ["--fast"]):
        print("run.py: gates takes no arguments except --fast",
              file=sys.stderr)
        return 2
    fast_only = "--fast" in args
    selected = [g for g in GATES if not (fast_only and g["slow"])]

    print("=" * 78, file=stream)
    print(f"  VERIFICATION GATES  ({'fast only' if fast_only else 'all'}"
          f" -- {len(selected)} of {len(GATES)})", file=stream)
    if not fast_only:
        slow = [g for g in GATES if g["slow"]]
        print(f"  --fast would skip {len(slow)} gate(s) over {SLOW_SECONDS:g} s: "
              + ", ".join(f"{g['name']} (~{g['secs']:.0f} s)" for g in slow),
              file=stream)
    print("=" * 78, file=stream)

    n_pass = 0
    errors = []
    drift = []
    for g in selected:
        ok, status, dt, exc = run_gate(g, verbose=False)
        n_pass += ok
        if status != "PASS":
            errors.append((g["name"], status, exc))
        #  DECLARED-vs-MEASURED DRIFT, FLAGGED RATHER THAN LEFT TO THE READER.
        #  The table already prints both numbers, and that was claimed to make a
        #  stale `secs` "visible on every run".  It did not: viscous_operator sat
        #  at a declared 4.9 s while measuring 579 s -- 107x -- through several
        #  full runs, because a human scanning 30 rows for PASS/FAIL does not
        #  diff two columns.  The consequence was not cosmetic: --fast skips on
        #  DECLARED time, so a ten-minute gate was in the fast set.  The rule
        #  lives in femlib.gates so cli.py's table applies the same one.
        d = runtime_drift(g, dt)
        if d:
            drift.append(d)
        print(f"    {status:<6} {g['name']:<14} {dt:6.1f} s   {g['what']}",
              file=stream)

    for name, status, exc in errors:
        print(f"    {name}: {status}: {exc!r}", file=stream)

    for line in drift_lines(drift):
        print(line, file=stream)

    failed = len(selected) - n_pass
    print("=" * 78, file=stream)
    print(f"  {n_pass} of {len(selected)} gates passed", file=stream)
    if fast_only:
        skipped = [g for g in GATES if g["slow"]]
        print("  (--fast skipped "
              + ", ".join(f"{g['name']} ~{g['secs']:.0f} s" for g in skipped)
              + ": run.py check <name> to run one)", file=stream)
    print("  not covered here: run.py bench shedding (~50 min) and",
          file=stream)
    print("                    run.py bench mms (convergence study)",
          file=stream)
    print("=" * 78, file=stream)
    return 0 if failed == 0 else 1


def cmd_check(args, stream=sys.stdout):
    """Run one gate with full verbose output."""
    if len(args) != 1:
        print("run.py: check needs exactly one gate name  (run.py list)",
              file=sys.stderr)
        return 2
    info = _find(GATES, args[0])
    if info is None:
        print(f"run.py: no gate named '{args[0]}'  (run.py list)",
              file=sys.stderr)
        return 2
    ok, status, dt, _ = run_gate(info, verbose=True)
    print(f"\n  >>> {info['name']}: {status} ({dt:.1f} s) <<<", file=stream)
    return 0 if ok else 1


def cmd_bench(args, stream=sys.stdout):
    """Run one benchmark.  Driver flags after the name pass straight through."""
    if not args:
        print("run.py: bench needs a benchmark name  (run.py list)",
              file=sys.stderr)
        return 2
    name, rest = args[0], args[1:]
    if name in ("list", "--list"):
        for b in BENCHMARKS:
            print(f"    {b['name']:<11} {b['what']}", file=stream)
        return 0
    info = _find(BENCHMARKS, name)
    if info is None:
        print(f"run.py: no benchmark named '{name}'  (run.py list)",
              file=sys.stderr)
        return 2

    print("=" * 78, file=stream)
    print(f"  BENCHMARK: {info['name']}", file=stream)
    print(f"  {info['what']}", file=stream)
    print(f"  reference: {info['ref']}   expected: {info['time']}",
          file=stream)
    if info["args"]:
        print(f"  args: python run.py bench {info['name']} {info['args']}",
              file=stream)
    print("=" * 78, file=stream)

    if info.get("inproc"):
        #  Verdict is read from the return value -- see the registry note.
        ok, status, dt, _ = run_gate(info, verbose=True)
        print(f"\n  >>> {info['name']}: {status} ({dt:.1f} s) <<<", file=stream)
        return 0 if ok else 1

    cmd = info["argv"](rest)
    #  Flush before handing the terminal to the child.  Python's stdout is
    #  block-buffered when redirected to a file or a pipe, while the subprocess
    #  writes straight to the file descriptor -- without this, the header above
    #  lands AFTER the driver's output in `python run.py bench cylinder > log`.
    stream.flush()
    sys.stdout.flush()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=SCRIPT_DIR)
    dt = time.perf_counter() - t0
    print("-" * 78, file=stream)
    if proc.returncode == 0:
        print(f"  {info['name']}: PASSED ({dt:.0f} s)", file=stream)
        return 0
    print(f"  {info['name']}: FAILED, exit code {proc.returncode}"
          f" ({dt:.0f} s)", file=stream)
    return 1


def _spawn(cli_args, stream=sys.stdout):
    """Run femlib.cli in a subprocess, flushing first so output stays ordered."""
    stream.flush()
    sys.stdout.flush()
    proc = subprocess.run([sys.executable, "-m", "femlib.cli", *cli_args],
                          cwd=SCRIPT_DIR)
    return proc.returncode


def cmd_validate(args, stream=sys.stdout):
    """Delegate to femlib.cli --check.  Exit 1 is the oracle's verdict."""
    return _spawn(["--check", *args], stream=stream)


def cmd_explain(args, stream=sys.stdout):
    """Explain a method, a model, or an oracle topic.

    Three namespaces are searched in order of specificity: discretisation
    METHODS (fem, fvm), physics MODELS (k_omega_sst, level_set, ...), then the
    oracle's RULES.  Methods and models come first because they are what a
    user reading the menu has just been offered; the rule text is the fallback
    for anything else.
    """
    if not args:
        from femlib import explain as explain_mod
        print("run.py: explain needs a topic. Available:\n", file=stream)
        print("  methods:  " + ", ".join(explain_mod.available_methods()),
              file=stream)
        print("  models :  " + ", ".join(explain_mod.available_models()),
              file=stream)
        print("\n  ...or any oracle topic, e.g. 'run.py explain inf-sup'",
              file=stream)
        return 2

    topic = " ".join(args)
    from femlib import explain as explain_mod
    key = topic.strip().lower().replace("-", "_").replace(" ", "_")

    if key in explain_mod.METHODS:
        print(explain_mod.describe_method(key), file=stream)
        return 0
    if key in explain_mod.MODELS:
        print(explain_mod.describe_model(key), file=stream)
        return 0
    #  Not a method or a model: hand it to the oracle, which searches its rule
    #  text.  Its own "no rule mentions X" message lists the topics it knows.
    return _spawn(["--explain", topic], stream=stream)


def cmd_results(args, stream=sys.stdout):
    """Report where results are written, and what is currently stored."""
    from femlib import results as results_mod
    print(results_mod.report(), file=stream)
    return 0


def cmd_clear_results(args, stream=sys.stdout):
    """Delete every stored result.  Asks first unless --yes is given."""
    from femlib import results as results_mod
    force = any(a in ("-y", "--yes", "--force") for a in args)
    return results_mod.clear_command(force=force, stream=stream)


def cmd_clear_all(args, stream=sys.stdout):
    """Delete EVERY result, including any that landed inside the solver tree.

    The difference from ``clear_results`` is scope, and it is worth stating
    plainly: ``clear_results`` empties the external results directory, which is
    where everything written through ``results.path_for`` goes.  ``clear_all``
    additionally sweeps result files that ended up among the SOURCE -- an
    ad-hoc script's figure, or the FSI warm-start cache, whose path its caller
    chooses.  After this command there are no results left anywhere.

    Source files are never at risk: only a fixed list of artifact extensions is
    matched, and docs/ is skipped so the built manual PDF survives.
    """
    from femlib import results as results_mod
    force = any(a in ("-y", "--yes", "--force") for a in args)
    return results_mod.clear_command(force=force, stream=stream,
                                     everything=True)


def _interactive():
    """`python run.py` with no command: the guided wizard.

    THIS USED TO BE A BARE REPL, and it had a failure that looked exactly like
    a crash.  The old version printed a two-line banner and then called
    ``input()``.  Launched from an editor's Run button -- where standard input
    is not a terminal -- ``input()`` raises EOFError on the first call, the
    loop broke, and the process exited.  With output buffering that produced an
    EMPTY SCREEN, which is indistinguishable from a program that failed to
    start.  Nothing was wrong with the solver; the front end simply had nobody
    to talk to and did not say so.

    ``femlib.wizard`` detects that case and prints the whole catalogue instead,
    so a non-interactive launch is informative rather than blank.  The REPL is
    gone: every command it offered is available as an argument, which is both
    scriptable and discoverable.
    """
    from femlib import wizard
    return wizard.main()


# =============================================================================
#  SECTION 4 -- DISPATCH
# =============================================================================

_HANDLERS = {
    "list": cmd_list,
    "gates": cmd_gates,
    "check": cmd_check,
    "bench": cmd_bench,
    "validate": cmd_validate,
    "explain": cmd_explain,
    #  Results live OUTSIDE the solver tree, so they survive edits to the
    #  source and can be deleted wholesale without touching code.
    "results": cmd_results,
    "clear_results": cmd_clear_results,
    #  clear_all is clear_results plus a sweep of the solver tree for output
    #  that never went through path_for.  Aliased because "clear-all" is the
    #  spelling half of users will try first, and an unknown-command error for
    #  a destructive command reads as though nothing is safe to run.
    "clear_all": cmd_clear_all,
    "clear-all": cmd_clear_all,
    "menu": lambda args, stream=sys.stdout: _interactive(),
}


def _dispatch(command, args, stream=sys.stdout):
    """Route one command to its handler.  help/--help print the docstring."""
    if command in ("help", "--help", "-h"):
        print(__doc__, file=stream)
        return 0
    handler = _HANDLERS.get(command)
    if handler is None:
        print(f"run.py: unknown command '{command}'", file=sys.stderr)
        print("       run.py --help  for the full usage", file=sys.stderr)
        return 2
    return handler(args, stream=stream)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return _interactive()
    return _dispatch(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main())
