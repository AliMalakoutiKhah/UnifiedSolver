# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.wizard -- THE GUIDED FRONT END
================================================================================

WHAT THIS IS
------------
The question-and-answer interface behind ``run.py``:

    Which case do you want to simulate?
    Which method should be used -- finite element or finite volume?
    (the solver then EXPLAINS what it is about to do, and why)
    Run it?

It exists because a bare command prompt is only usable by someone who already
knows the vocabulary, which is precisely the person who does not need a front
end.  Every choice here is presented as a numbered list with a one-line
description, and every choice is EXPLAINED before it runs -- the governing
equations, the discretisation, the literature, and the limitations.

NON-INTERACTIVE INPUT IS NOT AN ERROR
-------------------------------------
When standard input is not a terminal -- an IDE "Run" button, a pipe, a CI job
-- ``input()`` raises EOFError immediately.  The previous version of this
front end treated that as "user pressed Ctrl-D" and exited, so pressing Run in
an editor produced a prompt and nothing else, which reads exactly like a
program that has silently failed.

This module detects it up front and prints the full catalogue plus the
commands to run non-interactively, so a non-interactive launch is INFORMATIVE
rather than empty.  That is the single most important behaviour in the file.

Author: Ali Malakouti Khah
================================================================================
"""

import os
import sys
import textwrap

from . import explain
from . import results as results_mod

#  Set as soon as any prompt is successfully answered.  Used to distinguish
#  "the user quit" from "there was never anybody there to ask" -- see the
#  fallback in session().
_answered_anything = False


# =============================================================================
#  SECTION 1 -- THE CATALOGUE
# =============================================================================
#  One entry per runnable case.  ``methods`` lists the discretisations that
#  case can actually be run with TODAY -- not the ones that are planned.  A
#  front end that offers a choice it cannot honour is worse than one that
#  offers fewer choices, because the failure arrives after the user has
#  committed to a run.
# -----------------------------------------------------------------------------

CASES = [
    dict(key="cylinder",
         title="Flow past a cylinder (Schafer-Turek 2D-1)",
         blurb="Steady laminar flow at Re = 20. Drag, lift and pressure drop "
               "against published reference values.",
         methods=("fem",),
         models=("laminar",),
         cost="about 15 s (default mesh); 1-2 min at --h 0.010",
         command="python run.py bench cylinder"),

    dict(key="shedding",
         title="Vortex shedding (Schafer-Turek 2D-2)",
         blurb="Unsteady laminar flow at Re = 100. The wake sheds; measures "
               "the Strouhal number and the force coefficients.",
         methods=("fem",),
         models=("laminar",),
         cost="about 50 minutes -- plan for it",
         command="python run.py bench shedding"),

    dict(key="channel",
         title="Turbulent channel flow (log law)",
         blurb="Recovers the von Karman constant from each turbulence "
               "closure. The gate that says whether a closure works.",
         methods=("fem",),
         models=("mixing_length", "spalart_allmaras", "k_epsilon",
                 "k_omega_sst"),
         #  MEASURED, not estimated: 90 s for one closure on this machine, so
         #  roughly 6 minutes for all four.  Every cost in this table was timed
         #  rather than guessed -- a vague "minutes" is exactly the kind of
         #  string that makes a user abandon a run that was nearly finished.
         cost="about 90 s per closure, ~6 min for all four",
         command="python run.py bench channel --model all",
         #  The chosen closure has to reach the driver, or the wizard would
         #  explain one model on screen and then run a different one.
         command_for=lambda model: f"python run.py bench channel "
                                   f"--model {model}"),

    dict(key="bubble",
         title="Rising bubble (Hysing benchmark)",
         blurb="A light bubble rising in a heavier fluid. Interface tracking, "
               "surface tension, rise velocity and centre of mass.",
         methods=("fem",),
         models=("level_set",),
         cost="about 30 s for --laplace; 30-40 min for the full run to T=3",
         command="python run.py bench bubble"),

    dict(key="poiseuille",
         title="Plane-channel Poiseuille flow",
         blurb="The exact parabolic profile. The first thing a "
               "pressure-velocity coupling must reproduce, and the gate for "
               "the finite volume core.",
         methods=("fvm", "fem"),
         models=("laminar",),
         cost="about 20 s (FVM); about 2 s (FEM route)",
         command="python run.py check fvm_core",
         #  The only case runnable BOTH ways today, so it is the one place the
         #  method choice changes which gate runs.
         #
         #  NOTE the asymmetry: "check" runs a module's own gate, "bench" runs a
         #  driver.  The FVM Poiseuille check is a gate; the FEM convergence
         #  study is a benchmark.  An earlier version wrote "check mms" here and
         #  the wizard printed a command that does not exist -- caught only by
         #  running every command in this table, which the gate below now does.
         command_for_method={"fvm": "python run.py check fvm_core",
                             "fem": "python run.py bench mms"}),

    dict(key="shocktube",
         title="Sod shock tube (compressible)",
         blurb="A discontinuity splitting into a shock, a contact and a "
               "rarefaction, against the exact Riemann solution.",
         methods=("fem",),
         models=("laminar",),
         cost="about 27 s",
         command="python run.py bench shocktube"),
]


def find_case(key):
    for c in CASES:
        if c["key"] == key:
            return c
    return None


def resolve_command(case, method, model):
    """The exact command that runs THIS case with THIS method and model.

    Kept in one function so the command shown on screen and the command
    actually executed cannot diverge -- if the wizard explains k-omega SST and
    then runs mixing length, every number it prints is attributed to the wrong
    model, and nothing about the output would reveal it.
    """
    by_method = case.get("command_for_method")
    if by_method and method in by_method:
        return by_method[method]
    by_model = case.get("command_for")
    if by_model is not None:
        return by_model(model)
    return case["command"]


# =============================================================================
#  SECTION 2 -- INPUT, INCLUDING THE NON-INTERACTIVE PATH
# =============================================================================

def interactive_possible():
    """True when there is a real terminal to ask questions of.

    Checked BEFORE any prompt is printed.  Printing a prompt that cannot be
    answered is what made the previous front end look broken.
    """
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _ask(prompt, options, allow_back=True):
    """Ask a numbered multiple-choice question.  Returns an index, or None.

    ``options`` is a list of (label, description) pairs.
    """
    global _answered_anything
    print()
    print(prompt)
    print("-" * 78)
    for i, (label, desc) in enumerate(options, 1):
        print(f"  {i:2d}.  {label}")
        if desc:
            #  Wrapped rather than printed raw: several descriptions are longer
            #  than the 78-column layout the rest of the output uses.
            for line in textwrap.wrap(desc, 70, initial_indent="       ",
                                      subsequent_indent="       "):
                print(line)
    extras = "  [q] quit"
    if allow_back:
        extras = "  [b] back" + extras
    print(f"\n     {extras.strip()}")

    while True:
        try:
            raw = input("\n  choice: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        _answered_anything = True
        if raw in ("q", "quit", "exit"):
            return None
        if allow_back and raw in ("b", "back"):
            return "back"
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        print(f"  please enter a number from 1 to {len(options)}"
              f"{', b' if allow_back else ''}, or q")


def _confirm(prompt, default=False):
    suffix = " [Y/n] " if default else " [y/N] "
    try:
        raw = input(prompt + suffix).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    if not raw:
        return default
    return raw in ("y", "yes")


# =============================================================================
#  SECTION 3 -- THE NON-INTERACTIVE CATALOGUE
# =============================================================================

def print_catalogue(stream=sys.stdout):
    """Everything runnable, with the command for each.

    Printed when the front end is launched without a terminal.  This is the
    fallback that makes an IDE "Run" click useful instead of empty.
    """
    w = 78
    p = lambda s="": print(s, file=stream)          # noqa: E731

    p("=" * w)
    p("  UNIFIEDSOLVER")
    p("  A finite element AND finite volume solver for incompressible,")
    p("  multiphase and turbulent flow")
    p("=" * w)
    p()
    p("  This looks like a non-interactive launch (no terminal attached), so")
    p("  the guided menu cannot ask you anything. Everything it would have")
    p("  offered is listed below.")
    p()
    p("  To get the guided menu, run this from a terminal:")
    p()
    p("      python run.py")
    p()
    p("-" * w)
    p("  CASES")
    p("-" * w)
    for c in CASES:
        methods = ", ".join(m.upper() for m in c["methods"])
        p()
        p(f"  {c['title']}")
        p(f"      {c['blurb']}")
        p(f"      methods: {methods}      cost: {c['cost']}")
        p(f"      $ {c['command']}")

    p()
    p("-" * w)
    p("  OTHER COMMANDS")
    p("-" * w)
    p()
    p("      python run.py list              everything runnable")
    p("      python run.py gates             run every verification gate")
    p("      python run.py check <name>      one gate, verbose")
    p("      python run.py explain <topic>   explain a method or model")
    p("      python run.py results           where output is written")
    p("      python run.py clear_results     empty the results directory")
    p("      python run.py clear_all         DELETE EVERY RESULT generated so")
    p("                                     far, including any that landed")
    p("                                     inside the solver tree")
    p()
    p("-" * w)
    p("  EXPLAIN A METHOD OR MODEL")
    p("-" * w)
    p()
    p("      methods:  " + ", ".join(explain.available_methods()))
    p("      models :  " + ", ".join(explain.available_models()))
    p()
    p("      e.g.  python run.py explain fvm")
    p("            python run.py explain k_omega_sst")
    p()
    p("=" * w)
    p(f"  Results are written OUTSIDE the solver tree, to:")
    p(f"      {results_mod.root()}")
    p("=" * w)


# =============================================================================
#  SECTION 4 -- THE GUIDED SESSION
# =============================================================================

def _method_options(case):
    out = []
    for m in case["methods"]:
        d = explain.METHODS[m]
        first = d.summary.split(".")[0] + "."
        out.append((d.title, first))
    return out


def _choose_case():
    options = [(c["title"], f"{c['blurb']}  ({c['cost']})") for c in CASES]
    idx = _ask("  WHICH CASE DO YOU WANT TO SIMULATE?", options,
               allow_back=False)
    if idx is None or idx == "back":
        return None
    return CASES[idx]


def _choose_method(case):
    opts = _method_options(case)
    if len(opts) == 1:
        only = case["methods"][0]
        print()
        print(f"  This case is available with one method: "
              f"{explain.METHODS[only].title}")
        return only
    idx = _ask("  WHICH METHOD SHOULD BE USED?", opts)
    if idx is None:
        return None
    if idx == "back":
        return "back"
    return case["methods"][idx]


def _choose_model(case):
    if len(case["models"]) == 1:
        return case["models"][0]
    opts = []
    for m in case["models"]:
        d = explain.MODELS[m]
        opts.append((d.title, d.summary.split(".")[0] + "."))
    idx = _ask("  WHICH MODEL?", opts)
    if idx is None:
        return None
    if idx == "back":
        return "back"
    return case["models"][idx]


def session():
    """Run the guided question-and-answer session.  Returns an exit code."""
    print("=" * 78)
    print("  UNIFIEDSOLVER -- guided setup")
    print("=" * 78)
    print()
    print("  Every choice below is explained before anything runs, including")
    print("  what the model CANNOT tell you. Answer 'q' at any point to quit.")

    first = True
    while True:
        case = _choose_case()
        if case is None:
            #  BELT AND BRACES.  ``isatty()`` is not reliable on Windows -- it
            #  has been observed returning True with stdin redirected from a
            #  file -- so the tty check alone is not enough to catch a
            #  non-interactive launch.  If the very FIRST question could not be
            #  answered, treat it as non-interactive and print the catalogue,
            #  because an empty screen is the one outcome that reads as a
            #  broken program.
            if first and not _answered_anything:
                print()
                print_catalogue()
                return 0
            print("\n  nothing selected.\n")
            return 0
        first = False

        method = _choose_method(case)
        if method is None:
            return 0
        if method == "back":
            continue

        model = _choose_model(case)
        if model is None:
            return 0
        if model == "back":
            continue

        #  ---- explain what is about to happen --------------------------
        print()
        print(explain.describe_method(method))
        print()
        print(explain.describe_model(model))

        command = resolve_command(case, method, model)

        print()
        print("=" * 78)
        print(f"  READY: {case['title']}")
        print("=" * 78)
        print(f"  method        {explain.METHODS[method].title}")
        print(f"  model         {explain.MODELS[model].title}")
        print(f"  expected cost {case['cost']}")
        print(f"  command       {command}")
        print(f"  results to    {results_mod.root()}")
        print("=" * 78)

        if not _confirm("\n  run it now?", default=True):
            print("\n  not run. The command above reproduces this choice.\n")
            return 0

        return _launch(command)


def _launch(command):
    """Run the chosen case by dispatching to the command that owns it."""
    import subprocess
    print()
    print("-" * 78)
    sys.stdout.flush()
    parts = command.split()
    #  The command strings above start with "python run.py ..."; replace the
    #  interpreter with the one actually running, so a virtual environment is
    #  respected.
    if parts[0] == "python":
        parts[0] = sys.executable
    proc = subprocess.run(parts, cwd=os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))
    print("-" * 78)
    print(f"  finished with exit code {proc.returncode}")
    print(f"  results in {results_mod.root()}")
    return proc.returncode


def main():
    """Entry point: guided session when possible, catalogue when not."""
    if not interactive_possible():
        print_catalogue()
        return 0
    try:
        return session()
    except (EOFError, KeyboardInterrupt):
        print("\n\n  interrupted.\n")
        return 130


# =============================================================================
#  SECTION 5 -- GATE
# =============================================================================

def _self_test(verbose=True):
    """GATE -- every command this menu can print is a command that EXISTS.

    The wizard's whole job is to hand the user a command.  A command that is
    almost right is worse than no menu at all: the user runs it, gets
    ``no gate named 'mms'``, and now distrusts the front end rather than the
    one wrong string.

    That is not hypothetical.  The Poiseuille entry offered
    ``run.py check mms`` for its FEM route; ``mms`` is a BENCHMARK, not a gate,
    so the command failed for anyone who chose it.  Nothing caught it because
    nothing had ever executed the table.  This gate resolves every
    (case x method x model) combination and checks the resulting command
    against run.py's real registries.
    """
    import importlib
    import os as _os
    import sys as _sys

    problems = []

    #  run.py sits one directory above this package.
    root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    if root not in _sys.path:
        _sys.path.insert(0, root)
    runpy_mod = importlib.import_module("run")

    gate_names = set()
    for g in runpy_mod.GATES:
        gate_names.add(g["name"])
        gate_names.update(g.get("aliases", ()))
    bench_names = set()
    for b in runpy_mod.BENCHMARKS:
        bench_names.add(b["name"])
        bench_names.update(b.get("aliases", ()))
    handler_names = set(runpy_mod._HANDLERS)

    n_checked = 0
    for case in CASES:
        for method in case["methods"]:
            if method not in explain.METHODS:
                problems.append(f"{case['key']}: unknown method {method!r}")
                continue
            for model in case["models"]:
                if model not in explain.MODELS:
                    problems.append(f"{case['key']}: unknown model {model!r}")
                    continue

                cmd = resolve_command(case, method, model)
                n_checked += 1
                parts = cmd.split()

                if len(parts) < 3 or parts[0] != "python" \
                        or not parts[1].endswith("run.py"):
                    problems.append(f"{case['key']}: command does not invoke "
                                    f"run.py: {cmd!r}")
                    continue

                verb, name = parts[2], (parts[3] if len(parts) > 3 else None)
                if verb not in handler_names:
                    problems.append(f"{case['key']}: unknown run.py command "
                                    f"{verb!r} in {cmd!r}")
                elif verb == "check" and name not in gate_names:
                    problems.append(f"{case['key']}: '{name}' is not a GATE "
                                    f"(command: {cmd!r})")
                elif verb == "bench" and name not in bench_names:
                    problems.append(f"{case['key']}: '{name}' is not a "
                                    f"BENCHMARK (command: {cmd!r})")

    #  Every case must state a cost, and it must not be a vague one.  "minutes"
    #  and "seconds" are what this table said before every case was timed, and
    #  a user cannot plan around them.
    vague = {"seconds", "minutes", "fast", "slow", "varies", "unknown", ""}
    for case in CASES:
        cost = str(case.get("cost", "")).strip().lower()
        if cost in vague:
            problems.append(f"{case['key']}: cost {case.get('cost')!r} is too "
                            f"vague -- time it and state a number")

    ok = not problems
    if verbose:
        print("=" * 74)
        print(" WIZARD GATE")
        print("=" * 74)
        print(f"  cases                     : {len(CASES)}")
        print(f"  case x method x model     : {n_checked} combinations")
        #  Computed outside the f-string: a nested f-string carrying a
        #  multi-line expression only parses on Python 3.12+, and this project
        #  states 3.8 as its floor.
        bad_cmd = any(("not a" in q) or ("unknown run.py" in q)
                      for q in problems)
        bad_cost = any("vague" in q for q in problems)
        print("  every command resolves    : %s" % ("no" if bad_cmd else "yes"))
        print("  every cost is specific    : %s"
              % ("no" if bad_cost else "yes"))
        for p in problems:
            print(f"  PROBLEM: {p}")
        print("-" * 74)
        print(f" WIZARD GATE: {'PASSED' if ok else 'FAILED'}")
        print("=" * 74)
    return dict(passed=ok, problems=problems, n_commands=n_checked)


if __name__ == "__main__":
    sys.exit(main())
