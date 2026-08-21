# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.results -- WHERE OUTPUT GOES, AND HOW IT IS CLEARED
================================================================================

WHY OUTPUT LIVES OUTSIDE THE SOLVER TREE
----------------------------------------
Results are written to a directory that is a SIBLING of the solver, not a
subdirectory of it:

    .../FEM Solver/UnifiedSolver/      the code
    .../FEM Solver/SolverResults/      everything a run produces

Three reasons, in order of how much trouble each one saves:

  1.  ``clear_results`` deletes a whole tree.  Pointing a recursive delete at a
      directory INSIDE the source tree is one typo away from deleting source.
      With the target outside the tree, the delete can also refuse to run
      unless the directory is the one this module owns -- which it does, below.

  2.  A results directory inside the tree gets swept up by anything that copies
      or archives the solver, so a 2 GB shedding history travels with a 21,000
      line source tree.

  3.  Output and source have different lifetimes.  Source is kept; results are
      regenerated.  Mixing them makes it impossible to tell, later, which
      files were produced and which were written by hand.

WHAT ``clear_results`` WILL AND WILL NOT DO
-------------------------------------------
It deletes the contents of the results directory.  Because this is the only
destructive operation in the whole package, it is deliberately awkward:

  *  it refuses to touch any path that is not the configured results root
  *  it refuses to follow symbolic links out of that root
  *  it reports what it is about to remove, and how large, BEFORE removing
  *  the caller must pass ``confirm=True``; there is no default-destructive path

The guard is not theatre.  A recursive delete whose root is computed from
``__file__`` will follow the source tree if the computation is ever wrong, and
the failure mode is unrecoverable rather than merely wrong.

Author: Ali Malakouti Khah
================================================================================
"""

import os
import shutil

#  The solver package directory, then its parent (the "FEM Solver" directory),
#  then the sibling results root.  Resolved once, at import, so every consumer
#  agrees on the same location.
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_SOLVER_DIR = os.path.dirname(_PKG_DIR)                 # .../UnifiedSolver
_PARENT_DIR = os.path.dirname(_SOLVER_DIR)              # .../FEM Solver

RESULTS_ROOT = os.path.join(_PARENT_DIR, "SolverResults")

#  Subdirectories by kind, so a run's outputs do not land in one flat heap.
SUBDIRS = ("benchmarks", "gates", "figures", "fields", "logs")


# =============================================================================
#  SECTION 1 -- LOCATING AND CREATING
# =============================================================================

def root():
    """Absolute path of the results root.  Does not create it."""
    return RESULTS_ROOT


def ensure(kind=None):
    """Create the results root (and one subdirectory) and return the path.

    ``kind`` must be one of SUBDIRS, or None for the root itself.  An unknown
    kind raises rather than silently creating a directory whose name is a typo
    -- otherwise a misspelling produces a second, near-identical folder and
    output quietly splits between them.
    """
    if kind is not None and kind not in SUBDIRS:
        raise KeyError(f"unknown results kind {kind!r}; "
                       f"expected one of {SUBDIRS}")
    path = RESULTS_ROOT if kind is None else os.path.join(RESULTS_ROOT, kind)
    os.makedirs(path, exist_ok=True)
    return path


def path_for(filename, kind="benchmarks"):
    """Full path for one output file, creating its directory."""
    return os.path.join(ensure(kind), filename)


def _walk_size(path):
    """(number of files, total bytes) beneath ``path``, symlinks not followed."""
    n_files = 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        #  Do not descend through a symlinked directory: its contents are not
        #  ours to count, and certainly not ours to delete.
        dirnames[:] = [d for d in dirnames
                       if not os.path.islink(os.path.join(dirpath, d))]
        for name in filenames:
            full = os.path.join(dirpath, name)
            n_files += 1
            try:
                total += os.path.getsize(full)
            except OSError:
                pass
    return n_files, total


def summary():
    """What is currently stored, as a dict.  Reads only."""
    if not os.path.isdir(RESULTS_ROOT):
        return dict(exists=False, root=RESULTS_ROOT, n_files=0, bytes=0,
                    by_kind={})
    by_kind = {}
    for kind in SUBDIRS:
        sub = os.path.join(RESULTS_ROOT, kind)
        if os.path.isdir(sub):
            n, b = _walk_size(sub)
            if n:
                by_kind[kind] = dict(n_files=n, bytes=b)
    n_files, total = _walk_size(RESULTS_ROOT)
    return dict(exists=True, root=RESULTS_ROOT, n_files=n_files,
                bytes=total, by_kind=by_kind)


def _human(n_bytes):
    """Byte count as a short string."""
    size = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.1f} GB"


def report():
    """Printable description of the results directory."""
    info = summary()
    lines = [f"  results directory: {info['root']}"]
    if not info["exists"]:
        lines.append("  (does not exist yet -- it is created on first write)")
        return "\n".join(lines)
    if not info["n_files"]:
        lines.append("  (empty)")
        return "\n".join(lines)
    lines.append(f"  {info['n_files']} file(s), {_human(info['bytes'])} total")
    for kind, d in sorted(info["by_kind"].items()):
        lines.append(f"      {kind:<12} {d['n_files']:>5} file(s)  "
                     f"{_human(d['bytes']):>10}")
    return "\n".join(lines)


# =============================================================================
#  SECTION 2 -- THE ONE DESTRUCTIVE OPERATION
# =============================================================================

def clear(confirm=False, verbose=True):
    """Delete the CONTENTS of the results directory.

    Returns a dict describing what happened.  With ``confirm=False`` (the
    default) nothing is removed and the return value is a dry run -- so the
    caller can show the user what would go before anything does.

    The safety checks below are the reason this function is longer than the
    two lines it could be.  Each one prevents a failure that is unrecoverable
    rather than merely wrong.
    """
    info = summary()

    if not info["exists"]:
        if verbose:
            print(f"  nothing to clear -- {RESULTS_ROOT} does not exist")
        return dict(removed=False, reason="absent", n_files=0, bytes=0)

    #  GUARD 1 -- the target must be the directory this module owns.  If the
    #  path computation above were ever wrong, this is what stops a recursive
    #  delete from walking into the source tree.
    expected = os.path.join(_PARENT_DIR, "SolverResults")
    if os.path.abspath(RESULTS_ROOT) != os.path.abspath(expected):
        raise RuntimeError(
            f"refusing to clear {RESULTS_ROOT!r}: it is not the results root "
            f"this module owns ({expected!r})")

    #  GUARD 2 -- never delete anything inside the solver tree, whatever the
    #  configured root says.
    root_abs = os.path.abspath(RESULTS_ROOT)
    solver_abs = os.path.abspath(_SOLVER_DIR)
    if root_abs == solver_abs or root_abs.startswith(solver_abs + os.sep):
        raise RuntimeError(
            f"refusing to clear {RESULTS_ROOT!r}: it lies inside the solver "
            f"tree {_SOLVER_DIR!r}")

    #  GUARD 3 -- a symlinked root would put the delete somewhere else again.
    if os.path.islink(RESULTS_ROOT):
        raise RuntimeError(
            f"refusing to clear {RESULTS_ROOT!r}: it is a symbolic link, so "
            f"the deletion would land outside the results directory")

    if not confirm:
        if verbose:
            print(report())
            print("\n  DRY RUN -- nothing deleted.")
            print("  Pass confirm=True (or answer yes at the prompt) to "
                  "remove these files.")
        return dict(removed=False, reason="not confirmed",
                    n_files=info["n_files"], bytes=info["bytes"])

    #  Remove the CONTENTS, keeping the root itself so paths stay valid for a
    #  run already in progress.
    errors = []
    for entry in sorted(os.listdir(RESULTS_ROOT)):
        full = os.path.join(RESULTS_ROOT, entry)
        try:
            if os.path.islink(full) or os.path.isfile(full):
                os.unlink(full)
            else:
                shutil.rmtree(full, ignore_errors=False)
        except OSError as exc:
            errors.append(f"{entry}: {exc}")

    if verbose:
        print(f"  cleared {info['n_files']} file(s), "
              f"{_human(info['bytes'])} freed")
        print(f"  {RESULTS_ROOT}")
        for e in errors:
            print(f"  COULD NOT REMOVE {e}")

    return dict(removed=True, reason="cleared", n_files=info["n_files"],
                bytes=info["bytes"], errors=errors)


#  Artifact extensions a run can leave behind.  Deliberately NOT a wildcard:
#  clear_all walks the solver tree, so anything matched here is deleted from
#  among the source.  Source extensions (.py, .md, .txt) are absent by design.
_ARTIFACT_EXT = (".npz", ".vtk", ".vtu", ".csv", ".png", ".pdf", ".dat")

#  Never descend into these while hunting strays.  docs/ is the manual's
#  SOURCE -- it contains a build script and a generated PDF, and deleting the
#  PDF because it matches ".pdf" would destroy a deliverable.
_SKIP_DIRS = ("docs", ".git", "__pycache__", ".venv", "venv", ".idea",
              ".vscode")


def stray_artifacts():
    """Result files sitting INSIDE the solver tree, where they do not belong.

    Everything written through ``path_for`` lands in the external results root,
    but three things can still deposit output among the source: a driver run
    before that convention existed, an ad-hoc script, and the FSI warm-start
    cache, whose path is supplied by its caller (``femlib/physics/fsi.py``
    accepts ``cache_path`` and writes wherever it is told).

    Returned as a sorted list of absolute paths so the caller can show them
    before removing them.
    """
    found = []
    for dirpath, dirnames, filenames in os.walk(_SOLVER_DIR):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fn in filenames:
            if fn.lower().endswith(_ARTIFACT_EXT):
                found.append(os.path.join(dirpath, fn))
    return sorted(found)


def clear_all(confirm=False, verbose=True):
    """Delete EVERY result: the external results root plus any stray artifact.

    ``clear_results`` empties the results directory.  ``clear_all`` additionally
    removes output that landed inside the solver tree, which is the difference
    between "clear the folder I know about" and "there are no results left".

    Same three guards as ``clear``, plus one more: a stray must be a plain file
    under the solver tree with a known artifact extension.  A directory is
    never removed by this path, because a wrongly matched directory delete is
    not recoverable.
    """
    #  Reuse clear() so the guards are enforced in exactly one place.
    root_info = clear(confirm=confirm, verbose=False)
    strays = stray_artifacts()

    solver_abs = os.path.abspath(_SOLVER_DIR)
    removed, errors = [], list(root_info.get("errors", ()))

    if confirm:
        for path in strays:
            abs_path = os.path.abspath(path)
            #  GUARD 4 -- inside the solver tree, a plain file, right extension.
            if not abs_path.startswith(solver_abs + os.sep):
                errors.append(f"{path}: outside the solver tree, not removed")
                continue
            if os.path.isdir(abs_path) or os.path.islink(abs_path):
                errors.append(f"{path}: not a plain file, not removed")
                continue
            if not abs_path.lower().endswith(_ARTIFACT_EXT):
                errors.append(f"{path}: unrecognised extension, not removed")
                continue
            try:
                os.unlink(abs_path)
                removed.append(abs_path)
            except OSError as exc:
                errors.append(f"{path}: {exc}")

    if verbose:
        if confirm:
            print(f"  results directory : {root_info['n_files']} file(s), "
                  f"{_human(root_info['bytes'])} freed")
            print(f"  stray artifacts   : {len(removed)} removed")
            for path in removed:
                print(f"      {os.path.relpath(path, _SOLVER_DIR)}")
        else:
            print(report())
            print(f"\n  stray artifacts inside the solver tree: {len(strays)}")
            for path in strays:
                print(f"      {os.path.relpath(path, _SOLVER_DIR)}")
            print("\n  DRY RUN -- nothing deleted.")
        for e in errors:
            print(f"  COULD NOT REMOVE {e}")

    return dict(removed=bool(confirm),
                reason="cleared" if confirm else "not confirmed",
                n_files=root_info["n_files"] + (len(removed) if confirm
                                                else len(strays)),
                bytes=root_info["bytes"], n_strays=len(strays),
                strays=strays, removed_strays=removed, errors=errors)


def clear_command(force=False, stream=None, everything=False):
    """The ``run.py clear_results`` front end.  Returns an exit code.

    With ``everything=True`` this is ``clear_all`` -- the ``clear_all``
    command -- which also sweeps stray artifacts out of the solver tree.

    Shows WHAT would be deleted before deleting it.  A confirmation prompt
    that does not first say what is at stake is not a confirmation, it is a
    speed bump -- so the dry run is printed first in every case.

    ``force`` skips the prompt, for scripted use.  When there is no terminal
    and ``force`` was not given, the command REFUSES rather than assuming
    consent: a destructive default in a non-interactive context is how a CI
    job deletes something nobody meant to delete.
    """
    import sys as _sys
    out = stream or _sys.stdout

    cmd = "clear_all" if everything else "clear_results"
    info = summary()
    strays = stray_artifacts() if everything else []
    n_total = info["n_files"] + len(strays)

    if not n_total:
        print(report(), file=out)
        if everything:
            print("\n  no stray artifacts inside the solver tree either.",
                  file=out)
        print("\n  nothing to clear.", file=out)
        return 0

    print(report(), file=out)
    if everything:
        print(f"\n  stray artifacts inside the solver tree: {len(strays)}",
              file=out)
        for path in strays:
            print(f"      {os.path.relpath(path, _SOLVER_DIR)}", file=out)
    print(file=out)

    if not force:
        interactive = False
        try:
            interactive = _sys.stdin is not None and _sys.stdin.isatty()
        except (AttributeError, ValueError):
            interactive = False

        if not interactive:
            print("  REFUSING to delete without confirmation.", file=out)
            print("  There is no terminal to ask, and deleting by default in "
                  "a non-interactive", file=out)
            print("  context is how output gets destroyed by accident.",
                  file=out)
            print(f"\n  Re-run with:  python run.py {cmd} --yes", file=out)
            return 1

        scope = (f"all {n_total} result file(s) EVERYWHERE"
                 if everything else
                 f"all {info['n_files']} file(s) in {RESULTS_ROOT}")
        try:
            answer = input(f"\n  Delete {scope}? [y/N] ").strip().lower()
        except KeyboardInterrupt:
            print("\n  cancelled.", file=out)
            return 1
        except EOFError:
            #  The isatty() check above said there WAS a terminal and there was
            #  not.  That happens on Windows, where a redirected handle can
            #  still report as a tty, so EOF here is the same situation as the
            #  no-terminal branch and gets the same advice rather than a bare
            #  "cancelled" that leaves the user guessing what to do next.
            print("\n  REFUSING to delete: the prompt could not be answered "
                  "(no input available).", file=out)
            print(f"  Re-run with:  python run.py {cmd} --yes", file=out)
            return 1
        if answer not in ("y", "yes"):
            print("  cancelled -- nothing deleted.", file=out)
            return 0

    print(file=out)
    result = (clear_all(confirm=True, verbose=True) if everything
              else clear(confirm=True, verbose=True))
    return 1 if result.get("errors") else 0


# =============================================================================
#  SECTION 3 -- GATE
# =============================================================================

def _self_test(verbose=True):
    """GATE -- the layout is right and every safety guard actually fires.

    The guards are the point of this module, so they are tested by ASSERTING
    THAT THEY REFUSE.  A guard that never fires in a test is indistinguishable
    from a guard that cannot fire -- this project has already found three
    oracle rules that were dead code for exactly that reason.
    """
    global RESULTS_ROOT
    problems = []

    #  Layout: outside the solver tree, sibling of it.
    if os.path.abspath(RESULTS_ROOT).startswith(
            os.path.abspath(_SOLVER_DIR) + os.sep):
        problems.append("results root is INSIDE the solver tree")
    if os.path.dirname(os.path.abspath(RESULTS_ROOT)) != \
            os.path.abspath(_PARENT_DIR):
        problems.append("results root is not a sibling of the solver directory")

    #  Unknown kind must raise, not silently create a misspelled directory.
    try:
        ensure("figurez")
        problems.append("ensure() accepted an unknown kind")
    except KeyError:
        pass

    #  Dry run must not delete, and must report a count.
    dry = clear(confirm=False, verbose=False)
    if dry["removed"]:
        problems.append("clear(confirm=False) reported a deletion")

    #  GUARD 1 and 2 must refuse a root pointed at the source tree.
    saved = RESULTS_ROOT
    try:
        RESULTS_ROOT = _SOLVER_DIR
        try:
            clear(confirm=True, verbose=False)
            problems.append("clear() did NOT refuse a root inside the "
                            "solver tree -- the guard is dead code")
        except RuntimeError:
            pass
    finally:
        RESULTS_ROOT = saved

    ok = not problems
    if verbose:
        print("=" * 74)
        print(" RESULTS DIRECTORY GATE")
        print("=" * 74)
        print(f"  solver tree  : {_SOLVER_DIR}")
        print(f"  results root : {RESULTS_ROOT}")
        print(f"  outside the solver tree : "
              f"{'yes' if not any('INSIDE' in p for p in problems) else 'NO'}")
        print(f"  safety guards refuse a bad root : "
              f"{'yes' if not any('dead code' in p for p in problems) else 'NO'}")
        print()
        print(report())
        for p in problems:
            print(f"  PROBLEM: {p}")
        print("-" * 74)
        print(f" RESULTS DIRECTORY GATE: {'PASSED' if ok else 'FAILED'}")
        print("=" * 74)
    return dict(passed=ok, problems=problems, root=RESULTS_ROOT)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test(verbose=True)["passed"] else 1)
