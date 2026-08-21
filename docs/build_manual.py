# -*- coding: utf-8 -*-
"""
================================================================================
 docs/build_manual.py -- ASSEMBLE AND BUILD THE UNIFIEDSOLVER MANUAL
================================================================================

    python docs/build_manual.py

Imports each part in order.  Every part module exposes ``build()``, which
appends its flowables to the shared ``style.story``; this file owns only the
sequence, the front matter and the final two-pass build.

Two-pass is not optional: ReportLab discovers heading page numbers by having
flowables notify the document as they are laid out, so the table of contents
is empty until the second pass.  ``style.build`` calls ``multiBuild`` for that
reason, and the run therefore takes about twice as long as the page count
suggests.

Author: Ali Malakouti Khah
================================================================================
"""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import style as S                                   # noqa: E402

OUTPDF = os.path.join(ROOT, "UnifiedSolver_Manual.pdf")

TITLE = "UnifiedSolver"
SUBTITLE = ("A Multi-Method Finite Element Solver for Incompressible, "
            "Multiphase and Turbulent Flow")
BYLINE = "Theory, Numerics, Verification and Reference Manual"


def front_matter():
    """Title page, colophon and the table of contents."""
    S.sp(52)
    S.story.append(S.Paragraph(
        TITLE,
        S.ParagraphStyle("title", fontName="DJSans-Bold", fontSize=40,
                         leading=46, textColor=S.NAVY,
                         alignment=S.TA_CENTER, spaceAfter=6)))
    S.story.append(S.Paragraph(
        BYLINE,
        S.ParagraphStyle("byline", fontName="DJSans", fontSize=13,
                         leading=18, textColor=S.ACCENT,
                         alignment=S.TA_CENTER, spaceAfter=20)))
    S.story.append(S.Paragraph(
        SUBTITLE,
        S.ParagraphStyle("sub", fontName="DJSerif-It", fontSize=12.5,
                         leading=18, textColor=S.MIDGRY,
                         alignment=S.TA_CENTER, spaceAfter=26)))

    dv = S.Table([[""]], colWidths=[S.USABLE_W * 0.45])
    dv.setStyle(S.TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.3, S.ACCENT)]))
    dv.hAlign = "CENTER"
    S.story.append(dv)
    S.sp(26)

    meta = [
        ["Scope", "Complete reference: governing equations, discretisation, "
                  "every physics module, the verification evidence, and the "
                  "command syntax"],
        ["Audience", "Written to be read without prior knowledge of this "
                     "solver. Part II assumes only vector calculus and "
                     "linear algebra."],
        ["Implementation", "Python, ~21,000 lines across 28 modules. "
                           "NumPy, SciPy and Matplotlib only — no "
                           "external finite element or CFD library."],
        ["Dimension", "Two-dimensional throughout. Chapter 16 explains why "
                      "this is a substantive limitation for turbulence and "
                      "not merely a cost saving."],
        ["Primary benchmark", "Schäfer &amp; Turek (1996), flow past a "
                              "cylinder in a channel"],
        ["Author", "Ali Malakouti Khah"],
    ]
    #  Wrapped by hand rather than through style.table because the colophon is
    #  a two-column definition list, not a data table: no header row, no grid.
    wrapped = []
    for left, right in meta:
        wrapped.append([
            S.Paragraph(left, S.ParagraphStyle(
                "k", fontName="DJSans-Bold", fontSize=9, leading=12.5,
                textColor=S.STEEL)),
            S.Paragraph(right, S.ParagraphStyle(
                "v", fontName="DJSerif", fontSize=9, leading=12.8,
                textColor=S.INK))])
    t = S.Table(wrapped, colWidths=[S.USABLE_W * 0.24, S.USABLE_W * 0.76])
    t.setStyle(S.TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, S.RULE),
    ]))
    S.story.append(t)
    S.story.append(S.PageBreak())
    S.toc_page()


def _precheck(part_names):
    """Parse every part before building any of them.

    A chapter is a few hundred string concatenations, and the easiest mistake
    to make is dropping a ``+`` between a literal and a helper call -- which
    is a SyntaxError three hundred lines into a file.  Parsing all parts up
    front reports every such error at once, with its line, instead of failing
    on import halfway through a five-minute build.
    """
    import ast
    bad = []
    for name in part_names:
        path = os.path.join(HERE, name + ".py")
        try:
            ast.parse(open(path, encoding="utf-8").read())
        except SyntaxError as exc:
            bad.append(f"    {name}.py:{exc.lineno}  {exc.msg}")
    if bad:
        print("  SYNTAX ERRORS -- nothing was built:")
        print("\n".join(bad))
        raise SystemExit(1)


def main():
    t0 = time.perf_counter()
    print("=" * 70)
    print("  BUILDING THE UNIFIEDSOLVER MANUAL")
    print("=" * 70)

    front_matter()

    #  Parts are imported one at a time and built immediately, so a failure
    #  names the part that caused it rather than failing at import of a
    #  package that pulls in everything at once.
    parts = [
        ("part1_orientation", "Part I -- Orientation"),
        ("part2_foundations", "Part II -- Mathematical foundations"),
        ("part3_numerics", "Part III -- Numerics"),
        ("part3b_walkthrough", "Part III -- Code walkthrough"),
        ("part4_physics", "Part IV -- Physics modules"),
        ("part5_verification", "Part V -- Verification and results"),
        ("part6_reference", "Part VI -- Reference"),
        ("part6b_appendix", "Part VI -- Appendices"),
        ("part7_references", "Part VII -- References"),
    ]
    _precheck([name for name, _ in parts])

    import importlib
    for mod_name, label in parts:
        print(f"  {label} ...", end="", flush=True)
        n0 = len(S.story)
        mod = importlib.import_module(mod_name)
        mod.build()
        print(f" {len(S.story) - n0} flowables")

    print("\n  typesetting (two passes) ...", flush=True)
    pages = S.build(OUTPDF, title=f"{TITLE} — {BYLINE}")

    size_mb = os.path.getsize(OUTPDF) / 1024.0 / 1024.0
    print("=" * 70)
    print(f"  WROTE  {OUTPDF}")
    print(f"  {pages} pages, {size_mb:.1f} MB, "
          f"{time.perf_counter() - t0:.0f} s")
    _postcheck()
    print("=" * 70)
    return 0


def _postcheck():
    """Verify the finished PDF: chapter numbering and cross-references.

    Chapters are numbered continuously across the whole book, and the prose
    says things like "see Chapter 30".  Nothing in the writing process keeps
    those in step -- inserting one chapter silently shifts every reference
    after it, and a wrong-but-existing chapter number is invisible to a reader
    who does not follow the pointer.  So the finished file is re-read and
    every reference is checked against the chapters that actually exist.

    Skipped, with a note, if PyMuPDF is unavailable: this is a check, not a
    dependency of the build.
    """
    try:
        import fitz
    except ImportError:
        print("  (postcheck skipped: PyMuPDF not installed)")
        return
    import re
    doc = fitz.open(OUTPDF)
    text = "\n".join(page.get_text() for page in doc)

    numbers = []
    for num, _title in re.findall(r"^(\d{1,2})\.\s+([A-Z][^\n]{3,60})$",
                                  text, re.M):
        if not numbers or int(num) != numbers[-1]:
            numbers.append(int(num))
    if not numbers:
        print("  POSTCHECK: no chapter headings found")
        return
    top = max(numbers)
    gaps = [i for i in range(1, top + 1) if i not in numbers]
    refs = sorted({int(m) for m in re.findall(r"Chapter (\d+)", text)})
    dangling = [r for r in refs if r > top]

    print(f"  postcheck: {top} chapters, "
          f"{'no gaps' if not gaps else f'GAPS {gaps}'}, "
          f"{len(refs)} distinct cross-references, "
          f"{'all resolve' if not dangling else f'DANGLING {dangling}'}")
    if gaps or dangling:
        print("  ^^ the PDF was still written; fix and rebuild")


if __name__ == "__main__":
    sys.exit(main())
