# -*- coding: utf-8 -*-
"""
================================================================================
 docs/style.py -- HOUSE STYLE ENGINE FOR THE UNIFIEDSOLVER MANUAL
================================================================================

WHAT THIS IS
------------
The typesetting layer, and nothing else.  Chapters live in ``docs/ch_*.py`` and
call the helpers here; this module owns fonts, colours, paragraph styles,
equation rendering, code listings, tables and page furniture.

Keeping the two apart matters at this scale: the manual runs past a hundred
pages, and a chapter that has to think about ``TableStyle`` commands stops
being readable as prose.  A chapter should read as an outline of what it says.

TOOLCHAIN
---------
No LaTeX installation is required.

    matplotlib mathtext (Computer-Modern set)  ->  display equations as PNG
    ReportLab Platypus                         ->  page layout, TOC, tables

This follows the house style already used by ``build_documentation.py`` and
``build_sst_documentation.py`` elsewhere in this project: DejaVu Serif for
body text, DejaVu Sans for headings, a navy/steel/accent palette, and a warm
parchment background for code.

THE STATEFUL STORY
------------------
``story`` is a module-level list, and the ``h1``/``p``/``eq`` helpers append to
it.  That is a deliberate trade: it makes chapter source read as a linear
script rather than as a tree of flowable constructors, at the cost of the
usual global-state caveats.  Chapters are imported and executed once, in
order, by ``build_manual.py``.

Author: Ali Malakouti Khah
================================================================================
"""

import html
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle, XPreformatted)
from reportlab.platypus.tableofcontents import TableOfContents

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # the UnifiedSolver directory
EQDIR = os.path.join(HERE, "_eqimgs")
os.makedirs(EQDIR, exist_ok=True)

# =============================================================================
#  SECTION 1 -- FONTS
# =============================================================================
#  DejaVu ships with matplotlib, so the manual builds from a clean checkout
#  with no font installation.  It also carries the Greek and mathematical
#  glyphs the inline text needs (nu, rho, tau, Delta, y+ ...), which the
#  ReportLab base-14 fonts do not.
# -----------------------------------------------------------------------------

_FONTDIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")

pdfmetrics.registerFont(TTFont("DJSerif", os.path.join(_FONTDIR, "DejaVuSerif.ttf")))
pdfmetrics.registerFont(TTFont("DJSerif-Bold", os.path.join(_FONTDIR, "DejaVuSerif-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJSerif-It", os.path.join(_FONTDIR, "DejaVuSerif-Italic.ttf")))
pdfmetrics.registerFont(TTFont("DJSans", os.path.join(_FONTDIR, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DJSans-Bold", os.path.join(_FONTDIR, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJSans-Obl", os.path.join(_FONTDIR, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DJMono", os.path.join(_FONTDIR, "DejaVuSansMono.ttf")))
pdfmetrics.registerFont(TTFont("DJMono-Bold", os.path.join(_FONTDIR, "DejaVuSansMono-Bold.ttf")))

pdfmetrics.registerFontFamily("DJSerif", normal="DJSerif", bold="DJSerif-Bold",
                              italic="DJSerif-It", boldItalic="DJSerif-Bold")
pdfmetrics.registerFontFamily("DJMono", normal="DJMono", bold="DJMono-Bold",
                              italic="DJMono", boldItalic="DJMono-Bold")

# =============================================================================
#  SECTION 2 -- PALETTE
# =============================================================================

NAVY = colors.HexColor("#1f3a5f")          # part and chapter headings
STEEL = colors.HexColor("#2c5f8a")         # section headings
ACCENT = colors.HexColor("#9a5b13")        # rules, callout spines
RULE = colors.HexColor("#b9c4d0")          # table grid, hairlines
LIGHT = colors.HexColor("#eef2f6")         # zebra rows, note background
MIDGRY = colors.HexColor("#566573")        # captions, page furniture
INK = colors.HexColor("#1a1a1a")           # body text
CODEBG = colors.HexColor("#f4f1ea")        # warm parchment for listings
CODELN = colors.HexColor("#9aa7b3")        # line numbers
SEVHI = colors.HexColor("#c0392b")         # error / rejected
SEVMED = colors.HexColor("#b9770e")        # warning
SEVLO = colors.HexColor("#1e8449")         # pass / accepted

PAGE = A4
MARGIN = 21 * mm
USABLE_W = PAGE[0] - 2 * MARGIN

# =============================================================================
#  SECTION 3 -- DISPLAY EQUATIONS
# =============================================================================
#  matplotlib's mathtext renders a LaTeX subset to PNG at high dpi, which is
#  then placed as an Image flowable.  Rendering is cached on (tex, size, dpi):
#  a hundred-page manual repeats notation constantly, and re-rendering the same
#  expression is the single largest cost in the build.
# -----------------------------------------------------------------------------

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["mathtext.rm"] = "serif"

_eqcache = {}
_eq_failures = []            # collected and reported at the end of the build
_uncited_eqs = []            # numbered equations with no src= (see eq())


def _sanitize(tex):
    """Map common LaTeX macros onto the mathtext-supported subset.

    mathtext is not LaTeX.  These substitutions cover the constructs this
    manual actually uses; anything unsupported that slips through is caught by
    render_eq and reported at the end of the build rather than silently
    producing a blank image.
    """
    tex = tex.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    tex = tex.replace(r"\lVert", r"\|").replace(r"\rVert", r"\|")
    tex = tex.replace(r"\mathsf{T}", r"{\mathrm{T}}")
    tex = re.sub(r"\\[Bb]igg?", "", tex)              # \big \Big \bigg unsupported
    tex = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", tex)
    tex = re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", tex)
    tex = re.sub(r"\\text\{([^}]*)\}", r"\\mathrm{\1}", tex)
    tex = tex.replace(r"\coloneqq", r":=")
    #  mathtext has no \begin{bmatrix}, and its \genfrac rejects the delimiter
    #  arguments LaTeX accepts.  \binom{top}{bottom} inside \left[ ... \right]
    #  does render, and is enough for the 2x1 and 2x2 blocks this manual uses
    #  (the saddle-point system).  Verified against matplotlib's parser rather
    #  than assumed -- three other spellings silently failed first.
    tex = _bmatrix_to_binom(tex)
    return tex


def _bmatrix_to_binom(tex):
    r"""Rewrite \begin{bmatrix}...\end{bmatrix} as \left[\binom{}{}\right].

    Two-row matrices only, which covers every matrix in this manual.  Any
    other shape is left untouched so that render_eq REPORTS it at the end of
    the build instead of quietly emitting something that is not the matrix
    that was written.
    """
    pattern = re.compile(r"\\begin\{bmatrix\}(.+?)\\end\{bmatrix\}", re.S)

    def repl(match):
        rows = [r.strip() for r in match.group(1).split(r"\\")]
        if len(rows) != 2:
            return match.group(0)
        top, bot = (r.replace("&", r"\;\;") for r in rows)
        return r"\left[\binom{" + top + "}{" + bot + r"}\right]"

    return pattern.sub(repl, tex)


def render_eq(tex, fontsize=14.5, dpi=320):
    """Render a math string to a transparent PNG and return the path.

    A failed render must NOT kill a hundred-page build, but it must not pass
    silently either -- an equation that quietly renders blank is worse than one
    that renders ugly, because nothing in the output says it is missing.  So a
    failure draws the raw source in red monospace AND records the expression
    for the end-of-build report.
    """
    key = (tex, fontsize, dpi)
    if key in _eqcache:
        return _eqcache[key]
    safe = _sanitize(tex)
    path = os.path.join(EQDIR, f"eq_{abs(hash(key)) % 10 ** 12}.png")
    fig = plt.figure(figsize=(0.01, 0.01))
    try:
        fig.text(0, 0, f"${safe}$", fontsize=fontsize, color="#10243a")
        fig.savefig(path, dpi=dpi, transparent=True,
                    bbox_inches="tight", pad_inches=0.02)
    except Exception as exc:                          # noqa: BLE001
        plt.close(fig)
        _eq_failures.append((tex, str(exc)))
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, safe.replace("$", ""), fontsize=fontsize - 2.5,
                 color="#b00000", family="monospace")
        fig.savefig(path, dpi=dpi, transparent=True,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    _eqcache[key] = path
    return path


def eq_image(tex, fontsize=14.5, max_frac=0.88):
    """Return an Image flowable for an equation, scaled to fit the frame."""
    path = render_eq(tex, fontsize=fontsize)
    iw, ih = ImageReader(path).getSize()
    scale = 72.0 / 320.0                              # px -> pt at dpi 320
    w, h = iw * scale, ih * scale
    wmax = USABLE_W * max_frac
    if w > wmax:
        h *= wmax / w
        w = wmax
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    return img


# =============================================================================
#  SECTION 4 -- PARAGRAPH STYLES
# =============================================================================

BODY = ParagraphStyle("body", fontName="DJSerif", fontSize=9.6, leading=14.6,
                      alignment=TA_JUSTIFY, spaceAfter=6, textColor=INK)
BODYC = ParagraphStyle("bodyc", parent=BODY, alignment=TA_CENTER)
PART = ParagraphStyle("PART", fontName="DJSans-Bold", fontSize=26, leading=31,
                      textColor=NAVY, alignment=TA_LEFT, spaceBefore=0,
                      spaceAfter=10)
H1 = ParagraphStyle("H1", fontName="DJSans-Bold", fontSize=17.5, leading=22,
                    textColor=NAVY, spaceBefore=8, spaceAfter=12)
H2 = ParagraphStyle("H2", fontName="DJSans-Bold", fontSize=12.8, leading=16.5,
                    textColor=STEEL, spaceBefore=13, spaceAfter=5)
H3 = ParagraphStyle("H3", fontName="DJSans-Bold", fontSize=10.4, leading=13.5,
                    textColor=colors.HexColor("#34495e"), spaceBefore=9,
                    spaceAfter=3)
EQNUM = ParagraphStyle("eqnum", fontName="DJSerif", fontSize=9.4, alignment=2,
                       textColor=MIDGRY)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=15, bulletIndent=3,
                        spaceAfter=3)
CAP = ParagraphStyle("cap", fontName="DJSerif-It", fontSize=8.5, leading=11.5,
                     alignment=TA_CENTER, textColor=MIDGRY, spaceAfter=8,
                     spaceBefore=2)
NOTE = ParagraphStyle("note", parent=BODY, fontSize=9.1, leading=13.2,
                      leftIndent=9, rightIndent=9,
                      textColor=colors.HexColor("#33424f"))
REF = ParagraphStyle("ref", fontName="DJSerif", fontSize=8.8, leading=12.4,
                     alignment=TA_LEFT, leftIndent=16, firstLineIndent=-16,
                     spaceAfter=4.5)
CODE = ParagraphStyle("code", fontName="DJMono", fontSize=7.1, leading=9.3,
                      textColor=colors.HexColor("#1b2430"))
TCODE = ParagraphStyle("tcode", fontName="DJMono", fontSize=7.8, leading=10.6,
                       textColor=colors.HexColor("#1b2430"))
TOCH = ParagraphStyle("toch", fontName="DJSans-Bold", fontSize=16,
                      textColor=NAVY, spaceAfter=12)

#  Table-of-contents levels: part, chapter, section.
#  rightIndent reserves a gutter for the page number.  Without it, ReportLab
#  runs the leader dots to the frame edge and wraps them onto a line of their
#  own -- which is what a TOC of rows of dots means when you see one.
TOC_STYLES = [
    ParagraphStyle("toc0", fontName="DJSans-Bold", fontSize=10.5, leading=17,
                   textColor=NAVY, spaceBefore=8, rightIndent=26),
    ParagraphStyle("toc1", fontName="DJSerif", fontSize=9.3, leading=13.4,
                   leftIndent=13, rightIndent=26, textColor=INK),
    ParagraphStyle("toc2", fontName="DJSerif", fontSize=8.6, leading=12.2,
                   leftIndent=28, rightIndent=26, textColor=MIDGRY),
]

# =============================================================================
#  SECTION 5 -- THE STORY AND ITS HELPERS
# =============================================================================

story = []

#  Chapter/section numbering is automatic.  Hand-numbered headings in a
#  document this size go stale the moment a section is inserted, and a manual
#  whose cross-references drift is worse than one with none.
_counter = {"part": 0, "chapter": 0, "section": 0, "eq": 0,
            "figure": 0, "table": 0, "listing": 0}
_labels = {}                       # label -> displayed number, for references


def part(title, blurb=""):
    """Open a new Part on its own page: big number, rule, optional blurb.

    Note there is NO trailing PageBreak: ``chapter`` already begins with one,
    and emitting both leaves a blank page between every part title and its
    first chapter.
    """
    _counter["part"] += 1
    #  Chapters are numbered CONTINUOUSLY across the whole book, not restarted
    #  per part.  Cross-references in the text say "Chapter 24", and a reader
    #  holding a 100-page manual needs that to be unambiguous without also
    #  being told which part it lives in.  Resetting here would make every
    #  forward reference ambiguous between six different chapter 4s.
    #  Only break if something precedes this; a leading break on an empty
    #  story emits a blank first page.
    if story:
        story.append(PageBreak())
    story.append(Spacer(1, 58))
    story.append(Paragraph(f"PART {_roman(_counter['part'])}",
                           ParagraphStyle("partno", fontName="DJSans-Bold",
                                          fontSize=11, textColor=ACCENT,
                                          spaceAfter=8)))
    story.append(Paragraph(title, PART))
    dv = Table([[""]], colWidths=[USABLE_W])
    dv.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.6, ACCENT)]))
    story.append(dv)
    if blurb:
        story.append(Spacer(1, 14))
        story.append(Paragraph(blurb, ParagraphStyle(
            "partblurb", parent=BODY, fontSize=10.4, leading=16,
            textColor=colors.HexColor("#33424f"))))


def chapter(title, label=None):
    """Open a numbered chapter on a fresh page."""
    _counter["chapter"] += 1
    _counter["section"] = 0
    num = f"{_counter['chapter']}"
    if story:
        story.append(PageBreak())
    story.append(Paragraph(f"{num}.  {title}", H1))
    if label:
        _labels[label] = num
    _rule(1.1, ACCENT)
    story.append(Spacer(1, 7))
    return num


def section(title, label=None):
    """Open a numbered section within the current chapter."""
    _counter["section"] += 1
    num = f"{_counter['chapter']}.{_counter['section']}"
    story.append(Paragraph(f"{num}   {title}", H2))
    if label:
        _labels[label] = num
    return num


def _rule(width=0.7, colour=RULE):
    t = Table([[""]], colWidths=[USABLE_W])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), width, colour)]))
    story.append(t)


def _roman(n):
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def h3(t):
    story.append(Paragraph(t, H3))


def p(t):
    story.append(Paragraph(t, BODY))


def sp(h=6):
    story.append(Spacer(1, h))


def pb():
    story.append(PageBreak())


def cap(t):
    story.append(Paragraph(t, CAP))


def eq(tex, num=True, fontsize=14.5, label=None, src=None):
    """Place a display equation, numbered sequentially by default.

    Numbering is continuous through the document rather than per-chapter: the
    manual refers back to the stabilisation parameter and the weak form from
    several chapters away, and a flat sequence makes those references unique.

    ``src`` attaches the literature source, given as one or more citation
    keys (a string, or a sequence of strings).  It is rendered on its own line
    under the equation number, so a reader can see where a formula comes from
    without leaving the page.  Use ``src="derived"`` for a relation this
    project derives itself, and ``src=None`` only for notation and
    definitions -- an equation with a source that is neither cited nor
    labelled as derived is an unattributed claim.
    """
    img = eq_image(tex, fontsize=fontsize)
    if not num:
        sp(3)
        story.append(img)
        sp(4)
        return None
    _counter["eq"] += 1
    tag = str(_counter["eq"])
    if label:
        _labels[label] = tag
    #  A numbered display equation with no stated provenance is an
    #  unattributed claim.  Recorded rather than raised, so one omission does
    #  not stop a hundred-page build; build_manual reports the list at the end
    #  and the count is printed either way.
    if src is None:
        _uncited_eqs.append((tag, tex[:60]))

    right = f"({tag})"
    if src == "derived":
        right += ('<br/><font size=7 color="#566573">derived here</font>')
    elif src:
        keys = (src,) if isinstance(src, str) else tuple(src)
        right += "<br/>" + cite(*keys)

    tbl = Table([[img, Paragraph(right, EQNUM)]],
                colWidths=[USABLE_W * 0.79, USABLE_W * 0.21])
    tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                             ("ALIGN", (0, 0), (0, 0), "CENTER"),
                             ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                             ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                             ("TOPPADDING", (0, 0), (-1, -1), 3),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story.append(tbl)
    return tag


def ref(label):
    """Return the number assigned to a label, or '?' if it is not yet set."""
    return _labels.get(label, "?")


def bullets(items):
    for item in items:
        story.append(Paragraph(item, BULLET, bulletText="\u2022"))
    sp(3)


def numbered(items):
    for i, item in enumerate(items, 1):
        story.append(Paragraph(item, BULLET, bulletText=f"{i}."))
    sp(3)


def note(text, colour=ACCENT, background=LIGHT):
    """A callout box with a coloured spine: asides, warnings, key results."""
    box = Table([[Paragraph(text, NOTE)]], colWidths=[USABLE_W])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), background),
                             ("BOX", (0, 0), (-1, -1), 0.6, RULE),
                             ("LEFTPADDING", (0, 0), (-1, -1), 9),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                             ("TOPPADDING", (0, 0), (-1, -1), 6),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                             ("LINEBEFORE", (0, 0), (0, -1), 2.6, colour)]))
    story.append(box)
    sp(7)


def warn(text):
    """A callout for a trap, a limitation, or a result that must not be quoted."""
    note(text, colour=SEVHI, background=colors.HexColor("#fbeeec"))


def keyresult(text):
    """A callout for a verified, quotable measurement."""
    note(text, colour=SEVLO, background=colors.HexColor("#eef7f0"))


# -----------------------------------------------------------------------------
#  Inline markup helpers.  ReportLab paragraphs accept a small HTML subset.
# -----------------------------------------------------------------------------

def it(s):
    return f'<font face="DJSerif-It">{s}</font>'


def bd(s):
    return f'<font face="DJSerif-Bold">{s}</font>'


def mono(s):
    return f'<font face="DJMono" size=8.4>{html.escape(str(s))}</font>'


def code_ref(s):
    """Cite a source location, e.g. code_ref('femlib/fem/solver.py:412')."""
    return f'<font face="DJMono" size=8.0 color="#2c5f8a">{html.escape(s)}</font>'


# -----------------------------------------------------------------------------
#  Literature citations.
#
#  The solver already owns a 92-entry bibliography in femlib/references.py, and
#  the code cites it by key.  The manual cites the SAME keys, resolved through
#  the SAME module, so a citation in the prose and a citation in the source can
#  never disagree -- and a typo in a key fails the build here rather than
#  printing a bracketed word that looks like a reference and is not.
# -----------------------------------------------------------------------------

_REFS = None
_cited = set()                      # keys actually used, for the coverage report


def _load_refs():
    global _REFS
    if _REFS is None:
        import importlib
        _REFS = importlib.import_module("femlib.references")
    return _REFS


def cite(*keys):
    """Render one or more citation keys as [Key] or [Key1, Key2].

    Raises on an unknown key.  That is the point: a bibliography whose keys
    are not checked degrades silently into decoration.
    """
    refs = _load_refs()
    out = []
    for key in keys:
        if key not in refs.REFS:
            raise KeyError(
                f"cite(): unknown reference key {key!r}. "
                f"Add it to femlib/references.py or fix the spelling.")
        _cited.add(key)
        out.append(key)
    body = ", ".join(out)
    return (f'<font face="DJSerif" size=8.6 color="#2c5f8a">'
            f'[{html.escape(body)}]</font>')


def citation_coverage():
    """Return (n_cited, n_total, sorted list of uncited keys)."""
    refs = _load_refs()
    total = set(refs.REFS)
    return len(_cited), len(total), sorted(total - _cited)


SUB = lambda s: f"<sub rise=-1 size=6.6>{s}</sub>"          # noqa: E731
SUP = lambda s: f"<super size=6.6>{s}</super>"              # noqa: E731


# =============================================================================
#  SECTION 6 -- TABLES, CODE LISTINGS, FIGURES
# =============================================================================

def table(data, widths=None, header=True, fontsize=8.2, aligns=None,
          caption=None, zebra=True):
    """A styled table.  `data` may hold strings or ready-made flowables.

    Strings are wrapped in Paragraphs so that long cells WRAP rather than
    overflowing the frame -- with a fixed column width, an unwrapped cell in
    ReportLab silently runs off the page edge instead of erroring.
    """
    ncols = len(data[0])
    if widths is None:
        widths = [USABLE_W / ncols] * ncols
    cell_style = ParagraphStyle("cell", fontName="DJSerif", fontSize=fontsize,
                                leading=fontsize * 1.32, textColor=INK)
    head_style = ParagraphStyle("head", fontName="DJSans-Bold",
                                fontSize=fontsize, leading=fontsize * 1.32,
                                textColor=colors.white)
    body = []
    for r, row in enumerate(data):
        out = []
        for cell in row:
            if isinstance(cell, str):
                st = head_style if (header and r == 0) else cell_style
                out.append(Paragraph(cell, st))
            else:
                out.append(cell)
        body.append(out)

    ts = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("GRID", (0, 0), (-1, -1), 0.4, RULE),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
          ("LEFTPADDING", (0, 0), (-1, -1), 5),
          ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if header:
        ts += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
        if zebra:
            ts.append(("ROWBACKGROUNDS", (0, 1), (-1, -1),
                       [colors.white, LIGHT]))
    if aligns:
        for col, al in aligns.items():
            ts.append(("ALIGN", (col, 0), (col, -1), al))
    t = Table(body, colWidths=widths, repeatRows=1 if header else 0)
    t.setStyle(TableStyle(ts))
    story.append(t)
    if caption:
        _counter["table"] += 1
        cap(f"Table {_counter['table']}. {caption}")
    else:
        sp(8)


def code_listing(source, first_lineno=1, caption=None, fontsize=7.1,
                 keep=False):
    """A code listing with a line-number gutter, on parchment.

    Line numbers are REAL source line numbers (pass ``first_lineno``), so a
    listing in the manual can be opened at the same line in the file.  That is
    the whole point of a code walkthrough: a listing whose numbers do not match
    the file sends the reader hunting.
    """
    rows = []
    lines = source.rstrip("\n").split("\n")
    for i, line in enumerate(lines):
        n = first_lineno + i
        txt = html.escape(line.rstrip()).replace(" ", "&nbsp;") or "&nbsp;"
        style = ParagraphStyle("cl", parent=CODE, fontSize=fontsize,
                               leading=fontsize * 1.31)
        rows.append([Paragraph(f'<font color="#9aa7b3">{n:>4}</font>', style),
                     XPreformatted(txt, style)])
    t = Table(rows, colWidths=[26, USABLE_W - 26])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODEBG),
                           ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                           ("LINEAFTER", (0, 0), (0, -1), 0.5, RULE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 0.6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    story.append(KeepTogether(t) if keep else t)
    if caption:
        _counter["listing"] += 1
        cap(f"Listing {_counter['listing']}. {caption}")
    else:
        sp(7)


def shell(text, caption=None):
    """A terminal transcript: commands and their output, in monospace."""
    style = ParagraphStyle("sh", fontName="DJMono", fontSize=7.6, leading=10.2,
                           textColor=colors.HexColor("#10243a"))
    body = html.escape(text.rstrip("\n")).replace(" ", "&nbsp;")
    t = Table([[XPreformatted(body, style)]], colWidths=[USABLE_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1),
                            colors.HexColor("#eef2f6")),
                           ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(t)
    if caption:
        cap(caption)
    else:
        sp(7)


def source_excerpt(relpath, start, end, caption=None, dedent=True,
                   fontsize=7.1):
    """Pull real lines out of a real source file and typeset them.

    Excerpting from the FILE rather than from a copy in the manual is what
    stops the walkthrough drifting out of date: if the code moves, the listing
    moves with it, and if the file is gone the build fails loudly here instead
    of shipping a plausible-looking listing of code that no longer exists.
    """
    path = os.path.join(ROOT, relpath.replace("/", os.sep))
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    chunk = lines[start - 1:end]
    if dedent and chunk:
        indents = [len(ln) - len(ln.lstrip()) for ln in chunk if ln.strip()]
        cut = min(indents) if indents else 0
        chunk = [ln[cut:] if len(ln) > cut else ln for ln in chunk]
    code_listing("".join(chunk), first_lineno=start,
                 caption=caption or f"{relpath}, lines {start}\u2013{end}",
                 fontsize=fontsize)


def figure(draw_fn, width_frac=0.82, caption=None, dpi=200):
    """Render a matplotlib figure to PNG and place it centred.

    ``draw_fn(ax)`` receives a single axes.  Diagrams are drawn rather than
    screenshotted so the manual rebuilds from source with no binary assets.
    """
    _counter["figure"] += 1
    path = os.path.join(EQDIR, f"fig_{_counter['figure']:03d}.png")
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    draw_fn(ax)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.06,
                facecolor="white")
    plt.close(fig)
    iw, ih = ImageReader(path).getSize()
    w = USABLE_W * width_frac
    h = ih * (w / iw)
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    story.append(img)
    if caption:
        cap(f"Figure {_counter['figure']}. {caption}")
    else:
        sp(6)


def bib_entry(text):
    story.append(Paragraph(text, REF))


# =============================================================================
#  SECTION 7 -- PAGE FURNITURE AND THE DOCUMENT TEMPLATE
# =============================================================================

TITLE_SHORT = "UnifiedSolver \u2014 Theory, Numerics and Reference Manual"


def _furniture(canvas, doc):
    """Running footer: hairline, short title, page number."""
    canvas.saveState()
    w, _ = PAGE
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, 13 * mm, w - MARGIN, 13 * mm)
    canvas.setFont("DJSans", 7.3)
    canvas.setFillColor(MIDGRY)
    canvas.drawString(MARGIN, 9.4 * mm, TITLE_SHORT)
    canvas.drawRightString(w - MARGIN, 9.4 * mm, f"{doc.page}")
    canvas.restoreState()


def _furniture_title(canvas, doc):
    """Title page: navy band with an accent underline, no page number."""
    canvas.saveState()
    w, h = PAGE
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 15 * mm, w, 15 * mm, fill=1, stroke=0)
    canvas.setFillColor(ACCENT)
    canvas.rect(0, h - 16.3 * mm, w, 1.3 * mm, fill=1, stroke=0)
    canvas.restoreState()


class ManualTemplate(BaseDocTemplate):
    """Document template that feeds headings to the table of contents.

    ReportLab builds a TOC by having flowables NOTIFY the document as they are
    laid out, then running the whole build twice so the page numbers settle.
    That is why the build calls multiBuild rather than build.
    """

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        name = flowable.style.name
        text = flowable.getPlainText()
        if name == "PART":
            self.notify("TOCEntry", (0, text, self.page))
        elif name == "H1":
            self.notify("TOCEntry", (1, text, self.page))
        elif name == "H2":
            self.notify("TOCEntry", (2, text, self.page))


def toc_page(title="Contents"):
    """Insert the table of contents.  Populated on the second build pass."""
    story.append(Paragraph(title, TOCH))
    _rule(1.1, ACCENT)
    sp(10)
    toc = TableOfContents()
    toc.levelStyles = TOC_STYLES
    toc.dotsMinLevel = 1
    story.append(toc)
    story.append(PageBreak())


def build(outpath, title, author="Ali Malakouti Khah"):
    """Run the two-pass build and report any equation that failed to render."""
    doc = ManualTemplate(outpath, pagesize=PAGE,
                         leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=20 * mm, bottomMargin=19 * mm,
                         title=title, author=author)
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  id="main")
    doc.addPageTemplates([
        PageTemplate(id="title", frames=[frame], onPage=_furniture_title),
        PageTemplate(id="body", frames=[frame], onPage=_furniture),
    ])
    doc.multiBuild(story)

    if _eq_failures:
        print(f"\n  [{len(_eq_failures)} EQUATION(S) FAILED TO RENDER]")
        for tex, err in _eq_failures:
            print(f"    {tex[:70]}  ->  {err}")
    n_eq = _counter["eq"]
    n_ok = n_eq - len(_uncited_eqs)
    print(f"  equations: {n_ok} of {n_eq} carry a source")
    if _uncited_eqs:
        print(f"  [{len(_uncited_eqs)} UNCITED EQUATION(S)] -- add src= or "
              f"src='derived':")
        for tag, tex in _uncited_eqs:
            print(f"    ({tag})  {tex}")
    n_cited, n_total, uncited = citation_coverage()
    print(f"  bibliography: {n_cited} of {n_total} entries cited in the text")
    return doc.page
