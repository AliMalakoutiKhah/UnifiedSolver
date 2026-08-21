# -*- coding: utf-8 -*-
"""
PART II -- MATHEMATICAL FOUNDATIONS

From the conservation laws to a linear system, assuming only vector calculus
and linear algebra.  A reader who already knows finite elements can skim to
Chapter 8, which is where this solver's specific choices begin.
"""

from style import (cite, bd, bullets, chapter, code_ref, eq, h3, it, keyresult, mono,
                   note, numbered, p, part, section, shell, sp, source_excerpt,
                   table, warn)


def build():
    part("Mathematical Foundations",
         "The governing equations, why they are hard, and how the finite "
         "element method turns them into a matrix. Nothing here is specific "
         "to this codebase until Chapter 8; the aim is that a reader who has "
         "never written a solver can follow every step from Newton's second "
         "law to the sparse system that SciPy factorises.")

    _ch_governing()
    _ch_weak_form()
    _ch_fem()
    _ch_elements()
    _ch_meshes()


# =============================================================================
def _ch_governing():
    chapter("The Governing Equations", label="ch:governing")

    p("Fluid motion is Newton's second law and the conservation of mass, "
      "written for a continuum. This chapter derives the form the solver "
      "actually discretises and defines every symbol used later.")

    section("Conservation of mass")
    p("Take a fixed region of space. Mass inside it changes only by flux "
      "across its boundary. Shrinking the region to a point gives the "
      "continuity equation, where " + it("ρ") + " is density and " +
      it("u") + " = (u, v) the velocity:")
    eq(r"\frac{\partial \rho}{\partial t} + \nabla\cdot(\rho\,\mathbf{u}) = 0",
       label="eq:continuity", src="BirdStewart07")

    p("For a liquid at ordinary speeds, density is very nearly constant. "
      "Setting " + it("ρ") + " constant collapses this to a purely kinematic "
      "statement — the velocity field is divergence-free:")
    eq(r"\nabla\cdot\mathbf{u} \;=\; \frac{\partial u}{\partial x} + "
       r"\frac{\partial v}{\partial y} \;=\; 0", label="eq:incompressible", src="ZTN14")

    note("Equation " + mono("(2)") + " contains no time derivative and no "
         "pressure. It is a " + bd("constraint") + " on the velocity field, "
         "not an evolution equation. Everything difficult about incompressible "
         "flow follows from that one fact, and Chapter 11 is devoted to it.")

    section("Conservation of momentum")
    p("Newton's second law for a fluid parcel. The acceleration of a parcel "
      "is its local rate of change plus the rate at which it is carried into "
      "regions of different velocity — the " + it("material derivative") + ":")
    eq(r"\frac{D\mathbf{u}}{Dt} \;=\; \frac{\partial \mathbf{u}}{\partial t} "
       r"+ (\mathbf{u}\cdot\nabla)\,\mathbf{u}", label="eq:material", src="BirdStewart07")

    p("The second term is nonlinear in " + it("u") + ", and it is the source "
      "of turbulence, vortex shedding and essentially every interesting "
      "phenomenon in this manual. Balancing this against surface and body "
      "forces gives the incompressible Navier-Stokes momentum equation:")
    eq(r"\rho\left(\frac{\partial \mathbf{u}}{\partial t} + "
       r"(\mathbf{u}\cdot\nabla)\mathbf{u}\right) = -\nabla p + "
       r"\mu\,\nabla^{2}\mathbf{u} + \mathbf{f}", label="eq:ns", src=("ZTN14", "BirdStewart07"))

    table([
        ["Symbol", "Meaning", "Units (SI)"],
        [it("u") + " = (u, v)", "velocity", "m/s"],
        [it("p"), "pressure", "Pa"],
        [it("ρ"), "density", "kg/m³"],
        [it("μ"), "dynamic viscosity", "Pa·s"],
        [it("ν") + " = " + it("μ/ρ"), "kinematic viscosity", "m²/s"],
        [it("f"), "body force per unit volume (gravity, Lorentz, surface "
                  "tension)", "N/m³"],
    ], widths=[85, None, 78], caption="Notation used throughout this manual.")

    h3("What each term does")
    bullets([
        bd("Unsteady term") + " " + it("ρ ∂u/∂t") + " — inertia of the local "
        "field. Dropped entirely for a steady solve.",
        bd("Convection") + " " + it("ρ(u·∇)u") + " — transport of momentum by "
        "the flow itself. Nonlinear, and the reason a solve needs Picard or "
        "Newton iteration (Chapter 13).",
        bd("Pressure gradient") + " " + it("−∇p") + " — pressure is not a "
        "thermodynamic variable here. It is the Lagrange multiplier that "
        "enforces equation " + mono("(2)") + ", and it takes whatever value "
        "makes the velocity divergence-free.",
        bd("Viscous term") + " " + it("μ∇²u") + " — diffusion of momentum. "
        "Smooths the field and is what makes the problem well-posed at a "
        "no-slip wall.",
    ])

    section("The Reynolds number")
    p("Non-dimensionalising with a length " + it("L") + " and a speed " +
      it("U") + " leaves a single parameter:")
    eq(r"Re \;=\; \frac{\rho U L}{\mu} \;=\; \frac{U L}{\nu} \;=\; "
       r"\frac{\text{inertial forces}}{\text{viscous forces}}",
       label="eq:reynolds", src="BirdStewart07")

    p("This one number decides the character of the solution, and it "
      "determines which chapters of this manual apply to a given run.")

    table([
        ["Regime", "Behaviour", "Relevant chapters"],
        [mono("Re") + " ≪ 1", "Stokes flow; convection negligible; the "
         "problem is linear and symmetric", "8, 9"],
        [mono("Re") + " ≈ 20", "Steady, attached or mildly separated. The "
         "primary cylinder benchmark.", "24"],
        [mono("Re") + " ≳ 47", "The cylinder wake becomes unstable: periodic "
         "vortex shedding", "25, 26"],
        [mono("Re") + " ≳ 1000", "Turbulence models become meaningful; below "
         "this the oracle warns", "15, 16"],
        [mono("Re") + " ≳ 5000", "A laminar 2-D computation here is an "
         "under-resolved DNS, not a laminar flow", "14, 16"],
    ], widths=[70, None, 78],
       caption="Flow regimes. The oracle enforces the boundaries at "
               "Re = 1000 and Re = 5000 as warnings.")

    warn("The benchmark convention matters and has caused a real error in "
         "this project. Schäfer and Turek define " + mono("Re = ū D / ν") +
         " using the " + bd("mean") + " inlet velocity " + mono("ū = 0.2") +
         ", while the parabolic inlet " + it("peak") + " is 1.5 × that. "
         "Running at " + mono("U = 1.0") + " against a benchmark defined at "
         + mono("0.2") + " made the pressure drop wrong by exactly "
         + mono("(1/0.2)² = 25") + ". The number looked like a solver bug for "
         "some time. See " + code_ref("femlib/fem/mesh.py:302") + ", where the "
         "convention is recorded beside the geometry.")


# =============================================================================
def _ch_weak_form():
    chapter("From Strong Form to Weak Form", label="ch:weak")

    p("The finite element method does not discretise equations " +
      mono("(2)") + " and " + mono("(4)") + " directly. It discretises an "
      "integral restatement of them. This chapter explains why that is worth "
      "doing and derives the form the code assembles.")

    section("Why not just difference the derivatives?")
    p("Two reasons, one practical and one mathematical.")

    numbered([
        bd("Geometry.") + " A finite difference stencil wants a structured "
        "grid. The primary geometry here is a circular cylinder in a channel, "
        "and a tensor-product grid cannot conform to a circle — the oracle "
        "refuses that combination outright (Chapter 17). Unstructured "
        "triangles conform to anything.",
        bd("Smoothness.") + " Equation " + mono("(4)") + " contains a second "
        "derivative, so the strong form demands a twice-differentiable "
        "solution. The weak form moves one derivative onto a test function by "
        "integration by parts, so the solution need only be "
        "once-differentiable. That is a genuinely larger space, and it is "
        "where the finite element solution lives.",
    ])

    section("Multiply by a test function and integrate")
    p("Take equation " + mono("(4)") + ", multiply by an arbitrary " +
      it("test function") + " " + it("w") + " that vanishes where velocity is "
      "prescribed, and integrate over the domain Ω. Do the same for " +
      mono("(2)") + " with a pressure test function " + it("q") + ". "
      "Integrating the viscous and pressure terms by parts gives the weak "
      "form: find " + it("u") + ", " + it("p") + " such that for all " +
      it("w") + ", " + it("q") + ",")

    eq(r"\int_\Omega \rho\,\mathbf{w}\cdot\frac{\partial\mathbf{u}}{\partial t}"
       r"\,d\Omega + \int_\Omega \rho\,\mathbf{w}\cdot(\mathbf{u}\cdot\nabla)"
       r"\mathbf{u}\,d\Omega + \int_\Omega \mu\,\nabla\mathbf{w}:\nabla"
       r"\mathbf{u}\,d\Omega - \int_\Omega p\,\nabla\cdot\mathbf{w}\,d\Omega "
       r"= \int_\Omega \mathbf{w}\cdot\mathbf{f}\,d\Omega + \int_{\Gamma_N} "
       r"\mathbf{w}\cdot\mathbf{t}\,d\Gamma", label="eq:weakmom",
       fontsize=12.5, src=("ZTN14", "Reddy19"))
    eq(r"\int_\Omega q\,\nabla\cdot\mathbf{u}\,d\Omega \;=\; 0",
       label="eq:weakmass", src=("ZTN14", "Reddy19"))

    p("Three things happened, and each matters later.")
    bullets([
        "The viscous term now has " + bd("one derivative on each side") +
        ". It is symmetric in " + it("w") + " and " + it("u") + ", which is "
        "why the viscous matrix comes out symmetric positive definite.",
        "The pressure term lost its gradient. Pressure now appears "
        "undifferentiated, so it may be approximated in a " + bd("lower-order "
        "space") + " than velocity — this is exactly what the Taylor-Hood "
        "pair does.",
        "A boundary integral " + it("∫ w·t dΓ") + " appeared, where " +
        it("t") + " is the surface traction. On a boundary where nothing is "
        "prescribed this term is simply omitted, which silently imposes zero "
        "traction — the " + bd("do-nothing") + " outflow condition.",
    ])

    keyresult("The do-nothing condition is why this solver needs no explicit "
              "outflow boundary condition, and why " + mono("pin_pressure") +
              " at " + code_ref("femlib/fem/assembly.py:1069") + " does nothing "
              "when an outflow is present: a do-nothing outlet fixes the "
              "pressure level naturally, and pinning it as well would "
              "over-constrain the system.")

    section("The saddle-point structure")
    p("Discretising " + mono("(6)") + " and " + mono("(7)") + " produces a "
      "block system whose shape governs everything in Chapter 11:")
    eq(r"\begin{bmatrix} A & B^{T} \\ B & 0 \end{bmatrix}"
       r"\begin{bmatrix} \mathbf{u} \\ p \end{bmatrix} = "
       r"\begin{bmatrix} \mathbf{f} \\ 0 \end{bmatrix}", label="eq:saddle", src=("Elman14", "GreshoSani00"))

    p("The zero block is the whole difficulty. It is there because the "
      "continuity equation contains no pressure. The matrix is symmetric but "
      + bd("indefinite") + " — it has both positive and negative eigenvalues "
      "— so it is not positive definite and standard iterative methods for "
      "SPD systems do not apply. Worse, the system is only solvable if the "
      "velocity and pressure spaces are compatible in a precise sense. That "
      "compatibility is the inf-sup condition " + cite("GreshoSani00", "Elman14") + ", and violating it is the single "
      "most common way to produce a plausible, converged, wrong answer.")


# =============================================================================
def _ch_fem():
    chapter("The Finite Element Method", label="ch:fem")

    p("The weak form holds for " + it("all") + " test functions in an "
      "infinite-dimensional space. The finite element method replaces that "
      "space with a finite-dimensional one built from simple local pieces.")

    section("Basis functions and the discrete unknown")
    p("Partition Ω into elements — triangles or quadrilaterals. On each node "
      "define a basis function " + it("N") + SUB_A() + " that equals 1 at "
      "node " + it("a") + ", zero at every other node, and is a low-order "
      "polynomial inside each element. Then approximate:")
    eq(r"\mathbf{u}^{h}(x,y) = \sum_{a} N_a(x,y)\,\mathbf{u}_a, \qquad "
       r"p^{h}(x,y) = \sum_{b} \hat{N}_b(x,y)\,p_b", label="eq:expansion", src=("Hutton04", "Reddy19"))

    p("The unknowns are now the nodal values " + it("u") + SUB_A() + " and " +
      it("p") + SUB_B() + " — a finite list of numbers. Choosing the test "
      "functions from the same set (the " + it("Galerkin") + " choice) turns "
      "the weak form into one algebraic equation per unknown.")

    section("Two properties every basis must have")
    p("These are not conveniences; they are the reason the method converges, "
      "and they are the first things " + code_ref("femlib/fem/elements.py") +
      " checks.")

    table([
        ["Property", "Statement", "Why it matters"],
        ["Partition of unity", mono("Σ N_a(ξ,η) = 1") + " everywhere",
         "The basis can represent a constant. Without it, a uniform flow is "
         "not in the approximation space."],
        ["Gradient partition", mono("Σ ∇N_a = 0"),
         "A constant field has zero gradient. Follows from the above but is "
         "checked separately because it catches errors in the differentiated "
         "basis."],
        ["Cardinality", mono("N_a(node_b) = δ_ab"),
         "Nodal values " + it("are") + " the coefficients, so boundary "
         "conditions can be imposed by setting entries directly."],
        ["Linear reproduction", mono("Σ N_a x_a = x"),
         "The basis reproduces linear fields exactly, which is what makes the "
         "method at least first-order accurate."],
    ], widths=[90, 130, None],
       caption="Verified for every element at tolerance 1e-12 by "
               "verify_element, femlib/fem/elements.py:755.")

    note("The sample points used for these checks are deliberately irrational "
         "— " + mono("(0.3137, −0.5921)") + " and similar, at " +
         code_ref("femlib/fem/elements.py:773") + ". Testing at nodes or at "
         "symmetric points can let an error cancel; testing at an arbitrary "
         "interior point cannot.")

    section("The isoparametric map")
    p("Basis functions are defined once on a " + it("reference") + " element "
      "— the unit triangle or the square [−1,1]². Each physical element is "
      "the image of that reference element under a map built from the " +
      bd("same") + " basis functions:")
    eq(r"\mathbf{x}(\xi,\eta) = \sum_a N_a(\xi,\eta)\,\mathbf{x}_a",
       label="eq:isopar", src=("Bathe96", "Hutton04"))

    p("This is the " + it("isoparametric") + " idea: geometry and solution "
      "share an interpolation. Derivatives transform through the Jacobian "
      + it("J") + " = ∂x/∂ξ, and integrals pick up its determinant:")
    eq(r"\nabla_x N_a = J^{-T}\,\nabla_\xi N_a, \qquad "
       r"\int_{\Omega^e} f\,d\Omega = \int_{\hat\Omega} f\,|\det J|\,d\hat\Omega",
       label="eq:jacobian", src=("Bathe96", "ZienkiewiczV1"))

    keyresult("Because geometry uses the same basis as the solution, "
              + bd("element order changes the geometry") + ". A "
              "straight-sided P1 triangle turns a circle into a polygon; P2 "
              "curves the edge by projecting mid-side nodes onto the true "
              "arc. Measured on the cylinder mesh: P1 gives area " +
              mono("0.894235") + ", P2 gives " + mono("0.894146") +
              ", against the exact " + mono("0.894146") + ". On a square "
              "block both are exact and the choice would be invisible.")

    p("The projection is done by " + mono("elevate_to_p2") + " at " +
      code_ref("femlib/fem/mesh.py:1108") + ", and only for edges whose " +
      bd("both") + " endpoints lie on the arc — a mid-side node on an edge "
      "with one endpoint inside the domain must not be moved.")

    section("Numerical quadrature")
    p("The integrals are evaluated by Gauss quadrature — a weighted sum at "
      "sample points, exact for polynomials up to a known degree. Quadrilateral "
      "rules are tensor products of the 1-D Gauss-Legendre rule, taken from "
      + mono("numpy.polynomial.legendre.leggauss") + " rather than typed by "
      "hand, because hand-entered abscissae are a classic source of silent "
      "low-order error (" + code_ref("femlib/fem/elements.py:99") + ").")

    p("Triangle rules are tabulated by degree at " +
      code_ref("femlib/fem/elements.py:158") + ". They are verified against a "
      "closed form that leaves no room for judgement — the exact integral of "
      "a monomial over the reference triangle:")
    eq(r"\int_{\hat T} \xi^{i}\eta^{j}\,d\hat\Omega \;=\; "
       r"\frac{i!\,j!}{(i+j+2)!}", label="eq:dirichlet", src="Hutton04")

    warn("The degree-3 triangle rule has a " + bd("negative weight") + " at "
         "the centroid (" + mono("−27/96") + "). This is correct and "
         "intentional, but a negative weight can produce a negative 'mass' "
         "for a positive integrand, so the code prefers the 6-point degree-4 "
         "rule where positivity matters (" + code_ref("femlib/fem/elements.py:153")
         + "). P2 elements default to the degree-5 rule 'for safety on curved "
         "elements'.")


def SUB_A():
    return "<sub rise=-1 size=6.6>a</sub>"


def SUB_B():
    return "<sub rise=-1 size=6.6>b</sub>"


# =============================================================================
def _ch_elements():
    chapter("The Element Library", label="ch:elements")

    p("Five element families are implemented, registered in the dictionary " +
      mono("ELEMENTS") + " at " + code_ref("femlib/fem/elements.py:555") + ". "
      "This chapter gives each one's shape functions exactly as coded, "
      "because the formulas are short enough to read and checking them "
      "against a textbook is a five-minute exercise worth doing.")

    section("The five families")
    table([
        ["Key", "Cell", "Nodes", "Order", "Role"],
        [mono("P1"), "triangle", "3", "1",
         "Linear. Cheapest; constant gradients."],
        [mono("P2"), "triangle", "6", "2",
         "Quadratic. Curves the boundary; the workhorse for accuracy."],
        [mono("P1B"), "triangle", "4", "1",
         "MINI: P1 plus an interior bubble, to satisfy inf-sup."],
        [mono("Q1"), "quad", "4", "1", "Bilinear."],
        [mono("Q2"), "quad", "9", "2", "Biquadratic, tensor-product."],
    ], widths=[45, 62, 45, 42, None],
       caption="femlib/fem/elements.py:555-573. Velocity element; pressure is one "
               "order lower.")

    section("Triangles: barycentric coordinates")
    p("Write " + mono("L1 = 1−ξ−η") + ", " + mono("L2 = ξ") + ", " +
      mono("L3 = η") + ". These are the barycentric coordinates: each is 1 at "
      "its own vertex and 0 at the others, and they sum to 1 identically — "
      "so partition of unity is automatic. P1 is simply the three of them.")

    source_excerpt("femlib/fem/elements.py", 376, 390,
                   caption="P2 shape functions, femlib/fem/elements.py:376. The "
                           "vertex functions vanish at the mid-side nodes "
                           "because of the (2L−1) factor.")

    p("The P2 vertex functions " + mono("L(2L−1)") + " are zero when " +
      mono("L = 1/2") + ", which is exactly where the mid-side nodes sit, so "
      "cardinality holds. The mid-side functions " + mono("4L_i L_j") + " peak "
      "at 1 on their own edge midpoint.")

    h3("The MINI element and its bubble")
    p("MINI is P1 enriched with a cubic " + it("bubble") + " that vanishes on "
      "the entire element boundary, " + mono("b = 27 L1 L2 L3") + ". The "
      "vertex functions are corrected so the set still reproduces linears:")
    source_excerpt("femlib/fem/elements.py", 431, 438,
                   caption="femlib/fem/elements.py:431. The bubble exists purely "
                           "to satisfy the inf-sup condition — see Chapter 11.")

    note(bd("The bubble is not statically condensed.") + " Textbooks "
         "eliminate it element-by-element, which is exact for Stokes. Here " +
         mono("self.condense = False") + " (" +
         code_ref("femlib/fem/assembly.py:160") + ") and the bubble is kept as a "
         "global unknown, because condensation is circular once the problem "
         "is nonlinear: convection, SUPG and the Newton reaction all need to "
         "evaluate the full four-node basis. The cost is about 40% more "
         "velocity degrees of freedom, and it is stated rather than hidden.")

    section("Quadrilaterals: tensor products")
    p("Q1 is " + mono("¼(1+sξ)(1+tη)") + " with " + mono("(s,t)") + " the "
      "corner signs. Q2 is the tensor product of the 1-D quadratic Lagrange "
      "basis with itself, giving 4 corners, 4 mid-sides and 1 centre node.")

    section("Jacobians, and the check that a mesh is not tangled")
    p("Two functions carry the map. " + mono("jacobian_data") + " at " +
      code_ref("femlib/fem/elements.py:606") + " returns the inverse Jacobian and "
      "its determinant; " + mono("push_forward") + " at " +
      code_ref("femlib/fem/elements.py:647") + " applies it. They are separate so "
      "that a mixed formulation can push forward two different bases through "
      "one Jacobian — the geometry is defined by the velocity basis.")

    warn("Both raise " + mono("ValueError") + " if any " + mono("detJ ≤ 0") +
         ", naming the offending element. A non-positive determinant means "
         "the element is inverted or its nodes are ordered clockwise. Left "
         "unchecked it produces negative 'areas' that silently cancel real "
         "ones — the mesh area check would then pass on a broken mesh.")


# =============================================================================
def _ch_meshes():
    chapter("Geometry, Meshing and Mesh Independence", label="ch:mesh")

    p("Seven geometries are built in, each because some verification needs "
      "the domain for which its reference answer exists. This chapter covers "
      "how meshes are generated, why they are graded, and how the solver "
      "demonstrates that an answer no longer depends on the mesh.")

    section("The geometries")
    table([
        ["Geometry", "Extent", "Purpose and reference"],
        [mono("cylinder_channel"), "2.2 × 0.41, circle r = 0.05 at (0.2, 0.2)",
         bd("Primary.") + " Drag, lift, Strouhal. Schäfer &amp; Turek (1996)"],
        [mono("block_channel"), "20 × 2.5, block [3,4]×[0,1]",
         "Continuity with the earlier solvers in this project " + cite("Ateshian18")],
        [mono("lid_cavity"), "1 × 1",
         "Isolates convection-diffusion-pressure coupling " + cite("Ghia82")],
        [mono("backward_step"), "30 × 1, inlet on the upper half",
         "Reattachment length; a real test of the outflow condition " + cite("Gartling90")],
        [mono("plane_channel"), "4 × 1",
         "Poiseuille (exact); turbulent channel log law " + cite("MoserKimMansour99")],
        [mono("unit_square"), "1 × 1", "Manufactured solutions. Roache (2002)"],
        [mono("bubble_channel"), "1 × 2",
         "Rising bubble: circularity, centre of mass. Hysing (2009)"],
    ], widths=[105, 130, None], caption="femlib/fem/mesh.py:293-393.")

    h3("Why the cylinder is primary")
    p("Two reasons, both of which make the solver's options " + it("matter") +
      " rather than being decorative.")
    numbered([
        bd("A curved boundary makes element order consequential.") + " As "
        "Chapter 7 showed, P1 turns the circle into a polygon and P2 recovers "
        "the exact area to six digits. On a square block both are exact, so "
        "the choice would be invisible.",
        bd("Separation is predicted, not pinned.") + " A sharp corner fixes "
        "the separation point regardless of the turbulence model, so every "
        "model gives nearly the same answer — which defeats the purpose of "
        "offering a choice. On a smooth cylinder the separation angle is "
        "model-dependent.",
    ])

    note("The cylinder centre is at " + mono("(0.2, 0.2)") + " in a channel "
         "of height " + mono("0.41") + " — deliberately 0.005 " + it("below") +
         " mid-height. That asymmetry is in the benchmark definition and it "
         "is what triggers shedding at " + mono("Re = 100") + " without "
         "waiting for round-off to break the symmetry.")

    section("Mesh generation")
    p(mono("generate()") + " at " + code_ref("femlib/fem/mesh.py:1222") +
      " is the single entry point. Structured meshes are graded tensor "
      "products; unstructured triangles are generated by point insertion with "
      "a size function, Lloyd relaxation, and Delaunay triangulation "
      + cite("Delaunay34", "Persson04", "Shewchuk02") + ". "
      "Unstructured " + it("quadrilaterals") + " raise " +
      mono("NotImplementedError") + " deliberately.")

    shell("from femlib import mesh as meshmod\n"
          "from femlib.config import Geometry, MeshType\n\n"
          "m = meshmod.generate(Geometry.CYLINDER_CHANNEL,\n"
          "                     MeshType.UNSTRUCTURED_TRI,\n"
          "                     element_name=\"P2\",\n"
          "                     h_target=0.02, refine=1.0, grade=True)\n"
          "print(m.n_nodes, m.n_elements)\n"
          "print(m.quality_report())")

    h3("Grading, and a bug it once hid")
    p("Cells are clustered towards walls, because a boundary layer is where "
      "the gradients are. " + mono("graded_1d") + " at " +
      code_ref("femlib/fem/mesh.py:534") + " solves for the growth ratio by "
      "bisection rather than using a cosine law — the earlier cosine version "
      "had a first interval of order " + mono("1/n²") + ", so max/min "
      "interval ratios ran 6.3, 12.7, 25.5, 50.9 as the mesh refined, and "
      "minimum angles fell to 1.8°.")

    warn(bd("The boundary-layer thickness must be relative, not absolute.") +
         " With an absolute 0.05 layer, the number of cells across it went "
         "25, 36, 50, 71, 100 under refinement — so the meshes were not a "
         "self-similar family. " + mono("Ne·h²") + " drifted 22%, the minimum "
         "angle fell from 22.6° to 17.8°, and the fitted order of accuracy "
         "for drag came out " + bd("0.29 against a theoretical 2") + ". The "
         "solver was correct; the mesh sequence was not a sequence. See " +
         code_ref("femlib/fem/mesh.py:884") + ".")

    p("A self-similarity check " + cite("Knupp01") + " now guards this "
      "directly: the max/min interval "
      "ratio must " + it("plateau") + " under refinement, not grow. Measured "
      "at n = 10…320 it reads 2.07, 5.16, 6.09, 6.16, 6.19, 6.21 — a final "
      "growth of 1.0026 against a limit of 1.15 (" +
      code_ref("femlib/fem/mesh.py:1423") + ").")

    section("The area check")
    p("Every generated mesh is verified by integrating " + mono("1") + " over "
      "it and comparing against the analytic domain area, for every geometry "
      "× mesh type × element combination. The tolerance is " + mono("1e-8") +
      " relative, except for domains with a circular hole where it is 2% — a "
      "straight-sided mesh genuinely cannot represent an arc.")

    keyresult("This check caught three real bugs: a backward-step hole placed "
              "entirely outside the domain, triangles spanning a block's "
              "corners, and an inverted tolerance sign that admitted mesh "
              "nodes 0.35h " + it("inside") + " the obstacle. None would have "
              "been visible in a contour plot. It is also why the "
              "backward-facing step is imposed as a " + bd("boundary "
              "condition") + " rather than carved as a hole (" +
              code_ref("femlib/fem/mesh.py:341") + ").")

    section("Mesh independence and Richardson extrapolation")
    p(cite("Roache98", "Oberkampf10") + " A result that has not been shown to be mesh-independent is not a "
      "result. " + mono("mesh_independence_study") + " at " +
      code_ref("femlib/fem/mesh.py:1363") + " runs a nested family at a constant "
      "refinement ratio " + it("r") + " and extrapolates:")
    eq(r"p \;=\; \frac{\ln\left|(f_1-f_2)/(f_2-f_3)\right|}{\ln r}, "
       r"\qquad f_{\text{exact}} \;\approx\; f_3 + \frac{f_3-f_2}{r^{p}-1}",
       label="eq:richardson", src=("Roache98", "Roache02"))

    p("Three design decisions in that function are worth stating, because "
      "each prevents a specific way of fooling oneself.")
    bullets([
        bd("A constant ratio is enforced.") + " The formula assumes one. "
        "Feeding it levels with drifting ratios produces a number that looks "
        "like an order of accuracy and is not one.",
        bd("Non-monotonic triples are reported as such") + " rather than "
        "pushed through the formula. Non-monotonicity usually means the "
        "meshes are not yet in the asymptotic range, which is itself "
        "informative. The guard is at " + code_ref("femlib/fem/mesh.py:1341") +
        "; it returns " + mono("nan") + " with an explanation instead of a "
        "spurious number.",
        bd("The base mesh sits in the middle of the family") + " (" +
        mono("refinement_sequence") + ", " + code_ref("femlib/fem/mesh.py:1305") +
        "), so the study brackets the production mesh rather than only "
        "refining away from it — demonstrating the production mesh is "
        "adequate, not merely that finer ones differ.",
    ])

    warn("Use " + mono("grade=False") + " for a convergence study. Over "
         "ny = 5…40 the graded max/min interval ratio runs 1.44, 2.07, 5.16, "
         "6.09 and has not plateaued, so an order fitted on graded meshes "
         "measures shape change as well as discretisation error (" +
         code_ref("femlib/fem/mesh.py:1236") + ").")

    section("A worked example")
    p("The mesh module's own " + mono("__main__") + " demonstrates the "
      "machinery on a purely geometric quantity — the discretised fluid area "
      "of the cylinder channel — whose exact value is known. Using a "
      "geometric quantity means the study tests the " + bd("mesh sequence and "
      "the Richardson machinery") + ", with no solver involved to confound it.")
    shell("python -m femlib.mesh")

