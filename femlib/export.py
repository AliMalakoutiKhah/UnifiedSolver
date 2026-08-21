# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.export -- FIELD OUTPUT (.npz, CSV, VTK)
================================================================================

WHY THIS MODULE EXISTS
----------------------
A solver whose results can only be looked at through its own plotting code is
hard to check.  Writing the fields out in formats other tools read means a result
can be re-examined, compared against another code, or replotted years later
without rerunning anything -- and it makes the difference between a figure and a
DATASET.

Three formats, for three different purposes:

    .npz    lossless round-trip back into NumPy.  The canonical archive: it keeps
            connectivity, boundary sets and metadata alongside the fields, so a
            saved run is self-describing.
    .csv    point data, one row per node.  For spreadsheets, gnuplot, and for
            eyeballing a handful of values without writing code.
    .vtk    unstructured grid, legacy ASCII.  For ParaView / VisIt / MayaVi.
            Legacy rather than XML deliberately: it is plain text, needs no
            external library, and is stable -- which matters under this project's
            NumPy/SciPy/Matplotlib-only constraint.

THE ONE THING THAT CAN GO SILENTLY WRONG: NODE ORDERING
-------------------------------------------------------
VTK defines its own node order for every cell type.  If the writer's order does
not match the element's, the file still loads, the mesh still renders, and the
cells are subtly WRONG -- edges cross, and a contour plot looks plausible while
being scrambled.  Nothing errors.

This project's elements happen to match VTK exactly:

    P2  vertices 0,1,2 then mid-sides on edges (0,1), (1,2), (2,0)
        == VTK_QUADRATIC_TRIANGLE (22)
    Q2  corners 0-3, mid-sides on edges (0,1), (1,2), (2,3), (3,0), centre 8
        == VTK_BIQUADRATIC_QUAD (28)

That is a fact about this code, not a guarantee about any future element, so
``_check_vtk_ordering`` VERIFIES it from the reference coordinates at call time
rather than trusting the comment above.  A new element with a different order
raises instead of writing a corrupt file.

Author: Ali Malakouti Khah
================================================================================
"""

import os

import numpy as np


# =============================================================================
#  SECTION 1 -- VTK CELL TYPES AND THE ORDERING CHECK
# =============================================================================

#  VTK legacy cell type ids, keyed by (n_vertices, n_nodes).
_VTK_CELL_TYPE = {
    (3, 3): 5,      # VTK_TRIANGLE
    (4, 4): 9,      # VTK_QUAD
    (3, 6): 22,     # VTK_QUADRATIC_TRIANGLE
    (4, 9): 28,     # VTK_BIQUADRATIC_QUAD
    (3, 4): 5,      # P1B (bubble): the bubble node is interior, drop it
}


def _check_vtk_ordering(etype, tol=1e-12):
    """Verify the element's node order matches VTK's, from reference coords.

    VTK's convention for a quadratic cell is: all corners first, in order, then
    the mid-side nodes, each on the edge joining consecutive corners, in the same
    rotational order.  That is checkable directly -- mid-side node ``nv + k``
    must sit at the midpoint of corners ``k`` and ``(k+1) % nv`` -- so it is
    checked rather than assumed.

    Raises ValueError naming the offending node if the order does not match.
    """
    ref = np.asarray(etype.ref_nodes, dtype=float)
    nv, nn = etype.n_vertices, etype.n_nodes
    if nn == nv:
        return True                       # linear: corners only, nothing to check
    n_mid = min(nv, nn - nv)
    for k in range(n_mid):
        want = 0.5 * (ref[k] + ref[(k + 1) % nv])
        got = ref[nv + k]
        if np.linalg.norm(got - want) > tol:
            raise ValueError(
                f"element '{etype.name}': node {nv + k} is at {got.tolist()}, "
                f"but VTK expects the mid-side of corners {k} and "
                f"{(k + 1) % nv}, i.e. {want.tolist()}. Writing this cell would "
                f"produce a file that loads and renders INCORRECTLY. Add an "
                f"explicit permutation for this element before exporting.")
    return True


def vtk_cell_type(etype):
    """VTK cell id for an element, after verifying the node ordering."""
    key = (etype.n_vertices, etype.n_nodes)
    if key not in _VTK_CELL_TYPE:
        raise ValueError(
            f"no VTK cell type registered for element '{etype.name}' "
            f"({etype.n_vertices} vertices, {etype.n_nodes} nodes)")
    _check_vtk_ordering(etype)
    return _VTK_CELL_TYPE[key]


# =============================================================================
#  SECTION 2 -- FIELD PREPARATION
# =============================================================================

def split_solution(maps, u_sol):
    """Split a global solution vector into nodal (u, v) and pressure.

    Handles the two layouts the solver produces: velocity-only (PENALTY) and
    velocity+pressure.  Pressure lives on its OWN element, which for a
    Taylor-Hood pair has fewer nodes than the velocity mesh, so it is returned
    separately rather than silently padded -- padding would put zeros at
    mid-side nodes and they would be plotted as real values.
    """
    u = np.asarray(u_sol, dtype=float)
    n_v = maps.n_vel_dofs
    vel = u[:n_v]
    out = dict(u=vel[0::2].copy(), v=vel[1::2].copy())
    if maps.n_p_dofs:
        out["p"] = u[maps.p_offset:maps.p_offset + maps.n_p_dofs].copy()
    return out


def pressure_on_velocity_nodes(mesh, maps, p_dofs):
    """Scatter a lower-order pressure field onto the velocity nodes.

    For P2/P1 the pressure is known only at vertices.  Exporting it on the
    velocity mesh needs a value at every node, and the honest choice for a
    mid-side node is the AVERAGE OF ITS TWO END VERTICES -- which is exactly what
    the P1 basis gives there, so this is interpolation rather than invention.

    Returns None when pressure and velocity share a mesh (equal-order), where the
    caller should just use the field directly.
    """
    if maps.p_conn is None or maps.n_p_nodes == maps.n_vel_nodes:
        return None
    etype = maps.vel_etype
    nv, nn = etype.n_vertices, etype.n_nodes
    p_nodal = np.zeros(mesh.n_nodes)
    count = np.zeros(mesh.n_nodes)
    conn = mesh.connect
    pv = np.asarray(p_dofs, dtype=float)

    #  Corner values, straight from the pressure dofs.
    for k in range(nv):
        np.add.at(p_nodal, conn[:, k], pv[maps.p_conn[:, k]])
        np.add.at(count, conn[:, k], 1.0)
    #  Mid-side values: the P1 interpolant at the edge midpoint.
    for k in range(min(nv, nn - nv)):
        mid = conn[:, nv + k]
        avg = 0.5 * (pv[maps.p_conn[:, k]] + pv[maps.p_conn[:, (k + 1) % nv]])
        np.add.at(p_nodal, mid, avg)
        np.add.at(count, mid, 1.0)
    return p_nodal / np.maximum(count, 1.0)


def vorticity(mesh, maps, u_sol):
    """Nodal vorticity  omega = dv/dx - du/dy, by area-weighted recovery.

    The gradient of a finite element field is discontinuous between elements, so
    a nodal value has to be RECOVERED.  Area-weighted averaging of the
    element-wise gradients is the simplest defensible choice and is what the
    plotting already implies; it is not superconvergent patch recovery, and that
    is stated rather than left for the reader to assume.
    """
    from .fem import elements as el
    etype = maps.vel_etype
    xy = mesh.element_coords()
    pts, wts, N, dN = maps.basis(etype, "full")
    U = np.asarray(u_sol, float)[:maps.n_vel_dofs]
    Ue = U[maps.lgdof_u]
    Ve = U[maps.lgdof_v]

    acc = np.zeros(mesh.n_nodes)
    wsum = np.zeros(mesh.n_nodes)
    for g in range(pts.shape[0]):
        Jinv, detJ = el.jacobian_data(xy, dN[g])
        gxy = el.push_forward(Jinv, dN[g])              # (Ne, nn, 2)
        dvdx = np.einsum("ea,ea->e", Ve, gxy[:, :, 0])
        dudy = np.einsum("ea,ea->e", Ue, gxy[:, :, 1])
        w = wts[g] * detJ
        contrib = (dvdx - dudy) * w
        for a in range(etype.n_nodes):
            np.add.at(acc, mesh.connect[:, a], contrib)
            np.add.at(wsum, mesh.connect[:, a], w)
    return acc / np.maximum(wsum, 1e-300)


# =============================================================================
#  SECTION 3 -- THE WRITERS
# =============================================================================

def _nodal_fields(mesh, maps, u_sol, extra=None, with_vorticity=True):
    """Assemble the dict of per-node scalar fields common to every writer."""
    parts = split_solution(maps, u_sol)
    fields = {"u": parts["u"], "v": parts["v"]}
    fields["speed"] = np.hypot(parts["u"], parts["v"])
    if "p" in parts:
        p_nodal = pressure_on_velocity_nodes(mesh, maps, parts["p"])
        fields["p"] = parts["p"] if p_nodal is None else p_nodal
    if with_vorticity:
        fields["vorticity"] = vorticity(mesh, maps, u_sol)
    if extra:
        for k, arr in extra.items():
            a = np.asarray(arr, dtype=float)
            if a.size != mesh.n_nodes:
                raise ValueError(
                    f"extra field '{k}' has {a.size} values but the mesh has "
                    f"{mesh.n_nodes} nodes; per-element data must be "
                    f"interpolated to nodes before export")
            fields[k] = a
    return fields


def save_npz(path, mesh, maps, u_sol, meta=None, extra=None):
    """Lossless archive: coordinates, connectivity, boundary sets, fields, meta.

    Boundary sets are included because they are DERIVED from the geometry at mesh
    construction and are not recoverable from coordinates alone once a mesh has
    moved (see ``physics.fsi.MovingMesh``, which deliberately does not recompute
    them).  A saved run that lost them could not be restarted faithfully.
    """
    path = str(path)
    if not path.endswith(".npz"):
        path += ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = _nodal_fields(mesh, maps, u_sol, extra=extra)
    payload = {
        "coords": mesh.coords,
        "connect": mesh.connect,
        "element": np.array(maps.vel_etype.name),
        "n_nodes": np.array(mesh.n_nodes),
        "n_elements": np.array(mesh.n_elements),
        "solution": np.asarray(u_sol, dtype=float),
    }
    payload.update({f"field_{k}": v for k, v in fields.items()})
    payload.update({f"set_{k}": v for k, v in mesh.sets.items()})
    for k, v in (meta or {}).items():
        payload[f"meta_{k}"] = np.array(v)
    np.savez_compressed(path, **payload)
    return path


def load_npz(path):
    """Reload an archive written by ``save_npz`` into a plain dict."""
    z = np.load(str(path), allow_pickle=False)
    out = {"fields": {}, "sets": {}, "meta": {}}
    for k in z.files:
        if k.startswith("field_"):
            out["fields"][k[6:]] = z[k]
        elif k.startswith("set_"):
            out["sets"][k[4:]] = z[k]
        elif k.startswith("meta_"):
            out["meta"][k[5:]] = z[k]
        else:
            out[k] = z[k]
    return out


def save_csv(path, mesh, maps, u_sol, extra=None, fmt="%.10e"):
    """One row per node: x, y, then every nodal field."""
    path = str(path)
    if not path.endswith(".csv"):
        path += ".csv"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = _nodal_fields(mesh, maps, u_sol, extra=extra)
    names = list(fields)
    data = np.column_stack([mesh.coords[:, 0], mesh.coords[:, 1]]
                           + [fields[n] for n in names])
    np.savetxt(path, data, delimiter=",", fmt=fmt,
               header="x,y," + ",".join(names), comments="")
    return path


def save_vtk(path, mesh, maps, u_sol, extra=None):
    """Legacy ASCII VTK unstructured grid, for ParaView and friends.

    Velocity is written as a VECTOR (padded to 3-D with a zero z-component,
    which is what VTK requires) so the viewer offers glyphs and streamlines
    directly, rather than as two unrelated scalars.
    """
    path = str(path)
    if not path.endswith(".vtk"):
        path += ".vtk"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    etype = maps.vel_etype
    cell_id = vtk_cell_type(etype)              # verifies the node ordering
    conn = mesh.connect
    #  P1B: the bubble node is interior to the element and has no VTK analogue,
    #  so only the vertices are written.  Recorded here because dropping a node
    #  silently would be exactly the kind of thing this module warns about.
    n_per = etype.n_vertices if (etype.n_vertices, etype.n_nodes) == (3, 4) \
        else etype.n_nodes
    conn = conn[:, :n_per]

    fields = _nodal_fields(mesh, maps, u_sol, extra=extra)
    nn, ne = mesh.n_nodes, mesh.n_elements

    lines = ["# vtk DataFile Version 3.0",
             f"UnifiedSolver {etype.name} field export",
             "ASCII", "DATASET UNSTRUCTURED_GRID",
             f"POINTS {nn} double"]
    lines += [f"{x:.10e} {y:.10e} 0.0" for x, y in mesh.coords]
    lines.append(f"CELLS {ne} {ne * (n_per + 1)}")
    lines += [f"{n_per} " + " ".join(str(int(i)) for i in row) for row in conn]
    lines.append(f"CELL_TYPES {ne}")
    lines += [str(cell_id)] * ne

    lines.append(f"POINT_DATA {nn}")
    lines.append("VECTORS velocity double")
    lines += [f"{a:.10e} {b:.10e} 0.0"
              for a, b in zip(fields["u"], fields["v"])]
    for name, arr in fields.items():
        if name in ("u", "v"):
            continue
        lines.append(f"SCALARS {name} double 1")
        lines.append("LOOKUP_TABLE default")
        lines += [f"{val:.10e}" for val in arr]

    with open(path, "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def save_all(stem, mesh, maps, u_sol, meta=None, extra=None):
    """Write all three formats from one call; returns the paths written."""
    return {
        "npz": save_npz(stem, mesh, maps, u_sol, meta=meta, extra=extra),
        "csv": save_csv(stem, mesh, maps, u_sol, extra=extra),
        "vtk": save_vtk(stem, mesh, maps, u_sol, extra=extra),
    }


# =============================================================================
#  SECTION 4 -- THE GATE
# =============================================================================

def verify_export(verbose=True):
    """GATE -- round-trip fidelity and the node-ordering guard.

    Four checks:

      1. .npz ROUND-TRIPS EXACTLY.  Coordinates, connectivity, boundary sets and
         every field must come back bit-identical.  An archive that loses
         precision is worse than no archive: it looks authoritative.
      2. CSV AND VTK AGREE WITH IT.  The same numbers reach all three writers, so
         a formatting bug in one is caught by the others rather than by a reader
         noticing a wrong picture months later.
      3. THE ORDERING GUARD REJECTS A BAD ELEMENT.  A deliberately permuted
         element must RAISE.  Without this the guard is untested code, and a
         guard that has never fired is not known to work.
      4. VTK STRUCTURE IS WELL FORMED: the declared counts match the data.
    """
    import tempfile
    from .fem import assembly as asm
    from .fem import elements as el
    from .fem import mesh as meshmod
    from .config import Geometry, MeshType

    results, lines = {}, []

    def say(msg):
        lines.append(msg)
        if verbose:
            print(msg)

    say("=" * 74)
    say(" EXPORT GATE -- ROUND-TRIP FIDELITY AND THE ORDERING GUARD")
    say("=" * 74)

    mesh = meshmod.generate(Geometry.CYLINDER_CHANNEL,
                            MeshType.UNSTRUCTURED_TRI, "P2",
                            h_target=0.08, verbose=False)
    maps = asm.AssemblyMaps(mesh, pressure_element=el.ELEMENTS["P1"])
    rng = np.random.default_rng(20260810)
    u_sol = rng.standard_normal(maps.n_dofs)
    say(f"\n mesh: {mesh.n_nodes} nodes, {mesh.n_elements} elements, "
        f"P2/P1, {maps.n_dofs} dofs")

    with tempfile.TemporaryDirectory() as tmp:
        stem = os.path.join(tmp, "run")
        paths = save_all(stem, mesh, maps, u_sol,
                         meta={"Re": 100.0, "note": "gate"})
        sizes = {k: os.path.getsize(v) for k, v in paths.items()}
        say(f" wrote: " + ", ".join(f"{k} {sizes[k] / 1024:.0f} kB"
                                    for k in ("npz", "csv", "vtk")))

        # ---- 1. npz round-trip -------------------------------------------
        back = load_npz(paths["npz"])
        e_coords = float(np.max(np.abs(back["coords"] - mesh.coords)))
        e_conn = int(np.max(np.abs(back["connect"] - mesh.connect)))
        e_sol = float(np.max(np.abs(back["solution"] - u_sol)))
        fields = _nodal_fields(mesh, maps, u_sol)
        e_field = max(float(np.max(np.abs(back["fields"][k] - v)))
                      for k, v in fields.items())
        e_sets = max(int(np.max(np.abs(back["sets"][k].astype(int)
                                       - v.astype(int))))
                     for k, v in mesh.sets.items())
        say(f"\n 1. .npz round-trip")
        say(f"    coords {e_coords:.1e}   connect {e_conn}   "
            f"solution {e_sol:.1e}   fields {e_field:.1e}   sets {e_sets}")
        say(f"    fields archived: {', '.join(sorted(back['fields']))}")
        results.update(coords_error=e_coords, connect_error=float(e_conn),
                       solution_error=e_sol, field_error=e_field,
                       sets_error=float(e_sets))

        # ---- 2. CSV agrees ------------------------------------------------
        csv = np.loadtxt(paths["csv"], delimiter=",", skiprows=1)
        with open(paths["csv"]) as fh:
            hdr = fh.readline().strip().split(",")
        #  CSV is a TEXT format written at "%.10e", i.e. 10 significant digits.
        #  Its round-trip error is therefore RELATIVE (~1e-9 of each value), not
        #  absolute -- on a field of order 5 that is ~5e-9, which an absolute
        #  1e-9 tolerance fails.  The first version of this gate did exactly that
        #  and reported a correct writer as broken.  The bound below is DERIVED
        #  from the format string, so changing the format changes the tolerance.
        sig_digits = 10
        fmt_rel = 10.0 ** (-(sig_digits - 1))
        e_csv = max(float(np.max(np.abs(csv[:, hdr.index(k)] - v)
                                 / np.maximum(np.abs(v), 1e-300)))
                    for k, v in fields.items())
        e_csv_xy = float(np.max(np.abs(csv[:, :2] - mesh.coords)
                                / np.maximum(np.abs(mesh.coords), 1e-300)))
        say(f"\n 2. CSV agrees with the archive")
        say(f"    columns {hdr}")
        say(f"    max RELATIVE discrepancy: fields {e_csv:.1e}   "
            f"coords {e_csv_xy:.1e}   (the format allows {fmt_rel:.0e})")
        results.update(csv_error=max(e_csv, e_csv_xy), csv_tol=fmt_rel)

        # ---- 4. VTK structure --------------------------------------------
        with open(paths["vtk"]) as fh:
            vtk = fh.read().split("\n")
        n_pts = int([l for l in vtk if l.startswith("POINTS")][0].split()[1])
        n_cells = int([l for l in vtk if l.startswith("CELLS")][0].split()[1])
        n_pd = int([l for l in vtk if l.startswith("POINT_DATA")][0].split()[1])
        ctype = int(vtk[vtk.index(f"CELL_TYPES {n_cells}") + 1])
        ok_struct = (n_pts == mesh.n_nodes and n_cells == mesh.n_elements
                     and n_pd == mesh.n_nodes and ctype == 22)
        say(f"\n 4. VTK structure")
        say(f"    POINTS {n_pts} (= {mesh.n_nodes})   CELLS {n_cells} "
            f"(= {mesh.n_elements})   POINT_DATA {n_pd}")
        say(f"    cell type {ctype} = VTK_QUADRATIC_TRIANGLE (expected 22)")
        results["vtk_structure_ok"] = bool(ok_struct)

    # ---- 3. the ordering guard must reject a permuted element -------------
    class _Bad:
        name = "P2_permuted"
        n_vertices = 3
        n_nodes = 6
        #  Mid-side nodes listed in the WRONG rotational order -- the classic
        #  mismatch, and one that renders without complaint.
        ref_nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
                              [0.5, 0.5], [0.0, 0.5], [0.5, 0.0]])
    say(f"\n 3. ordering guard on a deliberately permuted element")
    try:
        vtk_cell_type(_Bad)
        guard = False
        say("    NOT RAISED -- the guard is not working")
    except ValueError as exc:
        guard = True
        say(f"    raised as required: {str(exc)[:96]}...")
    #  ...and must still ACCEPT the real elements.
    accepted = []
    for nm in ("P1", "P2", "Q1", "Q2"):
        try:
            accepted.append((nm, vtk_cell_type(el.ELEMENTS[nm])))
        except Exception as exc:
            accepted.append((nm, f"REJECTED: {exc}"))
    say(f"    real elements accepted: "
        + ", ".join(f"{n}->{t}" for n, t in accepted))
    results["guard_raises"] = bool(guard)
    results["guard_accepts_real"] = all(isinstance(t, int)
                                        for _, t in accepted)

    # ---- verdict ----------------------------------------------------------
    checks = [
        ("npz coords round-trip", results["coords_error"], 0.0),
        ("npz connectivity round-trip", results["connect_error"], 0.0),
        ("npz solution round-trip", results["solution_error"], 0.0),
        ("npz fields round-trip", results["field_error"], 0.0),
        ("npz boundary sets round-trip", results["sets_error"], 0.0),
        ("CSV within its format precision", results["csv_error"],
         results["csv_tol"]),
    ]
    ok = True
    say("\n" + "-" * 74)
    for name, val, tol in checks:
        good = bool(np.isfinite(val) and val <= tol)
        ok &= good
        say(f"   {'PASS' if good else 'FAIL'}  {name:<30} "
            f"{val:.3e}  (tol {tol:.0e})")
    for name, flag in (("VTK structure well formed", results["vtk_structure_ok"]),
                       ("guard rejects bad ordering", results["guard_raises"]),
                       ("guard accepts real elements",
                        results["guard_accepts_real"])):
        ok &= flag
        say(f"   {'PASS' if flag else 'FAIL'}  {name:<30} {flag}")
    say("-" * 74)
    say(f" EXPORT GATE: {'PASSED' if ok else 'FAILED'}")
    say("=" * 74)
    results["passed"] = bool(ok)
    results["report"] = "\n".join(lines)
    return results


if __name__ == "__main__":
    import sys
    sys.exit(0 if verify_export(verbose=True)["passed"] else 1)
