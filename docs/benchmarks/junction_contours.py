# geoML - machine learning models for geospatial data
# Copyright (C) 2026  Ítalo Gomes Gonçalves
#
# geoML is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Contours where three or more categories meet.

A categorical realization's bodies are contoured together: one cut, one
paint, and each category's field (its draw against the best of the others)
handed to flying edges on its own (`BlockSet3D._contour_fields`). Two
neighbours share their surface, since along a contact one field is the
other negated; where three meet inside one cell, each marching-cubes piece
cuts off only the corners it wins, and a sliver between them is nobody's.
This measures that gap against two routes that draw every interface once:

- **current**: `_contour_fields`, as a mesh set calls it.
- **nets**: the painted lattice's corners labelled by their largest draw,
  VTK's `vtkSurfaceNets3D` (no smoothing), each vertex then moved to the
  mean of the crossings the cell's edges make between their two labels'
  draws -- the placement a plain surface net lacks.
- **tets**: every painted cell cut into six tetrahedra (Kuhn's, which
  conform across faces), the draws read linearly inside each, and each
  category's region in a tetrahedron (convex: the draws are linear) cut out
  by the planes where it ties another -- the polygonization of
  non-manifold implicit surfaces of Bloomenthal and Ferguson (1995), here
  with the regions' volumes summed exactly.

Both prototypes read the very lattice the current route paints -- the same
cut, ghosts and paint, the draws painted in place of the fields -- so the
three differ only in how they draw. Truth: four cases of known geometry
(three linear fields meeting along a line, four at a point, six sectors
about a line, three layers crossed by a dyke), turned so nothing lies along
the lattice, at two block sizes and on a refined set; every measure is
taken inside the box less one coarse block, where the corners read the
fields exactly.

    python docs/benchmarks/junction_contours.py synthetic [N ...]
    python docs/benchmarks/junction_contours.py assen STORE VARIABLE REALIZATION [OUT.json]
"""
import json
import sys
import time

import manifold3d as _mf
import numpy as np
import vtk as _vtk_real

import geoml
import geoml.data.blocks as _gblocks
import geoml.data.meshes as _gme
import geoml.data.meshsets as _gms
import geoml.math.geometry as _gmt

# ---------------------------------------------------------------------------
# Truth


def _rotation():
    # turned off every lattice axis
    a, b, c = np.radians([23.0, 37.0, 11.0])
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)],
                   [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0],
                   [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0],
                   [0, 0, 1]])
    return rz @ ry @ rx


_R = _rotation()
_L = 16.0
# the junction off every lattice plane at either block size
_CENTRE = np.array([8.31, 7.77, 8.43])


def _linear(normals):
    normals = np.asarray(normals, dtype=float)
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals @ _R.T

    def fields(x):
        return (np.asarray(x, dtype=float) - _CENTRE) @ normals.T
    return fields


def _in_plane(n):
    theta = np.radians(90.0 + 360.0 * np.arange(n) / n)
    return np.stack([np.cos(theta), np.sin(theta), np.zeros(n)], axis=1)


def _layers_and_dyke(x):
    x = np.asarray(x, dtype=float) - _CENTRE
    up = x @ (_R @ np.array([0.0, 0.0, 1.0]))
    across = x @ (_R @ np.array([1.0, 0.3, 0.0]) / np.hypot(1.0, 0.3))
    lower, upper = -2.0, 2.0
    a = np.clip(lower - up, -1.0, 1.0)
    b = np.clip(np.minimum(up - lower, upper - up), -1.0, 1.0)
    c = np.clip(up - upper, -1.0, 1.0)
    d = 3.0 * (0.9 - np.abs(across))
    return np.stack([a, b, c, d], axis=1)


CASES = {
    "triple": _linear(_in_plane(3)),
    "quadruple": _linear([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]),
    "sectors": _linear(_in_plane(6)),
    "layers+dyke": _layers_and_dyke,
}


def _gradient(fields, x, eps=1e-5):
    grads = []
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = eps
        grads.append((fields(x + shift) - fields(x - shift)) / (2 * eps))
    return np.stack(grads, axis=2)          # (n, K, 3)


def _true_volumes(fields, lo, hi, n=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    k = None
    counts = None
    for _ in range(n // 200_000):
        x = lo + (hi - lo) * rng.random((200_000, 3))
        f = fields(x)
        k = f.shape[1]
        part = np.bincount(np.argmax(f, axis=1), minlength=k)
        counts = part if counts is None else counts + part
    share = counts / counts.sum()
    volume = np.prod(hi - lo)
    error = np.sqrt(share * (1 - share) / counts.sum()) * volume
    return share * volume, error


def _distances(fields, points):
    """How far each point lies from where its two largest true fields tie,
    to first order (exact for linear fields)."""
    if len(points) == 0:
        return np.zeros(0)
    f = fields(points)
    order = np.argsort(-f, axis=1)
    rows = np.arange(len(points))
    a, b = order[:, 0], order[:, 1]
    g = _gradient(fields, points)
    slope = np.linalg.norm(g[rows, a] - g[rows, b], axis=1)
    return np.abs(f[rows, a] - f[rows, b]) / np.maximum(slope, 1e-12)


# ---------------------------------------------------------------------------
# Manifold measures


def _manifold(verts, faces):
    mesh = _mf.Mesh64(vert_properties=np.asarray(verts, dtype=np.float64),
                      tri_verts=np.asarray(faces, dtype=np.uint64))
    body = _mf.Manifold(mesh)
    if body.status() != _mf.Error.NoError:
        return None
    return body


def _box(lo, hi):
    return _mf.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def _measure_bodies(bodies, lo, hi):
    """Each body's volume inside the box, what pairs claim twice and what
    nobody holds, from Manifold bodies (None where a body is missing or
    would not convert)."""
    box = _box(lo, hi)
    inside = [None if b is None else (b ^ box) for b in bodies]
    volumes = np.array([0.0 if b is None else max(0.0, b.volume())
                        for b in inside])
    overlap = 0.0
    for i in range(len(inside)):
        for j in range(i + 1, len(inside)):
            if inside[i] is not None and inside[j] is not None:
                overlap += max(0.0, (inside[i] ^ inside[j]).volume())
    union = None
    for b in inside:
        if b is not None:
            union = b if union is None else union + b
    covered = 0.0 if union is None else max(0.0, union.volume())
    return volumes, overlap, box.volume() - covered


# ---------------------------------------------------------------------------
# The painted lattice


class _Capture:
    """Flying edges replaced by a recorder of the slabs it is handed."""

    slabs = []

    def __init__(self):
        self._image = None

    def SetInputData(self, image):  # noqa: N802 -- VTK's name
        self._image = image

    def SetValue(self, *args):  # noqa: N802
        pass

    def ComputeNormalsOff(self):  # noqa: N802
        pass

    def ComputeGradientsOff(self):  # noqa: N802
        pass

    def ComputeScalarsOff(self):  # noqa: N802
        pass

    def Update(self):  # noqa: N802
        from vtk.util.numpy_support import vtk_to_numpy
        dims = self._image.GetDimensions()
        z0 = int(round(self._image.GetOrigin()[2]))
        values = vtk_to_numpy(self._image.GetPointData().GetArray(0))
        _Capture.slabs.append(
            (z0, values.reshape(dims[2], dims[1], dims[0]).copy()))

    def GetOutput(self):  # noqa: N802
        return _vtk_real.vtkPolyData()


class _VtkProxy:
    vtkFlyingEdges3D = _Capture

    def __getattr__(self, name):
        return getattr(_vtk_real, name)


def _draws_lattice(blocks, values, fields):
    """The draws as the current route paints them: the same cut and ghosts,
    the columns painted in place of the fields. Returns the corner draws
    inside the box, `(nx + 1, ny + 1, nz + 1, K)`, the box's world corner
    and the cell size."""
    origin, size, step, cell_values = blocks._cut_to_contour(
        values, 0.0, supersample=0, fields=fields)
    if origin is None:
        origin, size = blocks._origin, blocks._size
        step, cell_values = blocks.base_step, values
    origin, size, cell_values, _ = blocks._with_ghosts(
        origin, size, step, cell_values)
    n_fields = values.shape[1]
    _Capture.slabs = []
    real = _gblocks._vtk
    _gblocks._vtk = _VtkProxy()
    try:
        _gblocks._painted_contour(origin, size, step, cell_values,
                                  blocks.box_corner, 0.0, "draws", 0.0,
                                  margin=1, fields=lambda x: x)
    finally:
        _gblocks._vtk = real
    slabs = _Capture.slabs
    low = np.asarray(origin, dtype=np.int64).min(axis=0) - 1
    span = (np.asarray(origin) + np.asarray(size)).max(axis=0) + 1 - low
    lattice = np.full((n_fields, int(span[2]) + 1, int(span[1]) + 1,
                       int(span[0]) + 1), np.nan)
    # the slabs come field by field within each z range
    for index, (z0, values_m) in enumerate(slabs):
        m = index % n_fields
        lattice[m, z0:z0 + values_m.shape[0]] = values_m
    step = np.broadcast_to(np.asarray(step, dtype=float), (3,))
    shape = np.asarray(blocks.lattice_shape) * np.round(
        np.asarray(blocks.base_step) / step).astype(int)
    start = -low
    stop = start + shape
    cropped = lattice[:, start[2]:stop[2] + 1, start[1]:stop[1] + 1,
                      start[0]:stop[0] + 1]
    return (np.transpose(cropped, (3, 2, 1, 0)),
            np.asarray(blocks.box_corner, dtype=float), step)


# ---------------------------------------------------------------------------
# Route: surface nets with placement


_EDGES = np.array([[0, 1], [2, 3], [4, 5], [6, 7],
                   [0, 2], [1, 3], [4, 6], [5, 7],
                   [0, 4], [1, 5], [2, 6], [3, 7]])
# corner c of a cell at (i + (c & 1), j + (c >> 1 & 1), k + (c >> 2 & 1))
_CORNERS = np.array([[c & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)])


def _double_pinched_edges(verts, faces):
    """Every edge four faces still share, made two.

    What `split_touching_edges` leaves is a pinch: the two wedges of inside
    meeting along the edge also join round both of its ends, inside the
    cells, so no copy of an end parts them. The surface is a manifold with
    two distinct edges between the same two cell vertices, which a mesh
    indexed by vertex pairs cannot hold; a copy of the edge's midpoint for
    each wedge, its two faces split there, makes the two edges distinct.
    Read on the lattice, where the four faces alternate round the edge.

    Returns the vertices with the midpoint copies appended, the faces, and
    each appended vertex's two parents.
    """
    verts = np.asarray(verts, dtype=float)
    faces = np.array(faces, dtype=np.int64)
    n_original = len(verts)
    parents, middles = [], []

    def at(index):
        return np.array([verts[i] if i < n_original
                         else middles[i - n_original] for i in index])

    while True:
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                            faces[:, [2, 0]]])
        lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
        keys, inverse, counts = np.unique(
            lo * (n_original + 2 * len(faces)) + hi,
            return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        four = np.flatnonzero(counts == 4)
        if len(four) == 0:
            break
        order = np.argsort(inverse, kind="stable")
        starts = np.concatenate([[0], np.cumsum(counts)])
        touched = set()
        added = []
        for edge in four:
            rows = order[starts[edge]:starts[edge + 1]]
            owners = rows % len(faces)
            # a face another pinch of this pass has split waits for the
            # next pass, its edges read again
            if touched.intersection(owners.tolist()):
                continue
            touched.update(owners.tolist())
            u, v = int(lo[rows[0]]), int(hi[rows[0]])
            walks = np.where(e[rows, 0] == u, 1, -1)
            opposite = faces[owners].sum(axis=1) - u - v
            ends = at([u, v])
            axis = ends[1] - ends[0]
            axis /= np.linalg.norm(axis)
            radial = at(opposite) - ends[0]
            radial -= np.outer(radial @ axis, axis)
            first = radial[0] / np.linalg.norm(radial[0])
            angle = np.arctan2(radial @ np.cross(axis, first),
                               radial @ first)
            around = np.argsort(angle)
            if np.any(walks[around] == np.roll(walks[around], -1)):
                raise ValueError(
                    "four faces that do not alternate round an edge")
            # a face walking u to v faces the way the angle grows: the
            # wedge from one walking v to u round to one walking u to v is
            # inside
            wedges = [(owners[around[i]], owners[around[(i + 1) % 4]])
                      for i in range(4)
                      if walks[around[i]] < 0 < walks[around[(i + 1) % 4]]]
            for wedge in wedges:
                middle = n_original + len(parents)
                parents.append((u, v))
                middles.append(0.5 * (ends[0] + ends[1]))
                for face in wedge:
                    a, b, c = faces[face]
                    # rotate so the shared edge is (a, b), keeping the
                    # winding
                    while {a, b} != {u, v}:
                        a, b, c = b, c, a
                    faces[face] = (a, middle, c)
                    added.append((middle, b, c))
        faces = np.concatenate([faces, np.array(added, dtype=np.int64)])
    return (np.concatenate([verts, np.reshape(middles, (-1, 3))]), faces,
            np.asarray(parents, dtype=np.int64).reshape(-1, 2))


def _nets(draws, corner, step, clean=True, pinches=True):
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    nx, ny, nz, k = draws.shape
    labels = np.argmax(draws, axis=3) + 1
    padded = np.zeros((nx + 2, ny + 2, nz + 2), dtype=np.int32)
    padded[1:-1, 1:-1, 1:-1] = labels
    image = _vtk_real.vtkImageData()
    image.SetDimensions(nx + 2, ny + 2, nz + 2)
    image.SetOrigin(-1.0, -1.0, -1.0)
    image.SetSpacing(1.0, 1.0, 1.0)
    array = numpy_to_vtk(padded.ravel(order="F"), deep=True)
    array.SetName("labels")
    image.GetPointData().SetScalars(array)
    nets = _vtk_real.vtkSurfaceNets3D()
    nets.SetInputData(image)
    nets.SetBackgroundLabel(0)
    nets.SetOutputMeshTypeToTriangles()
    nets.SmoothingOff()
    nets.SetNumberOfLabels(k)
    for m in range(k):
        nets.SetLabel(m, m + 1)
    nets.Update()
    out = nets.GetOutput()
    points = vtk_to_numpy(out.GetPoints().GetData()).astype(float).copy()
    triangles = vtk_to_numpy(out.GetPolys().GetConnectivityArray()) \
        .reshape(-1, 3).astype(np.int64)
    pair = vtk_to_numpy(out.GetCellData().GetArray("BoundaryLabels")) \
        .astype(np.int64)

    # which side of each triangle a label sits on, read before the
    # vertices move: a face is dual to a lattice edge, so a short step
    # along its normal lands on one of the edge's two corners
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True),
                         1e-300)
    centre = (a + b + c) / 3.0
    ahead = np.rint(centre + 0.5 * normal).astype(int) + 1
    ahead = np.clip(ahead, 0, np.array(padded.shape) - 1)
    in_front = padded[ahead[:, 0], ahead[:, 1], ahead[:, 2]]

    # placement: the mean of the crossings each cell edge makes between
    # its two labels' draws, for cells wholly inside the lattice
    cell = np.floor(points).astype(int)
    inner = np.all((cell >= 0) & (cell <= np.array([nx, ny, nz]) - 2),
                   axis=1)
    moved = points.copy()
    rows = np.flatnonzero(inner)
    if len(rows):
        base = cell[rows]
        corners = base[:, None, :] + _CORNERS[None]
        lab = labels[corners[..., 0], corners[..., 1], corners[..., 2]] - 1
        val = draws[corners[..., 0], corners[..., 1], corners[..., 2]]
        total = np.zeros((len(rows), 3))
        count = np.zeros(len(rows))
        for u, w in _EDGES:
            la, lb = lab[:, u], lab[:, w]
            differ = la != lb
            r = np.arange(len(rows))
            du = val[r, u, la] - val[r, u, lb]
            dw = val[r, w, la] - val[r, w, lb]
            t = np.where(differ, du / np.where(du - dw == 0, 1.0, du - dw),
                         0.0)
            t = np.clip(t, 0.0, 1.0)
            spot = base + _CORNERS[u] + t[:, None] * (_CORNERS[w]
                                                      - _CORNERS[u])
            total += np.where(differ[:, None], spot, 0.0)
            count += differ
        has = count > 0
        moved[rows[has]] = total[has] / count[has, None]

    world = corner + moved * step
    # the unmoved vertices sit at cell centres, half-integers, so twice
    # their coordinates name them exactly
    key = {tuple(row): i for i, row in
           enumerate(np.rint(2.0 * points).astype(np.int64))}
    bodies = []
    interface = np.zeros(len(points), dtype=bool)
    for m in range(1, k + 1):
        mine = np.flatnonzero((pair[:, 0] == m) | (pair[:, 1] == m))
        if len(mine) == 0:
            bodies.append((np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
            continue
        tri = triangles[mine].copy()
        flip = in_front[mine] == m          # normal points into the body
        tri[flip] = tri[flip][:, ::-1]
        used, inverse = np.unique(tri.ravel(), return_inverse=True)
        verts, faces = points[used], inverse.reshape(-1, 3)
        if clean:
            # a body touching itself across a cell's diagonal shares an
            # edge between four faces; split it on the lattice, where the
            # four always alternate round the edge, then move every copy
            # with its original and part the copies
            verts, faces = _gmt.split_touching_edges(verts, faces)
            verts, faces = np.asarray(verts), np.asarray(faces)
            n_split = len(verts)
            if pinches:
                verts, faces, parents = _double_pinched_edges(verts, faces)
            else:
                parents = np.zeros((0, 2), dtype=np.int64)
            original = np.array([key[tuple(row)] for row in
                                 np.rint(2.0 * verts[:n_split])
                                 .astype(np.int64)])
            placed = world[original]
            if len(parents):
                # in order: a later midpoint may sit on an earlier one
                placed = np.concatenate([placed,
                                         np.zeros((len(parents), 3))])
                for i, (u, v) in enumerate(parents, start=n_split):
                    placed[i] = 0.5 * (placed[u] + placed[v])
            bodies.append((_gme._separated(placed, faces), faces))
        else:
            bodies.append((world[used], faces))
        both = (pair[mine, 0] > 0) & (pair[mine, 1] > 0)
        interface[np.unique(triangles[mine][both])] = True
    return bodies, world[interface]


# ---------------------------------------------------------------------------
# Route: tetrahedra


# Kuhn's six tetrahedra about the diagonal 0 -> 7, conforming across faces
_TETS = np.array([[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7],
                  [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]])
_TET_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


def _clip(faces, normal, offset, tag):
    """A convex polyhedron (faces: list of (tag, loop)) cut to
    `normal . x + offset >= 0`, the cut face tagged `tag`."""
    kept, cut = [], []
    for face_tag, loop in faces:
        d = loop @ normal + offset
        out = []
        n = len(loop)
        for i in range(n):
            p, q = loop[i], loop[(i + 1) % n]
            dp, dq = d[i], d[(i + 1) % n]
            if dp >= 0:
                out.append(p)
            if (dp >= 0) != (dq >= 0):
                x = p + (dp / (dp - dq)) * (q - p)
                out.append(x)
                cut.append(x)
        if len(out) >= 3:
            kept.append((face_tag, np.array(out)))
    if len(cut) >= 3:
        cut = np.unique(np.round(np.array(cut), 12), axis=0)
        if len(cut) >= 3:
            centre = cut.mean(axis=0)
            # outward from the kept side is -normal
            u = cut[0] - centre
            u /= np.linalg.norm(u) + 1e-300
            v = np.cross(-normal, u)
            angle = np.arctan2((cut - centre) @ v, (cut - centre) @ u)
            kept.append((tag, cut[np.argsort(angle)]))
    return kept


def _polyhedron_volume(faces):
    total = 0.0
    for _, loop in faces:
        for i in range(1, len(loop) - 1):
            total += np.dot(loop[0], np.cross(loop[i], loop[i + 1]))
    return total / 6.0


_TET_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


def _crossing(p, q, dp, dq):
    """Where a linear function with values `dp`, `dq` at `p`, `q` is zero,
    computed from the lexically lower end, so a shared edge gives one
    point whichever tetrahedron asks."""
    first = (p[..., 0] < q[..., 0]) | ((p[..., 0] == q[..., 0]) & (
        (p[..., 1] < q[..., 1]) | ((p[..., 1] == q[..., 1])
                                   & (p[..., 2] < q[..., 2]))))
    a = np.where(first[..., None], p, q)
    b = np.where(first[..., None], q, p)
    da = np.where(first, dp, dq)
    db = np.where(first, dq, dp)
    t = da / (da - db)
    return a + t[..., None] * (b - a)


def _positive_share(d):
    """The share of a tetrahedron where a linear function with vertex
    values `d` (t, 4) is positive: a divided difference of truncated
    cubes, the values nudged apart so no two coincide."""
    scale = np.max(np.abs(d), axis=1, keepdims=True) + 1e-300
    d = d + scale * 1e-9 * np.arange(4)[None, :]
    total = np.zeros(len(d))
    for i in range(4):
        num = np.maximum(d[:, i], 0.0) ** 3
        den = np.ones(len(d))
        for j in range(4):
            if j != i:
                den = den * (d[:, i] - d[:, j])
        total += num / den
    return np.clip(total, 0.0, 1.0)


def _oriented(loops, outward):
    """Loops (n, m, 3) wound so their normals agree with `outward`."""
    normal = np.cross(loops[:, 1] - loops[:, 0], loops[:, 2] - loops[:, 0])
    flip = np.einsum("ij,ij->i", normal, outward) < 0
    loops = loops.copy()
    loops[flip] = loops[flip][:, ::-1]
    return loops


def _tets(draws, corner, step, lo, hi):
    """Each category's volume inside [lo, hi] (a box on lattice planes),
    its body there as a welded mesh, and the interface vertices."""
    nx, ny, nz, k = draws.shape
    lo_i = np.rint((lo - corner) / step).astype(int)
    hi_i = np.rint((hi - corner) / step).astype(int)
    grid = np.stack(np.meshgrid(np.arange(lo_i[0], hi_i[0]),
                                np.arange(lo_i[1], hi_i[1]),
                                np.arange(lo_i[2], hi_i[2]), indexing="ij"),
                    axis=-1).reshape(-1, 3)
    pts = (grid[:, None, :] + _CORNERS[None])[:, _TETS].reshape(-1, 4, 3)
    vals = draws[pts[..., 0], pts[..., 1], pts[..., 2]]       # (t, 4, k)
    winner = np.argmax(vals, axis=2)
    pure = np.all(winner == winner[:, :1], axis=1)
    tet_share = float(np.prod(step)) / 6.0
    volumes = np.bincount(winner[pure, 0], minlength=k).astype(float) \
        * tet_share
    fpts = pts.astype(float)
    centre_box = (lo_i + hi_i) / 2.0
    loops = [[] for _ in range(k)]           # per category, list of arrays
    interface = []

    # faces on the box: pure tetrahedra give theirs whole
    for face in _TET_FACES:
        tri = fpts[:, face]                                   # (t, 3, 3)
        flat = np.all(tri == tri[:, :1], axis=1)              # (t, 3)
        on = flat & ((tri[:, 0] == lo_i) | (tri[:, 0] == hi_i))
        hit = np.any(on, axis=1)
        if not hit.any():
            continue
        axis = np.argmax(on, axis=1)
        sign = np.where(tri[np.arange(len(tri)), 0, axis]
                        == hi_i[axis], 1.0, -1.0)
        outward = np.zeros((len(tri), 3))
        outward[np.arange(len(tri)), axis] = sign
        for c in range(k):
            rows = np.flatnonzero(hit & pure & (winner[:, 0] == c))
            if len(rows):
                loops[c].append(_oriented(tri[rows], outward[rows]))
        boundary_mixed = np.flatnonzero(hit & ~pure)
        for t in boundary_mixed:
            loop = _oriented(tri[t][None], outward[t][None])[0]
            for c in range(k):
                piece = [(-1, loop)]
                for j in range(k):
                    if j == c or not piece:
                        continue
                    d = vals[t, :, c] - vals[t, :, j]
                    design = np.hstack([fpts[t], np.ones((4, 1))])
                    coef = np.linalg.solve(design, d)
                    piece = _clip(piece, coef[:3], coef[3], j)
                for tag, kept in piece:
                    if tag < 0 and len(kept) >= 3:
                        loops[c].append(kept[None] if len(kept) == 3
                                        else _fan(kept))

    # which categories can win inside each mixed tetrahedron
    floor = vals.min(axis=1).max(axis=1)                      # (t,)
    candidate = vals.max(axis=1) >= floor[:, None]            # (t, k)
    count = candidate.sum(axis=1)
    two = np.flatnonzero(~pure & (count == 2))
    many = np.flatnonzero(~pure & (count > 2))

    # two candidates: one plane, done for all of them at once
    if len(two):
        pair = np.argsort(~candidate[two], axis=1, kind="stable")[:, :2]
        a, b = pair[:, 0], pair[:, 1]
        r = np.arange(len(two))
        d = vals[two][r, :, a] - vals[two][r, :, b]           # (n, 4)
        share = _positive_share(d)
        np.add.at(volumes, a, share * tet_share)
        np.add.at(volumes, b, (1.0 - share) * tet_share)
        design = np.concatenate([fpts[two], np.ones((len(two), 4, 1))],
                                axis=2)
        grad = np.linalg.solve(design, d[..., None])[:, :3, 0]
        positive = d >= 0
        pattern = positive @ (1 << np.arange(4))
        for code in np.unique(pattern):
            rows = np.flatnonzero(pattern == code)
            P = [i for i in range(4) if code >> i & 1]
            N = [i for i in range(4) if not code >> i & 1]
            if len(P) == 1:
                edges = [(P[0], N[0]), (P[0], N[1]), (P[0], N[2])]
            elif len(P) == 3:
                edges = [(P[0], N[0]), (P[1], N[0]), (P[2], N[0])]
            else:
                edges = [(P[0], N[0]), (P[0], N[1]), (P[1], N[1]),
                         (P[1], N[0])]
            tp = fpts[two[rows]]
            dd = d[rows]
            poly = np.stack([_crossing(tp[:, u], tp[:, w], dd[:, u], dd[:, w])
                             for u, w in edges], axis=1)       # (n, m, 3)
            interface.append(poly.reshape(-1, 3))
            mine = _oriented(poly, -grad[rows])
            for c in np.unique(a[rows]):
                sel = a[rows] == c
                loops[c].append(_fan_all(mine[sel]))
            for c in np.unique(b[rows]):
                sel = b[rows] == c
                loops[c].append(_fan_all(mine[sel][:, ::-1]))

    # three or more: cut each region out plane by plane
    for t in many:
        p4 = fpts[t]
        design = np.hstack([p4, np.ones((4, 1))])
        coef = np.linalg.solve(design, vals[t])               # (4, k)
        grads, offs = coef[:3].T, coef[3]
        middle = p4.mean(axis=0)
        for c in np.flatnonzero(candidate[t]):
            faces = []
            for face in _TET_FACES:
                loop = p4[face]
                n = np.cross(loop[1] - loop[0], loop[2] - loop[0])
                if np.dot(n, loop[0] - middle) < 0:
                    loop = loop[::-1]
                faces.append((-1, loop))
            for j in np.flatnonzero(candidate[t]):
                if j == c or not faces:
                    continue
                faces = _clip(faces, grads[c] - grads[j], offs[c] - offs[j],
                              j)
            if not faces:
                continue
            vol = _polyhedron_volume(faces)
            if vol <= 1e-14:
                continue
            volumes[c] += vol * float(np.prod(step))
            # the faces on the box were drawn above, with every mixed
            # tetrahedron's
            for tag, loop in faces:
                if tag >= 0:
                    loops[c].append(_fan(loop))
                    interface.append(loop)

    bodies = []
    for c in range(k):
        if not loops[c]:
            bodies.append((np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
            continue
        tris = np.concatenate(loops[c])                       # (m, 3, 3)
        key = np.round(tris.reshape(-1, 3), 9)
        uniq, inverse = np.unique(key, axis=0, return_inverse=True)
        faces = inverse.ravel().reshape(-1, 3)
        keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) \
            & (faces[:, 0] != faces[:, 2])
        bodies.append((corner + uniq * step, faces[keep]))
    points = corner + (np.concatenate(interface) if interface
                       else np.zeros((0, 3))) * step
    return volumes, bodies, points


def _fan(loop):
    """One convex loop as triangles (m - 2, 3, 3)."""
    return np.stack([np.stack([loop[0], loop[i], loop[i + 1]])
                     for i in range(1, len(loop) - 1)])


def _fan_all(loops):
    """Convex loops of one size (n, m, 3) as triangles."""
    return np.concatenate([np.stack([loops[:, 0], loops[:, i],
                                     loops[:, i + 1]], axis=1)
                           for i in range(1, loops.shape[1] - 1)])


# ---------------------------------------------------------------------------
# Running a case


def _largest(x):
    return _gms._category_fields(x, "largest")


def _kind(verts, faces):
    if len(faces) == 0:
        return "empty"
    try:
        normals = _gmt.vertex_normals(verts, faces)
        return type(geoml.data.mesh3d(verts, faces, normals)).__name__
    except Exception as error:      # a mesh nothing will classify
        return "refused: %s" % type(error).__name__


def _summary(distances, cell):
    if len(distances) == 0:
        return {"median": None, "p99": None, "max": None}
    d = distances / cell
    return {"median": float(np.median(d)),
            "p99": float(np.quantile(d, 0.99)),
            "max": float(d.max())}


def run_case(name, n, refine=0):
    fields_true = CASES[name]
    step = _L / n
    blocks = geoml.BlockSet3D([step / 2] * 3, [n] * 3, [step] * 3,
                              discretization=(2, 2, 2), max_levels=2)
    for level in range(refine):
        f = fields_true(blocks.coordinates)
        top = np.sort(f, axis=1)
        size = np.min(blocks.block_size, axis=1)
        near = (top[:, -1] - top[:, -2]) < 1.5 * size
        near &= np.min(blocks.block_size, axis=1) > step / 2 ** (level + 1) \
            * 0.99
        blocks = blocks.split(near)
    values = fields_true(np.asarray(blocks.coordinates))
    k = values.shape[1]
    lo = np.full(3, step)
    hi = np.full(3, _L - step)
    truth, truth_error = _true_volumes(fields_true, lo, hi)
    result = {"case": name, "n": n, "refine": refine,
              "blocks": int(len(values)), "truth": truth.tolist(),
              "truth_error": truth_error.tolist(), "routes": {}}

    # the shared lattice, whose cell is every distance's unit
    t0 = time.perf_counter()
    draws, corner, cell = _draws_lattice(blocks, values, _largest)
    lattice_seconds = time.perf_counter() - t0
    result["lattice"] = {"shape": list(draws.shape[:3]),
                         "cell": float(cell[0]), "seconds": lattice_seconds}
    unit = float(cell[0])

    # current
    t0 = time.perf_counter()
    meshes = blocks._contour_fields(values, _largest, 0.0, "rock")
    seconds = time.perf_counter() - t0
    bodies, kinds, triangles, points = [], [], 0, []
    for mesh in meshes:
        if mesh is None or mesh.n_data == 0:
            bodies.append(None)
            kinds.append("empty")
            continue
        verts = np.asarray(mesh.coordinates, dtype=float)
        faces = np.asarray(mesh.triangles)
        kinds.append(type(mesh).__name__)
        triangles += len(faces)
        bodies.append(_manifold(verts, faces))
        points.append(verts)
    volumes, overlap, gap = _measure_bodies(bodies, lo, hi)
    points = np.concatenate(points) if points else np.zeros((0, 3))
    inside = np.all((points > lo + 1e-6) & (points < hi - 1e-6), axis=1)
    result["routes"]["current"] = {
        "seconds": seconds, "volumes": volumes.tolist(), "overlap": overlap,
        "gap": gap, "kinds": kinds, "triangles": triangles,
        "distance": _summary(_distances(fields_true, points[inside]),
                             unit)}

    # nets
    t0 = time.perf_counter()
    net_bodies, net_points = _nets(draws, corner, cell)
    seconds = time.perf_counter() - t0
    kinds = [_kind(v, f) for v, f in net_bodies]
    manifolds = [None if len(f) == 0 else _manifold(v, f)
                 for v, f in net_bodies]
    volumes, overlap, gap = _measure_bodies(manifolds, lo, hi)
    inside = np.all((net_points > lo + 1e-6) & (net_points < hi - 1e-6),
                    axis=1)
    result["routes"]["nets"] = {
        "seconds": seconds, "volumes": volumes.tolist(), "overlap": overlap,
        "gap": gap, "kinds": kinds,
        "converted": [m is not None for m in manifolds],
        "triangles": int(sum(len(f) for _, f in net_bodies)),
        "distance": _summary(_distances(fields_true, net_points[inside]),
                             unit)}

    # tets
    t0 = time.perf_counter()
    tet_volumes, tet_bodies, tet_points = _tets(draws, corner, cell, lo, hi)
    seconds = time.perf_counter() - t0
    kinds = [_kind(v, f) for v, f in tet_bodies]
    manifolds = [None if len(f) == 0 else _manifold(v, f)
                 for v, f in tet_bodies]
    _, overlap, gap = _measure_bodies(manifolds, lo, hi)
    inside = np.all((tet_points > lo + 1e-6) & (tet_points < hi - 1e-6),
                    axis=1)
    result["routes"]["tets"] = {
        "seconds": seconds, "volumes": tet_volumes.tolist(),
        "summed_gap": float(np.prod(hi - lo) - tet_volumes.sum()),
        "overlap": overlap, "gap": gap, "kinds": kinds,
        "converted": [m is not None for m in manifolds],
        "triangles": int(sum(len(f) for _, f in tet_bodies)),
        "distance": _summary(_distances(fields_true, tet_points[inside]),
                             unit)}
    return result


def _print(result):
    total = float(np.prod(np.full(3, _L - 2 * _L / result["n"])))
    truth = np.array(result["truth"])
    print("\n%s  n=%d refine=%d  blocks=%d  lattice=%s (%.1f s)" % (
        result["case"], result["n"], result["refine"], result["blocks"],
        result["lattice"]["shape"], result["lattice"]["seconds"]))
    print("  %-8s %9s %9s %11s %9s %9s %9s %8s  %s" % (
        "route", "gap %", "overlap %", "worst vol %", "dist med", "dist p99",
        "dist max", "seconds", "kinds"))
    for route, r in result["routes"].items():
        error = (np.array(r["volumes"]) - truth) / np.maximum(truth, 1e-9)
        d = r["distance"]
        print("  %-8s %9.4f %9.4f %11.3f %9s %9s %9s %8.2f  %s" % (
            route, 100 * r["gap"] / total, 100 * r["overlap"] / total,
            100 * error[np.argmax(np.abs(error))],
            "-" if d["median"] is None else "%.3f" % d["median"],
            "-" if d["p99"] is None else "%.3f" % d["p99"],
            "-" if d["max"] is None else "%.3f" % d["max"],
            r["seconds"], ",".join(sorted(set(map(str, r["kinds"]))))))


def synthetic(sizes=(16, 32), out=None):
    results = []
    for name in CASES:
        for n in sizes:
            results.append(run_case(name, n))
            _print(results[-1])
        results.append(run_case(name, sizes[0], refine=2))
        _print(results[-1])
    if out:
        with open(out, "w", encoding="utf-8") as stream:
            json.dump(results, stream, indent=1)
    return results


def assen(store, variable, realization=0, out=None):
    """One realization of a stored categorical block model, its columns read
    by the largest-draw rule, every route measured over the whole box. No
    truth here: volumes are set beside the blocks' own count of winners."""
    blocks = geoml.BlockSet3D.open(store, mode="r")
    var = blocks.variables[variable]
    values = np.stack([np.asarray(var.components[label].simulations[
        :, realization], dtype=float) for label in var.labels], axis=1)
    k = values.shape[1]
    box = blocks.bounding_box
    lo = np.asarray(box.min, dtype=float).ravel()
    hi = np.asarray(box.max, dtype=float).ravel()
    held = np.bincount(np.argmax(_largest(values), axis=1),
                       weights=np.prod(np.asarray(blocks.block_size), axis=1),
                       minlength=k)
    result = {"case": "assen", "labels": list(map(str, var.labels)),
              "blocks": int(len(values)), "block_volumes": held.tolist(),
              "routes": {}}
    t0 = time.perf_counter()
    draws, corner, cell = _draws_lattice(blocks, values, _largest)
    result["lattice"] = {"shape": list(draws.shape[:3]),
                         "cell": float(cell[0]),
                         "seconds": time.perf_counter() - t0}

    t0 = time.perf_counter()
    meshes = blocks._contour_fields(values, _largest, 0.0, "rock")
    seconds = time.perf_counter() - t0
    bodies, kinds, triangles = [], [], 0
    for mesh in meshes:
        if mesh is None or mesh.n_data == 0:
            bodies.append(None)
            kinds.append("empty")
            continue
        verts = np.asarray(mesh.coordinates, dtype=float)
        faces = np.asarray(mesh.triangles)
        kinds.append(type(mesh).__name__)
        triangles += len(faces)
        bodies.append(_manifold(verts, faces))
    volumes, overlap, gap = _measure_bodies(bodies, lo, hi)
    result["routes"]["current"] = {
        "seconds": seconds, "volumes": volumes.tolist(), "overlap": overlap,
        "gap": gap, "kinds": kinds, "triangles": triangles}

    t0 = time.perf_counter()
    net_bodies, _ = _nets(draws, corner, cell)
    seconds = time.perf_counter() - t0
    manifolds = [None if len(f) == 0 else _manifold(v, f)
                 for v, f in net_bodies]
    volumes, overlap, gap = _measure_bodies(manifolds, lo, hi)
    result["routes"]["nets"] = {
        "seconds": seconds, "volumes": volumes.tolist(), "overlap": overlap,
        "gap": gap, "kinds": [_kind(v, f) for v, f in net_bodies],
        "converted": [m is not None for m in manifolds],
        "triangles": int(sum(len(f) for _, f in net_bodies))}

    t0 = time.perf_counter()
    tet_volumes, tet_bodies, _ = _tets(draws, corner, cell, lo, hi)
    seconds = time.perf_counter() - t0
    manifolds = [None if len(f) == 0 else _manifold(v, f)
                 for v, f in tet_bodies]
    _, overlap, gap = _measure_bodies(manifolds, lo, hi)
    result["routes"]["tets"] = {
        "seconds": seconds, "volumes": tet_volumes.tolist(),
        "summed_gap": float(np.prod(hi - lo) - tet_volumes.sum()),
        "overlap": overlap, "gap": gap,
        "kinds": [_kind(v, f) for v, f in tet_bodies],
        "converted": [m is not None for m in manifolds],
        "triangles": int(sum(len(f) for _, f in tet_bodies))}

    total = float(np.prod(hi - lo))
    print("\nassen  blocks=%d  lattice=%s (%.1f s)" % (
        result["blocks"], result["lattice"]["shape"],
        result["lattice"]["seconds"]))
    for route, r in result["routes"].items():
        print("  %-8s gap %.4f %%  overlap %.4f %%  %8.1f s  %d tris  %s" % (
            route, 100 * r["gap"] / total, 100 * r["overlap"] / total,
            r["seconds"], r["triangles"], ",".join(map(str, r["kinds"]))))
        print("           volumes / blocks' own: %s" % np.round(
            np.array(r["volumes"]) / np.maximum(held, 1e-9), 4).tolist())
    if out:
        with open(out, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=1)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "synthetic":
        sizes = tuple(int(a) for a in sys.argv[2:] if a.isdigit()) or (16, 32)
        out = next((a for a in sys.argv[2:] if a.endswith(".json")), None)
        synthetic(sizes, out)
    elif sys.argv[1] == "assen":
        out = next((a for a in sys.argv[2:] if a.endswith(".json")), None)
        assen(sys.argv[2], sys.argv[3], int(sys.argv[4]), out)
