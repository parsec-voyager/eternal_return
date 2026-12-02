"""Polygon and mesh helpers the surface engine's floors and levels (surface.py, surface_substitution.py, motif.py) and
the 3D parts (parts.py) share: convex polygons cut by half planes (clip_half_planes()), huge polygons cut near the
camera for depth precision (split_near(), split_near_flat()), a polygon's corners taken by index (take_corners()), a
piece extruded into a solid (solid_faces()), and a mesh written straight into Blender's attribute arrays
(write_mesh()). The cuts are the core's (Rust).
"""

import numpy as np

# The engine in Rust (the eternal_return_core wheel's): the add-on ships the wheel it needs, so every function it calls
# is there
from eternal_return_core import _native


def clip_half_planes(points, counts, normals, offsets):
    """Convex polygons (n, corners, d: points of any dimension) each cut to normal . p <= offset (its own normal and
    offset), keeping order, by the core (Rust: one pass over the corners, without Python's lock): a third of a deep
    floor level's bars were these cuts (to its face, to its box, into pieces)"""
    if not len(points):
        return points, counts
    width, d = points.shape[1:]
    pieces, width, piece_counts = _native.clip_half_planes(
        np.ascontiguousarray(points, dtype=np.float64), np.ascontiguousarray(counts, dtype=np.int64), width, d,
        np.ascontiguousarray(normals, dtype=np.float64), np.ascontiguousarray(offsets, dtype=np.float64))
    return (np.frombuffer(pieces, dtype=np.float64).reshape(-1, width, d),
            np.frombuffer(piece_counts, dtype=np.int64))


# split_near(): a polygon is cut once it's more than this many times bigger than its distance from the middle (or the
# tile's size near it)
SPLIT_RATIO = 4.0


def split_near(points, counts, middle, tile, ratio=SPLIT_RATIO):
    """Convex polygons (n, corners, d: their first three coordinates a place, any after carried along) that are more
    than ratio times bigger than their distance from middle (or tile, near it), cut on the planes at middle +- tile *
    2^k along each axis, by the core (Rust): tiles() in three dimensions, for surfaces that fold (a mesh's levels and
    floor). A polygon's depth near the camera is interpolated from its corners, in float32 from its object's middle, so
    one reaching tens of thousands of units off (a coarse level's band holding the whole view, a floor cell a quarter of
    the window across) had it wrong near the camera by about as much as the layers of finer levels on top are apart,
    and they z-fought: a giant band flickered against the floor as the camera moved. Cut so, each piece is no more than
    about its distance from the camera across. Returns (points, counts, rows: the polygon each piece is of)."""
    width, d = points.shape[1:]
    pieces, width, piece_counts, rows = _native.split_near(
        np.ascontiguousarray(points, dtype=np.float64), np.ascontiguousarray(counts, dtype=np.int64), width, d,
        tuple(float(m) for m in middle), float(tile), float(ratio))
    return (np.frombuffer(pieces, dtype=np.float64).reshape(-1, width, d),
            np.frombuffer(piece_counts, dtype=np.int64), np.frombuffer(rows, dtype=np.int64))


def split_near_flat(corners, sizes, middle, tile, ratio=SPLIT_RATIO):
    """split_near() of polygons given as their corners in a row (m, d) and how many each has, answered the same way:
    (corners, sizes, rows: the polygon each piece is of), by the core on the flat arrays as they are"""
    corners = np.asarray(corners)
    d = corners.shape[1]
    pieces, piece_sizes, rows = _native.split_near_flat(
        np.ascontiguousarray(corners, dtype=np.float64), np.ascontiguousarray(sizes, dtype=np.int64), d,
        tuple(float(m) for m in middle), float(tile), float(ratio))
    return (np.frombuffer(pieces, dtype=np.float64).reshape(-1, d), np.frombuffer(piece_sizes, dtype=np.int64),
            np.frombuffer(rows, dtype=np.int64))


def take_corners(points, indices):
    """points (n, corners, 2) rearranged along each row by indices (n, m)"""
    return points[np.arange(len(points))[:, None], indices]


def solid_faces(polygon, axes="xy", low=0.0, high=1.0, open_faces=()):
    """A piece's faces in its own units, for a mesh of its own (parts.py instances them): a simple polygon of any shape
    (an arch's outline too), its corners in the two axes named (e.g. "xz" for an outline standing up), extruded along
    the third from low to high: its sides, and its caps unless open ("-y", "+y" and so on), wound to face out whichever
    way the polygon was given. As (corners (n, 3), corners per face (m,))."""
    a, b = ("xyz".index(axes[0]), "xyz".index(axes[1]))
    k = 3 - a - b
    polygon = np.asarray(polygon, dtype=float)
    area = np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1])
    # Counterclockwise looking down the extrusion axis, so its sides face out and its high cap up it
    if (area < 0) == ((a, b, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))):
        polygon = polygon[::-1]
    count = len(polygon)
    rings = np.zeros((2, count, 3))
    rings[:, :, a], rings[:, :, b] = polygon[:, 0], polygon[:, 1]
    rings[0, :, k], rings[1, :, k] = low, high
    following = np.roll(np.arange(count), -1)
    sides = np.stack([rings[0], rings[0][following], rings[1][following], rings[1]], axis=1).reshape(-1, 3)
    corners, sizes = [sides], [np.full(count, 4)]
    axis = "xyz"[k]
    if "+" + axis not in open_faces:
        corners.append(rings[1])
        sizes.append([count])
    if "-" + axis not in open_faces:
        corners.append(rings[0][::-1])
        sizes.append([count])
    return np.concatenate(corners), np.concatenate(sizes).astype(np.int64)


def written_faces(sizes, count, fan):
    """write_mesh()'s faces without the core's face_topology(): (corner_vert, face_starts), each polygon its own
    corners in a row, or with fan, one of five corners or more in (sizes - 1) // 2 pieces fanned from its first corner;
    their edges Blender works out itself"""
    starts = np.cumsum(sizes) - sizes
    if not fan:
        return np.arange(count, dtype=np.int32), starts
    # Polygon f in (sizes - 1) // 2 pieces: piece j has its corners 0, 2j + 1, 2j + 2 and, unless that's past its
    # last, 2j + 3
    pieces = (sizes - 1) // 2
    polygon = np.repeat(np.arange(len(sizes)), pieces)
    j = np.arange(len(polygon)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    first = starts[polygon]
    four = 2 * j + 3 < sizes[polygon]
    piece_sizes = np.where(four, 4, 3)
    face_starts = np.cumsum(piece_sizes) - piece_sizes
    corner_vert = np.empty(int(piece_sizes.sum()), dtype=np.int32)
    corner_vert[face_starts] = first
    corner_vert[face_starts + 1] = first + 2 * j + 1
    corner_vert[face_starts + 2] = first + 2 * j + 2
    corner_vert[face_starts[four] + 3] = (first + 2 * j + 3)[four]
    return corner_vert, face_starts


def write_mesh(obj, corners, sizes, colors, normals=None, convex=False):
    """obj's mesh as faces, each with its own corners (a face's in a row), colored per face by "Col", which Solid mode
    shows, with normals as Blender's free custom normals if given.

    Corners and the corner list go straight into their attribute arrays, and the faces get only their starts (each
    face's corner count follows from the next one's start): through vertices.co, loops.vertex_index and loop_total,
    a girih level of 10k faces took 6.9 ms, which a dive spent some 30 times a second, and 1.4 ms this way, the same
    mesh (~/blender_tests/girih/perf/write_mesh_equal.py).

    What Blender does with a written mesh before it's drawn is kept short too (a tenth of the main thread
    in a dive, with some 20 levels written a second):
    - Without normals given, the faces are flat ("sharp_face"): each has its own corners, so it looks the same, but
      for a smooth mesh Blender works out every vertex's normal (and which faces meet at it, for that).
    - With convex, faces of five corners and more are written as quadrilaterals (and a triangle, for an odd one)
      fanned from their first corner, sharing its corners: Blender cuts a polygon of five corners or more into
      triangles by a general method (for any outline), ten times the work of a quadrilateral's. Only for polygons
      known to be convex, and flat.
    - "Col" is a color per vertex (a face's corners are its own vertices), so the colors don't depend on how the
      faces are cut: a caller's array of one value per corner still fits ("Col", or its own attributes on points).
    - The edges are given (the core's face_topology(), with the corners' order and the fan): a mesh written with faces
      and no edges has Mesh.update() work them out, more than half of a floor level's write (4.6 ms of 8.3 for one of
      330,000 corners)."""
    if obj is None or obj.type != 'MESH':
        return
    mesh = obj.data
    count = len(corners)
    sizes = np.ascontiguousarray(sizes, dtype=np.int64)
    fan = bool(convex and normals is None and len(sizes) and int(sizes.max()) > 4)
    edges = None
    if count:
        try:
            corner_vert, face_starts, edges, corner_edge = (np.frombuffer(found, dtype=np.int32)
                                                            for found in _native.face_topology(sizes, fan))
        except ValueError:
            # (A face of fewer than three corners: written as it is, Blender's way)
            pass
    if edges is None:
        corner_vert, face_starts = written_faces(sizes, count, fan)
    mesh.clear_geometry()
    mesh.vertices.add(count)
    mesh.loops.add(len(corner_vert))
    mesh.polygons.add(len(face_starts))
    if edges is not None:
        mesh.edges.add(len(edges) // 2)
    if count:
        mesh.attributes["position"].data.foreach_set("vector", np.asarray(corners, dtype=np.float32).ravel())
        mesh.attributes[".corner_vert"].data.foreach_set("value", corner_vert)
        if edges is not None:
            mesh.attributes[".edge_verts"].data.foreach_set("value", edges)
            mesh.attributes[".corner_edge"].data.foreach_set("value", corner_edge)
    # As a memoryview: given a numpy array, polygons' foreach_set takes it number by number (3.9 ms for a floor level of
    # 84,000 faces, against 1.5); the attributes' take numpy's as fast either way
    mesh.polygons.foreach_set("loop_start", memoryview(np.ascontiguousarray(face_starts, dtype=np.int32)))
    attribute = mesh.color_attributes.get("Col") or mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    if count:
        colors = np.repeat(np.asarray(colors, dtype=np.float32).reshape(-1, 4), sizes, axis=0)
        attribute.data.foreach_set("color", colors.ravel())
    mesh.color_attributes.active_color = attribute
    mesh.color_attributes.render_color_index = 0
    if normals is not None:
        custom = mesh.attributes.get("custom_normal") or mesh.attributes.new("custom_normal", 'FLOAT_VECTOR', 'CORNER')
        if count:
            custom.data.foreach_set("vector", np.asarray(normals, dtype=np.float32).ravel())
    elif len(face_starts):
        sharp = mesh.attributes.get("sharp_face") or mesh.attributes.new("sharp_face", 'BOOLEAN', 'FACE')
        sharp.data.foreach_set("value", np.ones(len(face_starts), dtype=bool))
    mesh.update()
