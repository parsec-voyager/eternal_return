"""Flight harness probe (tools/flight_sim.py --probe): a cells map's giant answer (surface_cells.inside(): the piece of
a level the point below is in, and how far it is from any piece's edge) held to the bit against the core's
(cell_inside(), Rust: inside.rs; a core after 0.20.0), call by call in flight. INSIDE lines at the end: calls, how
many differed, how many found a piece, the deepest level asked, the first few differences."""

import functools
import importlib
import struct

import numpy as np

TOTAL = {"calls": 0, "different": 0, "found": 0, "deepest": 0, "triangles": 0}
SHOWN = []
MOTIFS = {}     # id(motif) -> (motif, its CellMotif)


def bits(x):
    if isinstance(x, float):
        return ("f", struct.unpack("<Q", struct.pack("<d", x))[0])
    if isinstance(x, (list, tuple)):
        return tuple(bits(y) for y in x)
    return x


def setup(m):
    package = m.__name__.rpartition(".")[0]
    sc = importlib.import_module(package + ".surface_cells")
    native = sc.surface._native if hasattr(sc, "surface") else None
    native = getattr(native, "cell_inside", None) and native
    if native is None:
        print("INSIDE no core with cell_inside", flush=True)
        return
    real = sc.inside

    def core_motif(motif):
        kept = MOTIFS.get(id(motif))
        if kept is None or kept[0] is not motif:
            kinds = []
            for kind, (polygons, counts) in motif.bars.items():
                polygons = np.ascontiguousarray(polygons, dtype=np.float64)
                kinds.append((int(kind), polygons.ravel(), int(polygons.shape[1]),
                              np.ascontiguousarray(counts, dtype=np.int64),
                              np.ascontiguousarray(motif.edges[kind], dtype=np.int64),
                              np.ascontiguousarray(motif.paints[kind], dtype=np.int64)))
            kept = MOTIFS[id(motif)] = (motif, native.CellMotif(kinds))
        return kept[1]

    @functools.wraps(real)
    def inside(world, faces, below, d, motif):
        out = real(world, faces, below, d, motif)
        f = below.face
        sides = int(world.topology._sides[f])
        got = native.cell_inside(core_motif(motif), world.N, world.n, world.k, world.rho, d, sides, below.base[0],
                                 below.base[1], (float(below.d[0]), float(below.d[1])), float(faces.sigma[f]))
        found, clearance = out
        want = (None if found is None else (bool(found[0]), int(found[1])), float(clearance))
        TOTAL["calls"] += 1
        TOTAL["found"] += found is not None
        TOTAL["deepest"] = max(TOTAL["deepest"], world.n - d)
        TOTAL["triangles"] += sides == 3
        if bits(want) != bits(tuple(got)):
            TOTAL["different"] += 1
            if len(SHOWN) < 8:
                SHOWN.append(f"n {world.n} level {d} sides {sides}: add-on {want}, core {got}")
        return out
    sc.inside = inside


def frame(t, number, m, scene):
    pass


def report(out):
    print("INSIDE {calls} calls, {different} different, {found} found a piece, {triangles} on triangles, levels down "
          "to {deepest} under the world's".format(**TOTAL), flush=True)
    for line in SHOWN:
        print("INSIDE " + line, flush=True)
