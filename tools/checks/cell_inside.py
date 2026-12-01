"""A cells map's giant answer (surface_cells.inside(): the piece of a level the point below is in, and how far it is
from any piece's edge) by the core (cell_inside(), Rust: inside.rs) against the add-on's own, on recorded maps' worlds
(tools/probes/record_builds.py: the cells floor builds' worlds, faces, motifs and points below): each motif, levels
from 0 to past the world's, points on random faces at random bases and offsets (cell corners and edges among them),
and the same meshes made worlds of k = 3 cells across a level, 4 to 700 levels deep (past a float's range): to the bit.
    <Blender's python> -I tools/checks/cell_inside.py --core <folder> <recordings folder> ...
--core: where an eternal_return_core wheel with cell_inside is unpacked. PASS or FAIL at the end, and how many calls
found a piece.
"""

import copy
import importlib
import os
import pickle
import random
import struct
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
BUILDS = 8          # recorded builds a folder
POINTS = 12         # random points a level


def bits(x):
    if isinstance(x, float):
        return ("f", struct.unpack("<Q", struct.pack("<d", x))[0])
    if isinstance(x, (list, tuple)):
        return tuple(bits(y) for y in x)
    return x


def main():
    arguments = sys.argv[1:]
    if arguments[:1] == ["--core"]:
        sys.path.insert(0, arguments[1])
        arguments = arguments[2:]
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    background = importlib.import_module(PACKAGE + ".background")
    surface = importlib.import_module(PACKAGE + ".surface")
    cells = importlib.import_module(PACKAGE + ".surface_cells")
    native = surface._native
    if getattr(native, "cell_inside", None) is None:
        print("FAIL (no core with cell_inside: --core)")
        return 1
    rng = random.Random(11)
    motifs = {}
    total = {"calls": 0, "different": 0, "found": 0, "triangles": 0}
    shown = []

    def core_motif(motif):
        if id(motif) not in motifs:
            kinds = []
            for kind, (polygons, counts) in motif.bars.items():
                polygons = np.ascontiguousarray(polygons, dtype=np.float64)
                kinds.append((int(kind), polygons.ravel(), int(polygons.shape[1]),
                              np.ascontiguousarray(counts, dtype=np.int64),
                              np.ascontiguousarray(motif.edges[kind], dtype=np.int64),
                              np.ascontiguousarray(motif.paints[kind], dtype=np.int64)))
            motifs[id(motif)] = (motif, native.CellMotif(kinds))
        return motifs[id(motif)][1]

    def ask(world, faces, below, d, motif):
        found, clearance = cells.inside(world, faces, below, d, motif)
        want = (None if found is None else (bool(found[0]), int(found[1])), float(clearance))
        sides = int(world.topology._sides[below.face])
        got = native.cell_inside(core_motif(motif), world.N, world.n, world.k, world.rho, d, sides, below.base[0],
                                 below.base[1], (float(below.d[0]), float(below.d[1])), float(faces.sigma[below.face]))
        total["calls"] += 1
        total["found"] += found is not None
        total["triangles"] += sides == 3
        if bits(want) != bits(tuple(got)):
            total["different"] += 1
            if len(shown) < 10:
                shown.append(f"k {world.k} n {world.n} level {d} face {below.face} base {below.base} d "
                             f"{tuple(below.d)}: add-on {want}, core {got}")

    def points(world, below):
        """The recorded point below, and random ones: a face, a base on it, an offset (some on cell corners and
        edges: whole bases, offset 0)"""
        top = world.topology
        out = [below]
        for p in range(POINTS):
            b = copy.copy(below)
            b.world, b.n = world, world.n
            b.face = f = rng.randrange(len(top._sides))
            N = world.N
            if top._sides[f] == 4:
                I, J = rng.randint(0, N), rng.randint(0, N)
            else:
                I = rng.randint(0, N)
                J = rng.randint(0, N - I)
            if p % 4 == 0:
                # A cell's corner of some level: the base a multiple of a power of k
                step = world.k ** rng.randint(0, world.n)
                I, J = I - I % step, J - J % step
            b.base = (I, J)
            b.d = np.zeros(2) if p % 4 == 0 else np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)])
            out.append(b)
        return out

    def levels(n):
        return sorted({0, 1, 2, max(n // 2, 0), max(n - 1, 0), n, n + 1, n + 3, rng.randint(0, n + 2)})

    for folder in arguments:
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)
        names = [n for n in sorted(os.listdir(folder)) if "built_from_cells" in n]
        for name in names[:: max(1, len(names) // BUILDS)][:BUILDS]:
            with open(os.path.join(folder, name), "rb") as f:
                record = pickle.load(f)
            args = background.loads(record["call"])[1]
            world, faces, motif_list, below = args[0], args[1], args[3], args[-1]
            for motif in motif_list:
                for d in levels(world.n):
                    for b in points(world, below):
                        ask(world, faces, b, d, motif)
            # The same mesh made worlds of k = 3, of 4 to 700 levels
            faces3 = copy.copy(faces)
            faces3.rule = cells.CellRule(3)
            top = world.topology
            for n3 in (4, 37, 300, 700):
                f = rng.randrange(len(top._sides))
                N3 = 3 ** n3
                world3 = surface.World(n3, (surface.FACE, f, N3 // 3, N3 // 3), world.rho, top, 3)
                b3 = copy.copy(below)
                b3.world, b3.n, b3.face, b3.base, b3.d = world3, n3, f, (N3 // 3, N3 // 3), np.zeros(2)
                for d in levels(n3) if n3 < 100 else sorted({0, 1, 5, n3 // 2, n3 - 1, n3, n3 + 1}):
                    for b in points(world3, b3):
                        ask(world3, faces3, b, d, motif_list[0])
    print(f"{total['calls']} calls, {total['found']} found a piece, {total['triangles']} on triangles, "
          f"{total['different']} different")
    for line in shown:
        print("  " + line)
    print("PASS" if total["calls"] and not total["different"] else "FAIL")
    return 0 if total["calls"] and not total["different"] else 1


if __name__ == "__main__":
    sys.exit(main())
