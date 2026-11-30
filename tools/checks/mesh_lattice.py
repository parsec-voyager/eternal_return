"""A mesh's lattice near a point (surface.LocalLattice, what a surface map's 3D frames stand on) by the core (Rust:
mesh_lattice_near) against the add-on's own walk (LocalLattice.by_faces()), on recorded maps' smooth charts
(tools/probes/record_builds.py): at each recorded instanced build's level, center and radius, and radii twice and
four times as big; and each recorded giant windows' build (surface.levels_pieces(), its pieces laid out round the
drone's vertex) as a whole.

    <Blender's python> -I tools/checks/mesh_lattice.py --core <folder> [--tolerance <t>] <recordings folder> ...

--core: where an eternal_return_core wheel with mesh_lattice_near is unpacked. The keys, which points are within
the reach, the neighbors and the edges must be the same; places, normals and slopes within tolerance (1e-9) of the
biggest of their array (the two charts' floats add in another order). The giant windows' pieces must be the same
(tools/checks/replay_builds.py's comparison, within the same tolerance). Also how long each way took. PASS or FAIL at
the end.
"""

import importlib
import os
import pickle
import sys
import time
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
TOLERANCE = 1e-9


def lattices(surface, work):
    """work() by the core, then by the add-on's own walk: (answers, seconds of each, the second time: the first grows
    the chart's trees for both)"""
    out, seconds = [], []
    native = surface._native
    for core in (native, None):
        surface._native = core
        try:
            work()
            start = time.perf_counter()
            out.append(work())
            seconds.append(time.perf_counter() - start)
        finally:
            surface._native = native
    return out, seconds


def compared(a, b):
    """Where two LocalLattices differ (an empty list: nowhere)"""
    found = []
    if list(a.keys) != list(b.keys):
        found.append(f"keys: {len(a.keys)} against {len(b.keys)}")
        return found
    for name in ("inner", "neighbors", "edges"):
        x, y = np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
        if x.shape != y.shape or not np.array_equal(x, y):
            found.append(f"{name}: {x.shape} against {y.shape}")
    if a.center_row != b.center_row:
        found.append(f"center row {a.center_row} against {b.center_row}")
    for name in ("places", "normals", "slopes"):
        x, y = np.asarray(getattr(a, name), dtype=float), np.asarray(getattr(b, name), dtype=float)
        size = max(float(np.abs(y).max(initial=0.0)), 1.0)
        off = float(np.abs(x - y).max(initial=0.0)) if x.shape == y.shape else np.inf
        if not off <= TOLERANCE * size:
            found.append(f"{name}: {off:.3g} apart (of {size:.3g})")
    return found


def main():
    global TOLERANCE
    arguments = sys.argv[1:]
    while arguments[:1] and arguments[0] in ("--core", "--tolerance"):
        if arguments[0] == "--core":
            sys.path.insert(0, arguments[1])
        else:
            TOLERANCE = float(arguments[1])
        arguments = arguments[2:]
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    background = importlib.import_module(PACKAGE + ".background")
    surface = importlib.import_module(PACKAGE + ".surface")
    parts = importlib.import_module(PACKAGE + ".parts")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import replay_builds as replay
    replay.TOLERANCE = TOLERANCE
    if getattr(surface._native, "mesh_lattice_near", None) is None:
        print("FAIL (no core with mesh_lattice_near: --core)")
        return 1
    failed = 0
    for folder in arguments:
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)

        def calls(start):
            for name in sorted(os.listdir(folder)):
                if name.startswith(start) and name.endswith(".pickle"):
                    with open(os.path.join(folder, name), "rb") as f:
                        yield background.loads(pickle.load(f)["call"])[1]

        counts = {"lattice": [0, 0], "giant": [0, 0]}
        times = {kind: [0.0, 0.0] for kind in counts}
        for args in calls("surface.built_mesh_pieces"):
            world, level, center, radius = args[:4]
            top = world.topology
            if not hasattr(top.chart, "_core_ask"):
                continue
            M = world.across(level)
            if surface.is_whole(top, M):
                continue
            for times_radius in (1, 2, 4):
                r = radius * times_radius
                (a, b), seconds = lattices(surface, lambda: surface.LocalLattice(top, M, center, r))
                counts["lattice"][0] += 1
                times["lattice"][0] += seconds[0]
                times["lattice"][1] += seconds[1]
                found = compared(a, b)
                if found:
                    counts["lattice"][1] += 1
                    failed += 1
                    print(f"    DIFFERENT lattice n {world.n} level {level} radius {r}: " + "; ".join(found))
        for args in calls("surface.levels_pieces"):
            if not hasattr(args[0].topology.chart, "_core_ask"):
                continue

            def giant(args=args):
                parts._local.clear()
                return surface.add_levels(*args)
            (a, b), seconds = lattices(surface, giant)
            counts["giant"][0] += 1
            times["giant"][0] += seconds[0]
            times["giant"][1] += seconds[1]
            found = []
            replay.different(a, b, "pieces", found)
            if found:
                counts["giant"][1] += 1
                failed += 1
                print(f"    DIFFERENT giant n {args[0].n} levels {list(args[5])}: " + "; ".join(found[:3]))
        print(f"{os.path.basename(folder.rstrip('/'))}: " + "; ".join(
            f"{kind} {n - bad} of {n} the same, core {times[kind][0]:.2f} s, Python {times[kind][1]:.2f} s"
            for kind, (n, bad) in counts.items()))
    print("PASS" if not failed else f"FAIL ({failed} different)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
