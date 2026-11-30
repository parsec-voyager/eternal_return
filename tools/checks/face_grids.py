"""A face's grid sized by its Jacobian where a walk comes in (surface.local_steps()) against sized by the face's least
stretch anywhere (what face_grid() falls back on): what every walk over a mesh's faces keeps must be the same either
way, only found sooner. On recorded maps (tools/probes/record_builds.py), round each recorded build's own place:
- the cells of a square or triangle map's motif levels (surface_cells.tiles()): every third level from the coarsest
  to past the drone's, each in windows of half a cell to 200 cells,
- the plain floor (surface.build_floor()): each recorded floor build's window, a tenth of it to a hundred times,
- the 3D frames' lattices (surface.LocalLattice): each recorded instanced build's level, center and radius, and
  radii twice and four times as big,
- the 3D frames' giant levels (surface.add_levels(): their pieces laid out first as far as the Jacobian where the
  drone is says, face_stretch()), each recorded giant windows' build as it was asked for.

    <Blender's python> -I tools/checks/face_grids.py [--core <folder>] <recordings folder> ...

--core: where an eternal_return_core wheel is unpacked (a smooth chart's points by the core; without it, a bare
Python has none and the add-on's own Python works them out). The cells and the floor's corners must match exactly
(the same grid points, from the same root, in the same order); the lattices' points, places and neighbors too.
The giant levels' pieces must be the same, in the same order (tools/checks/replay_builds.py's comparison). Also how
long each way took. PASS or FAIL at the end.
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
# What the face-wide bound is forced by: a grid never has more points than this, so the Jacobian's is never tried
NEVER = 10 ** 30


def each_way(surface, work):
    """work() with grids sized and giant levels laid out by the Jacobian where the walk or the drone is, then by the
    face's least and most stretch anywhere: (answers, seconds) of each"""
    out, seconds = [], []
    local, stretch = surface.LOCAL_LEAST, surface.face_stretch
    for least, how in ((local, stretch), (NEVER, lambda *args: None)):
        surface.LOCAL_LEAST, surface.face_stretch = least, how
        start = time.perf_counter()
        try:
            out.append(work())
        except Exception as error:          # (the same failure either way passes too)
            out.append(repr(error))
        finally:
            surface.LOCAL_LEAST, surface.face_stretch = local, stretch
        seconds.append(time.perf_counter() - start)
    return out, seconds


def same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if not isinstance(a, tuple):
        # (A giant level's pieces: as tools/checks/replay_builds.py compares a build's answers)
        found = []
        replay.different(a, b, "pieces", found)
        return not found
    return len(a) == len(b) and all(np.array_equal(x, y, equal_nan=np.asarray(x).dtype.kind in "fc")
                                    for x, y in zip(a, b))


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
    surface_cells = importlib.import_module(PACKAGE + ".surface_cells")
    global replay
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import replay_builds as replay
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

        counts = {"cells": [0, 0], "floor": [0, 0], "lattice": [0, 0], "giant": [0, 0]}
        times = {kind: [0.0, 0.0] for kind in counts}

        def check(kind, what, work):
            nonlocal failed
            (a, b), seconds = each_way(surface, work)
            counts[kind][0] += 1
            times[kind][0] += seconds[0]
            times[kind][1] += seconds[1]
            if not same(a, b):
                counts[kind][1] += 1
                failed += 1
                print(f"    DIFFERENT {kind} {what}")

        for args in calls("surface_substitution.built_from_cells"):
            world, faces, _d, _motifs, _coarse, _foot, center, _reach, _camera, _within, _height, below = args
            unit = surface.level_cell(world, below)
            for d in range(0, world.n + 12, 3):
                cell = unit * float(world.k) ** (world.n - d)
                for share in (0.5, 4.0, 30.0, 200.0):
                    def cells(d=d, window=cell * share):
                        level = surface_cells.tiles(world, faces, d, center, window)
                        return level.face, level.kind, level.coef
                    check("cells", f"n {world.n} level {d} window {share} cells", cells)
        for args in calls("surface.floor_job"):
            world, camera, below, window, settings_cells = args
            for share in (0.1, 1.0, 10.0, 100.0):
                def floor(window=window * share):
                    corners, sizes, colors, level, split = surface.build_floor(world, camera, below, window,
                                                                               settings_cells)
                    return corners, sizes, colors, np.array([level, split])
                check("floor", f"n {world.n} window x{share}", floor)
        for args in calls("surface.built_mesh_pieces"):
            world, level, center, radius = args[:4]
            for times_radius in (1, 2, 4):
                def lattice(r=radius * times_radius):
                    found = surface.LocalLattice(world.topology, world.across(level), center, r)
                    return (np.array(found.keys, dtype=object), found.places, found.neighbors, found.inner,
                            found.edges)
                check("lattice", f"n {world.n} level {level} radius {radius * times_radius}", lattice)
        for args in calls("surface.levels_pieces"):
            check("giant", f"n {args[0].n} levels {list(args[5])}", lambda args=args: surface.add_levels(*args))
        print(f"{os.path.basename(folder.rstrip('/'))}: " + "; ".join(
            f"{kind} {n - bad} of {n} the same, local {times[kind][0]:.2f} s, face-wide {times[kind][1]:.2f} s"
            for kind, (n, bad) in counts.items()))
    print("PASS" if not failed else f"FAIL ({failed} different)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
