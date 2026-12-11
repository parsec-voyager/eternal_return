"""The point below (surface.Below) by the core (Rust: surface_below) against the add-on's own walk (Below(...,
core=False): the Python one the core leaves a smooth chart's border to), on recorded maps' worlds
(tools/probes/record_builds.py: every recorded build that was sent its world and its point below): the drone's own
point, points round it a tenth of its height to a hundred heights away, points far enough to start from the search of
every face, and walks from a start (the drone's base).

    <Blender's python> -I tools/checks/below.py --core <folder> [--tolerance <t>] <recordings folder> ...

--core: where an eternal_return_core wheel with surface_below is unpacked. The face and the base must be the same; the
offset in steps, the base's offset, the foot and the normal within tolerance (1e-9) of their size, and the height
too. Except by a corner on a smooth chart, where the core's walk also looks at the faces round the vertex that the
Python walk can't cross to (below.rs: the vertex fix): there the core's point may be another face's, as long as it's no
further. And past 2^32 cells across a face on such a chart, where the core searches a point found from far off
(2^20 cells: a search of every face's start) again from the level's point nearest it (a float holds a height only so
far from its base): there the base is the core's own, by the foot, and the face and the height (to 1e-6) must be the
Python's, whose foot is the coarser. And from a start far from the point, where the core (0.27.0) searches every
face and the Python walks from the start: there the core's point must be no further than the Python's. Also how long each way took. PASS or FAIL at the end.

On a smooth chart the Python walk asks the core's chart for each face's nearest point too (SmoothChart.nearest()), so
there what's held to the Python is the walk across faces and the search of every face; on a flat one, all of it.
"""

import importlib
import os
import pickle
import random
import sys
import time
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
TOLERANCE = 1e-9
# The core's smooth::CORNER_BITS: past this many bits of cells across a face its walk looks round a vertex from near it
# too, not only from on it (by_corner())
CORNER_BITS = 32
# The core's below::REBASE_CELLS: a point found from further off is searched again from the level's point nearest it
REBASE_CELLS = 2.0 ** 20
# The core's below::GLOBAL_BITS: under this many bits of cells across a face it searches every face from a far start
GLOBAL_BITS = 40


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
    if getattr(surface._native, "surface_below", None) is None:
        print("FAIL (no core with surface_below: --core)")
        return 1
    rng = random.Random(7)
    failed = 0
    for folder in arguments:
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)
        cases = []
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_") or not name.endswith(".pickle"):
                continue
            with open(os.path.join(folder, name), "rb") as f:
                record = pickle.load(f)
            if "call" not in record:
                continue
            args = background.loads(record["call"])[1]
            world = next((a for a in args if isinstance(a, surface.World)), None)
            below = next((a for a in args if isinstance(a, surface.Below)), None)
            if world is None or below is None or below.n != world.n:
                continue
            p = np.asarray(below.q, dtype=float) * world.rho
            h = max(abs(below.height) * world.rho, 1e-12 * world.rho)
            points = [(p, None), (p, (below.face, *below.base))]
            for scale in (0.1, 1.0, 10.0, 100.0):
                for _ in range(3):
                    offset = np.array([rng.gauss(0.0, 1.0) for _ in range(3)])
                    points.append((p + offset / np.linalg.norm(offset) * scale * h, None))
            for units in (3.0, 30.0):
                offset = np.array([rng.gauss(0.0, 1.0) for _ in range(3)])
                points.append((offset / np.linalg.norm(offset) * units * world.rho, None))
            cases.append((world, points))
        seconds, count, bad, fixed, rebased, searched = [0.0, 0.0], 0, 0, 0, 0, 0
        for world, points in cases:
            for p, start in points:
                found = []
                # The core's walk, then the add-on's own (core=False, not the core turned off: since the fallbacks
                # went on 2 December, the rest of what the walk asks needs the core)
                for k, core in enumerate((True, False)):
                    # (Timed the second time: the first grows the chart's trees and caches for both)
                    for timed in (False, True):
                        start_time = time.perf_counter()
                        try:
                            answer = surface.Below(world, p, start, core=core)
                        except Exception as error:
                            answer = repr(error)
                        if timed:
                            seconds[k] += time.perf_counter() - start_time
                            found.append(answer)
                count += 1
                a, b = found
                problems = []
                if isinstance(a, str) or isinstance(b, str):
                    if not (isinstance(a, str) and isinstance(b, str)):
                        problems.append(f"{a if isinstance(a, str) else 'found'} against {b if isinstance(b, str) else 'found'}")
                else:
                    if a.face != b.face or tuple(a.base) != tuple(b.base):
                        nearer = squared_distance(b) - squared_distance(a)
                        if (a.face == b.face and deep(world) and float(np.abs(np.asarray(a.d, dtype=float)).max()) <= 1.0
                                and float(np.abs(np.asarray(b.d, dtype=float)).max()) > REBASE_CELLS
                                and abs(a.height - b.height) <= 1e-6 * max(abs(b.height), 1.0)):
                            rebased += 1
                            continue
                        # (from a start far from the point the core searches every face, where the Python walks from
                        # the start a side at a time, 12 at most, and may end on the way: the core's the nearer, or as
                        # near on another face)
                        if (start is not None and not by_corner(world, b) and world.N.bit_length() <= GLOBAL_BITS
                                and nearer >= -TOLERANCE * max(squared_distance(b), 1.0)):
                            searched += 1
                            if searched <= 3:
                                print(f"    FROM A FAR START n {world.n} p {np.round(p, 6)} start {start}: face {a.face} {a.base} "
                                      f"against {b.face} {b.base}, the core's {nearer:.3g} square units nearer")
                            continue
                        if by_corner(world, b) and nearer >= -TOLERANCE * max(squared_distance(b), 1.0):
                            fixed += 1
                            if fixed <= 6:
                                print(f"    BY A CORNER n {world.n} p {np.round(p, 6)} start {start}: face {a.face} {a.base} "
                                      f"against {b.face} {b.base}, the core's {nearer:.3g} square units nearer")
                            continue
                        problems.append(f"face {a.face} {a.base} against {b.face} {b.base}")
                    else:
                        for field in ("d", "base_offset", "foot", "normal"):
                            x, y = np.asarray(getattr(a, field), dtype=float), np.asarray(getattr(b, field), dtype=float)
                            size = max(float(np.abs(y).max(initial=0.0)), 1.0)
                            if not float(np.abs(x - y).max(initial=0.0)) <= TOLERANCE * size:
                                problems.append(f"{field} {x} against {y}")
                        if not abs(a.height - b.height) <= TOLERANCE * max(abs(b.height), 1.0):
                            problems.append(f"height {a.height} against {b.height}")
                if problems:
                    bad += 1
                    failed += 1
                    if bad <= 6:
                        print(f"    DIFFERENT n {world.n} p {np.round(p, 6)} start {start}: " + "; ".join(problems[:3]))
        print(f"{os.path.basename(folder.rstrip('/'))}: {count - bad - fixed - rebased - searched} of {count} the same, {fixed} "
              f"the core's nearer by a corner, {rebased} the core's from by the foot, {searched} the core's nearer from a far "
              f"start | core {1e3 * seconds[0]:.1f} ms, "
              f"Python {1e3 * seconds[1]:.1f} ms")
    print("PASS" if not failed else f"FAIL ({failed} different)")
    return 1 if failed else 0


def squared_distance(below):
    """The squared distance (units) from below's point to the surface's point it found"""
    return float(np.sum((below.q - below.foot) ** 2))


def deep(world):
    """Whether the core searches a point found from far off again from by its foot there (below.rs: a smooth chart's
    vertex fix, past 2^CORNER_BITS cells across a face)"""
    return not world.topology.chart.flat_cells and world.N.bit_length() > CORNER_BITS


def by_corner(world, below):
    """Whether the Python walk's point is where the core's walk also looks at every face round a vertex (below.rs: its
    vertex fix, a smooth chart's): a face's corner (a face by the vertex alone is no neighbour of the walk, which only
    crosses sides), or past 2^CORNER_BITS cells across a face, near one"""
    top, N = world.topology, world.N
    if top.chart.flat_cells:
        return False
    # (int / int, correctly rounded: for an N past a float's range too)
    inv_n = 1 / N
    (Ub, Vb), d = below.base, [float(x) for x in below.d]
    fu, fv = Ub / N + d[0] * inv_n, Vb / N + d[1] * inv_n
    ru, rv = (0 if fu < 0.5 else 1), (0 if fv < 0.5 else 1)
    if int(top._sides[below.face]) == 3 and ru == rv == 1:
        return False
    on = all(base + round(x) == r * N and abs(x - round(x)) < 1e-6 for base, x, r in zip(below.base, d, (ru, rv)))
    return on or (N.bit_length() > CORNER_BITS and abs(fu - ru) + abs(fv - rv) < 1e-2)


if __name__ == "__main__":
    sys.exit(main())
