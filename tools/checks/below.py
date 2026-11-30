"""The point below (surface.Below) by the core (Rust: surface_below) against the add-on's own walk, on recorded maps'
worlds (tools/probes/record_builds.py: every recorded build that was sent its world and its point below): the drone's
own point, points round it a tenth of its height to a hundred heights away, points far enough to start from the
search of every face, and walks from a start (the drone's base).

    <Blender's python> -I tools/checks/below.py --core <folder> [--tolerance <t>] <recordings folder> ...

--core: where an eternal_return_core wheel with surface_below is unpacked. The face and the base must be the same; the
offset in steps, the base's offset, the foot and the normal within tolerance (1e-9) of their size, and the height
too. Also how long each way took. PASS or FAIL at the end.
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
    native = surface._native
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
        seconds, count, bad = [0.0, 0.0], 0, 0
        for world, points in cases:
            for p, start in points:
                found = []
                for k, core in enumerate((native, None)):
                    surface._native = core
                    try:
                        # (Timed the second time: the first grows the chart's trees and caches for both)
                        for timed in (False, True):
                            start_time = time.perf_counter()
                            try:
                                answer = surface.Below(world, p, start)
                            except Exception as error:
                                answer = repr(error)
                            if timed:
                                seconds[k] += time.perf_counter() - start_time
                                found.append(answer)
                    finally:
                        surface._native = native
                count += 1
                a, b = found
                problems = []
                if isinstance(a, str) or isinstance(b, str):
                    if not (isinstance(a, str) and isinstance(b, str)):
                        problems.append(f"{a if isinstance(a, str) else 'found'} against {b if isinstance(b, str) else 'found'}")
                else:
                    if a.face != b.face or tuple(a.base) != tuple(b.base):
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
        print(f"{os.path.basename(folder.rstrip('/'))}: {count - bad} of {count} the same | core {1e3 * seconds[0]:.1f} ms, "
              f"Python {1e3 * seconds[1]:.1f} ms")
    print("PASS" if not failed else f"FAIL ({failed} different)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
