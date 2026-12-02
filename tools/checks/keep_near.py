"""Recorded floor builds' levels (tools/probes/record_builds.py: surface_substitution.built_level's) kept near their
builds' centers by the core (surface_substitution.Level.keep_near(): Rust, on a smooth chart too) and by the Python
alone (as on a chart the core has no handle on), the two answers held against each other.

    <Blender's python> -I tools/checks/keep_near.py --core <folder> <folder of recordings> [...]

--core: where an eternal_return_core wheel is unpacked.

Each level is kept for its build's reach round its center, and for a tenth of that, as SS.tiles() keeps a level for
a window (deep down, with the point below as each face near it sees it: SS.Centers). The tiles kept must be the same
ones in the same order, and the window and the roots placed the same: the window to 1e-12 of itself, a root's place
to 1e-9 of the level's tile (map units: its scale), its (u, v) to 1e-12. Also which charts were met and what each way
costs. PASS or FAIL at the end.
"""

import contextlib
import copy
import importlib
import math
import os
import pickle
import sys
import time
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
WINDOW_SHARES = (1.0, 0.1)


class _PythonOnly:
    """Level.keep_near() by the Python alone, as on a chart the core has no handle on: the faces' and the chart's
    core() answer None while it lasts"""

    def __init__(self, faces, chart):
        self.faces, self.chart = faces, chart

    def __enter__(self):
        self.faces.core = lambda *args, **kwargs: None
        if hasattr(self.chart, "core"):
            self.chart.core = lambda *args, **kwargs: None

    def __exit__(self, *_exc):
        for obj in (self.faces, self.chart):
            obj.__dict__.pop("core", None)


def kept_apart(here, there):
    """How the two kept levels differ (None: the same)"""
    for name in ("face", "kind", "rot", "mirror", "coef"):
        if not np.array_equal(getattr(here, name), getattr(there, name)):
            return f"{name} differ ({len(here.face)} tiles kept against {len(there.face)})"
    if not (here.window == there.window or abs(here.window - there.window) <= 1e-12 * abs(here.window)):
        return f"window {here.window!r} against {there.window!r}"
    if sorted(here.roots) != sorted(there.roots):
        return f"roots of faces {sorted(here.roots)} against {sorted(there.roots)}"
    tile = abs(here.scale)
    for f, a in here.roots.items():
        b = there.roots[f]
        if tuple(a[0]) != tuple(b[0]):
            return f"face {f}'s root {a[0]} against {b[0]}"
        if (a[1] is None) != (b[1] is None):
            return f"face {f}'s root placed {a[1] is not None} against {b[1] is not None}"
        if a[1] is not None:
            if not np.all(np.abs(np.asarray(a[1]) - np.asarray(b[1])) <= 1e-9 * tile):
                return f"face {f}'s root place {a[1]} against {b[1]}"
            if abs(float(a[2]) - float(b[2])) > 1e-12 or abs(float(a[3]) - float(b[3])) > 1e-12:
                return f"face {f}'s root (u, v) {a[2:]} against {b[2:]}"
    return None


def main():
    args = sys.argv[1:]
    if "--core" in args:
        at = args.index("--core")
        sys.path.insert(0, args[at + 1])
        del args[at:at + 2]
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    background = importlib.import_module(PACKAGE + ".background")
    ss = importlib.import_module(PACKAGE + ".surface_substitution")
    surface = importlib.import_module(PACKAGE + ".surface")
    background.enabled = False
    native = ss._native
    print(f"core {getattr(native, '__version__', None)}")
    seconds = {"python": 0.0, "core": 0.0}
    levels = different = 0
    charts = {}
    for folder in args:
        background._shared.clear()
        background._shared_key.clear()
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)
        for name in sorted(os.listdir(folder)):
            if "built_level" not in name:
                continue
            with open(os.path.join(folder, name), "rb") as f:
                call = pickle.load(f)["call"]
            _function, arguments = background.loads(call)
            world, faces, level = arguments[0], arguments[1], arguments[2]
            center, reach, below = np.asarray(arguments[6], dtype=float), float(arguments[7]), arguments[11]
            chart = world.topology.chart_name
            for share in WINDOW_SHARES:
                window = (reach if math.isfinite(reach) else level.window) * share
                centers = (ss.Centers(world, faces, below, center, window * ss.SLACK * 2.0)
                           if world.n >= ss.FLOAT_N else None)
                answers = {}
                for way in ("python", "core"):
                    with _PythonOnly(faces, world.topology.chart) if way == "python" else contextlib.nullcontext():
                        for _round in range(2):
                            kept = copy.deepcopy(level)
                            start = time.perf_counter()
                            kept.keep_near(world, faces, centers, window, center)
                            took = time.perf_counter() - start
                    seconds[way] += took
                    answers[way] = kept
                levels += 1
                charts[chart] = charts.get(chart, 0) + 1
                why = kept_apart(answers["python"], answers["core"])
                if why is not None:
                    different += 1
                    print(f"DIFFERENT {os.path.basename(folder)}/{name} (level {level.d}, n {world.n}, {chart}, window "
                          f"{share:g} of the reach): {why}")
    print(f"{'PASS' if levels and not different else 'FAIL'} ({levels} levels kept, {different} different; charts "
          f"{charts}; the Python alone {1e3 * seconds['python']:.0f} ms, the core {1e3 * seconds['core']:.0f} ms)")
    sys.exit(0 if levels and not different else 1)


main()
