"""Recorded floor builds' levels (tools/probes/record_builds.py: surface_substitution.built_level's), their corners and
edges near their builds' centers (parts_substitution.lattice_near(): what a substitution map's 3D frames stand on)
found by the core alone (core_near(): on a smooth chart too, with a core that has LEVEL_SMOOTH) and the way a smooth
chart's were found before it (core_given(): the copies' places and normals worked out by the Python, the rest by the
core), the two answers held against each other. On a flat chart both ways are the core's alone.

    <Blender's python> -I tools/checks/lattice_near.py --core <folder> <folder of recordings> [...]

--core: where an eternal_return_core wheel is unpacked.

Each level is re-rooted as a frames build re-roots it, then its corners found within REACHES of its tiles of its
build's center. The corners must be the same ones (their faces, ring points, home faces), with the same edges and
neighbors, in the same order, and the roots placed on the way the same; places to PLACES of the level's tile, normals
to NORMALS, slopes to SLOPES. Not to the last bit: a corner's ideal point (its ring point times the basis) is summed in
another order by numpy, and on a smooth chart's irregular face deep down a place is its face's points' difference
over the level's step, which carries a last bit of the points to some 1e-8 of a tile (2,700 of a level's 4,200
corners on the monkey's face 9, 29 levels down); and a slope, near a flat corner, carries a normal's last bit
to 1e-8. The frames' vertices are float32 from the level's middle corner, some 6e-8 of a place ten tiles out. PASS or
FAIL at the end, with which charts were met and what each way costs.
"""

import copy
import importlib
import os
import pickle
import sys
import time
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
REACHES = (13.0, 34.0)
PLACES, NORMALS, SLOPES = 1e-7, 1e-9, 1e-6


class _Without:
    """The core's module as the way before it saw it: without LEVEL_SMOOTH"""

    def __init__(self, native):
        self._native = native

    def __getattr__(self, name):
        if name == "LEVEL_SMOOTH":
            raise AttributeError(name)
        return getattr(self._native, name)


def near_apart(here, there, tile):
    """How two Nears differ (None: the same)"""
    for name in ("copy_face", "copy_rel", "home", "edges", "neighbors"):
        a, b = getattr(here, name), getattr(there, name)
        if a.shape != b.shape or not np.array_equal(a, b):
            return f"{name} differ ({len(here.places)} corners against {len(there.places)})"
    if not np.all(np.abs(here.places - there.places) <= PLACES * tile):
        return f"places up to {float(np.abs(here.places - there.places).max()):.3g} apart (tile {tile:.3g})"
    for name, most in (("normals", NORMALS), ("slopes", SLOPES)):
        a, b = getattr(here, name), getattr(there, name)
        if not np.all((np.abs(a - b) <= most) | (np.isnan(a) & np.isnan(b))):
            return f"{name} up to {float(np.nanmax(np.abs(a - b))):.3g} apart"
    return None


def roots_apart(here, there, tile):
    if sorted(here.roots) != sorted(there.roots):
        return f"roots of faces {sorted(here.roots)} against {sorted(there.roots)}"
    for f, a in here.roots.items():
        b = there.roots[f]
        if (a[1] is None) != (b[1] is None):
            return f"face {f}'s root placed {a[1] is not None} against {b[1] is not None}"
        if a[1] is not None and not np.all(np.abs(np.asarray(a[1]) - np.asarray(b[1])) <= 1e-9 * tile):
            return f"face {f}'s root place {a[1]} against {b[1]}"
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
    ps = importlib.import_module(PACKAGE + ".parts_substitution")
    background.enabled = False
    native = ss._native
    print(f"core {getattr(native, '__version__', None)}, smooth charts {getattr(native, 'LEVEL_SMOOTH', False)}")
    seconds = {"before": 0.0, "core": 0.0}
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
            center = np.asarray(arguments[6], dtype=float)
            chart = world.topology.chart_name
            level.reroot(ps.REROOT)
            for reach in REACHES:
                answers = {}
                for way, module in (("before", _Without(native)), ("core", native)):
                    ss._native = module
                    try:
                        for _round in range(2):
                            own = copy.deepcopy(level)
                            start = time.perf_counter()
                            near = ps.lattice_near(world, faces, own, center, reach)
                            took = time.perf_counter() - start
                    finally:
                        ss._native = native
                    seconds[way] += took
                    answers[way] = (near, own)
                levels += 1
                charts[chart] = charts.get(chart, 0) + 1
                (a, own_a), (b, own_b) = answers["before"], answers["core"]
                why = near_apart(a, b, abs(level.scale)) or roots_apart(own_a, own_b, abs(level.scale))
                if why is not None:
                    different += 1
                    print(f"DIFFERENT {os.path.basename(folder)}/{name} (level {level.d}, n {world.n}, {chart}, reach "
                          f"{reach:g}): {why}")
    print(f"{'PASS' if levels and not different else 'FAIL'} ({levels} levels' corners found, {different} different; "
          f"charts {charts}; the way before {1e3 * seconds['before']:.0f} ms, the core alone {1e3 * seconds['core']:.0f} "
          f"ms)")
    sys.exit(0 if levels and not different else 1)


main()
