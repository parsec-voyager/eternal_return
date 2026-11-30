"""A square or triangle map's cells near a point (surface_cells.tiles()) by the core (Rust: surface_cells) against the
add-on's own walk, on recorded maps' cells floor builds (tools/probes/record_builds.py: every recorded
surface_substitution.built_from_cells call, its level and window as built_from_tiles() asks for them).

    <Blender's python> -I tools/checks/cells.py --core <folder> <recordings folder> ...

--core: where an eternal_return_core wheel with surface_cells is unpacked. The cells (their faces, kinds and offsets,
in order), the faces' roots (in order, with their places) and the window must be exactly the same. Also how long each
way took (each the second time: the first grows the chart's trees and caches for both). PASS or FAIL at the end.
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


def same_level(a, b):
    """What's different between two CellLevels (a list of what, empty if nothing)"""
    problems = []
    for field in ("face", "kind", "coef"):
        x, y = getattr(a, field, None), getattr(b, field, None)
        if x is None or y is None:
            if (x is None) != (y is None):
                problems.append(f"{field} missing on one side")
        elif x.shape != y.shape or not np.array_equal(x, y):
            problems.append(f"{field} {getattr(x, 'shape', None)} against {getattr(y, 'shape', None)}")
    if list(a.roots) != list(b.roots):
        problems.append(f"roots' faces {list(a.roots)[:8]} against {list(b.roots)[:8]}")
    else:
        for f in a.roots:
            ra, rb = a.roots[f], b.roots[f]
            if tuple(ra[0]) != tuple(rb[0]) or ra[2:] != rb[2:]:
                problems.append(f"face {f}'s root {ra[0]} {ra[2:]} against {rb[0]} {rb[2:]}")
            elif not np.array_equal(np.asarray(ra[1]), np.asarray(rb[1])):
                problems.append(f"face {f}'s root place {ra[1]} against {rb[1]}")
    if a.window != b.window:
        problems.append(f"window {a.window} against {b.window}")
    return problems


def main():
    arguments = sys.argv[1:]
    while arguments[:1] == ["--core"]:
        sys.path.insert(0, arguments[1])
        arguments = arguments[2:]
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    background = importlib.import_module(PACKAGE + ".background")
    surface = importlib.import_module(PACKAGE + ".surface")
    SS = importlib.import_module(PACKAGE + ".surface_substitution")
    cells = importlib.import_module(PACKAGE + ".surface_cells")
    if getattr(surface._native, "surface_cells", None) is None:
        print("FAIL (no core with surface_cells: --core)")
        return 1
    core_tiles = cells.core_tiles
    failed = 0
    for folder in arguments:
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)
        seconds, count, bad = [0.0, 0.0], 0, 0
        for name in sorted(os.listdir(folder)):
            if not name.startswith("surface_substitution.built_from_cells_"):
                continue
            with open(os.path.join(folder, name), "rb") as f:
                record = pickle.load(f)
            # built_from_cells(world, faces, d, motifs, coarse, foot, center, reach, ...): built_from_tiles()' window
            world, faces, d, _motifs, coarse, _foot, center, reach = background.loads(record["call"])[1][:8]
            window = reach * (SS.BOX_CORNER if coarse else 1.0)
            found = []
            for k, walk in enumerate((core_tiles, lambda *_: False)):
                cells.core_tiles = walk
                try:
                    for timed in (False, True):
                        start = time.perf_counter()
                        level = cells.tiles(world, faces, d, center, window)
                        if timed:
                            seconds[k] += time.perf_counter() - start
                            found.append(level)
                finally:
                    cells.core_tiles = core_tiles
            count += 1
            problems = same_level(*found)
            if problems:
                bad += 1
                failed += 1
                if bad <= 6:
                    print(f"    DIFFERENT {name} (level {d}, window {window:.4g}): " + "; ".join(problems[:3]))
        print(f"{os.path.basename(folder.rstrip('/'))}: {count - bad} of {count} the same | core {1e3 * seconds[0]:.1f} ms, "
              f"Python {1e3 * seconds[1]:.1f} ms")
    print("PASS" if not failed else f"FAIL ({failed} different)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
