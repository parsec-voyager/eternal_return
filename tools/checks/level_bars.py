"""Recorded floor builds (tools/probes/record_builds.py) run with their levels' bars drawn by the core
(surface_substitution.core_bars(): Rust) and by the Python alone, the two answers held against each other.

    <Blender's python> -I tools/checks/level_bars.py --core <folder> <folder of recordings> [...]

--core: where an eternal_return_core wheel with level_bars is unpacked (0.7.0 on).

The core's polygons come in another order than the Python's, so they're compared as sets (each polygon its corner
count, color code and corners, sorted by count, code and middle), without the corners that add nothing to one
(outline()); the furthest any corner is apart is given as a share of its build's reach, with the records' cover,
split height and the height the level holds down to. Also what each way costs (each build twice over, the second
time counted) and how many tiles the core left to the Python. PASS or FAIL at the end.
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
# Corners may be this share of their build's reach apart (they're float32 from the build's middle)
APART = 1e-6
# A corner adds nothing to its polygon when it's this near the line between its neighbors (outline(): the cross
# product of the two sides there, as a share of the polygon's size squared)
STRAIGHT = 1e-9


def outline(corners):
    """A polygon's corners without those that add nothing to it (one given twice, one on the line between its
    neighbors), from the first of them in the corners' own order (x, then y, then z): where a cut falls on a
    corner, which piece gets a corner there is the last bit's, and the Python and the core cut it either way"""
    corners = [c for c in corners]
    size = max(float(np.abs(np.asarray(corners)).max()), 1e-300) if corners else 1.0
    changed = True
    while changed and len(corners) > 3:
        changed = False
        for k in range(len(corners)):
            before, here, after = corners[k - 1], corners[k], corners[(k + 1) % len(corners)]
            if np.linalg.norm(np.cross(here - before, after - here)) <= STRAIGHT * size * size:
                del corners[k]
                changed = True
                break
    first = min(range(len(corners)), key=lambda k: tuple(np.round(corners[k] / size, 9))) if corners else 0
    return np.array(corners[first:] + corners[:first]).reshape(-1, 3)


def polygons(corners, sizes, codes):
    """A build's polygons in an order of their own: (corner count, code, corners), by count, code and middle, each
    as its outline()"""
    corners = np.asarray(corners, dtype=float)
    codes = np.asarray(codes)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    found = [outline(corners[a:a + n]) for a, n in zip(starts, sizes)]
    if not found:
        return []
    middles = np.array([own.mean(axis=0) if len(own) else np.zeros(3) for own in found]).reshape(-1, 3)
    counts = np.array([len(own) for own in found])
    order = np.lexsort((np.round(middles[:, 2], 6), np.round(middles[:, 1], 6), np.round(middles[:, 0], 6), codes,
                        counts))
    return [(int(counts[i]), int(codes[i]), found[i]) for i in order]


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
    background.enabled = False
    native = ss.core_bars
    used = {"asked": 0, "drew": 0, "left": 0}

    def counted(*arguments):
        found = native(*arguments)
        used["asked"] += 1
        if found is not None:
            used["drew"] += 1
            used["left"] += len(found[-1])
        return found

    seconds = {"python": 0.0, "core": 0.0}
    builds = compared = different = 0
    worst = 0.0
    for folder in args:
        background._shared.clear()
        background._shared_key.clear()
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)
        for name in sorted(os.listdir(folder)):
            if "built_level" not in name and "built_from_cells" not in name:
                continue
            with open(os.path.join(folder, name), "rb") as f:
                call = pickle.load(f)["call"]
            answers = {}
            for way, hook in (("python", lambda *arguments: None), ("core", counted)):
                ss.core_bars = hook
                for _round in range(2):
                    function, arguments = background.loads(call)
                    start = time.perf_counter()
                    answers[way] = function(*arguments)
                    took = time.perf_counter() - start
                seconds[way] += took
            builds += 1
            (here, record, _level), (there, other, _other) = answers["python"], answers["core"]
            reach = float(arguments[7]) if np.isfinite(arguments[7]) else 1.0
            a, b = polygons(here, record.sizes, record.edges), polygons(there, other.sizes, other.edges)
            same = len(a) == len(b) and all(x[:2] == y[:2] for x, y in zip(a, b))
            apart = (max((float(np.abs(x[2] - y[2]).max()) for x, y in zip(a, b) if x[0]), default=0.0) / reach
                     if same else float("inf"))
            fields = [k for k in ("cover", "coarse", "empty", "split_height")
                      if getattr(record, k) != getattr(other, k)]
            holds = ((record.holds is None) != (other.holds is None)
                     or (record.holds is not None and abs(record.holds - other.holds) > 1e-6 * abs(record.holds)))
            if not same or apart > APART or fields or holds:
                different += 1
                print(f"DIFFERENT {os.path.basename(folder)}/{name}: {len(a)} polygons against {len(b)}, the "
                      f"furthest corner {apart:.2g} of the reach apart, records' {fields or 'fields the same'}, holds "
                      f"{record.holds} against {other.holds}")
            else:
                worst = max(worst, apart)
                compared += len(a)
    if used["asked"] and not used["drew"]:
        print("the core drew nothing: no core given (--core), or one without level_bars")
    print(f"{'PASS' if builds and not different else 'FAIL'} ({builds} builds, {compared} polygons the same, the "
          f"furthest corner {worst:.2g} of its build's reach apart; the core drew {used['drew']} of {used['asked']} "
          f"levels asked and left {used['left']} tiles; the Python alone {1e3 * seconds['python']:.0f} ms, with the "
          f"core {1e3 * seconds['core']:.0f} ms)")
    sys.exit(0 if builds and not different else 1)


main()
