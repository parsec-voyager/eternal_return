"""Recorded floor builds (tools/probes/record_builds.py) run with a level's whole tiles drawn by the core
(surface_substitution.core_plain_bars(): Rust) and by the Python alone, the two answers held against each other.

    <Blender's python> -I tools/checks/plain_bars.py --core <folder> <folder of recordings> [...]

--core: where an eternal_return_core wheel with level_plain_bars is unpacked.

The core draws its tiles first and the Python the rest after, so the polygons come in another order than the
Python's alone: they're compared as sets (each polygon its corner count, color code and corners, sorted by count,
code and middle), the furthest any corner is apart given as a share of its build's reach, with the records' cover,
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


def polygons(corners, sizes, codes):
    """A build's polygons in an order of their own: (corner count, code, corners), by count, code and middle"""
    corners = np.asarray(corners, dtype=float)
    codes = np.asarray(codes)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    middles = np.array([corners[a:a + n].mean(axis=0) if n else np.zeros(3)
                        for a, n in zip(starts, sizes)]).reshape(-1, 3)
    if not len(sizes):
        return []
    order = np.lexsort((np.round(middles[:, 2], 6), np.round(middles[:, 1], 6), np.round(middles[:, 0], 6), codes,
                        sizes))
    return [(int(sizes[i]), int(codes[i]), corners[starts[i]:starts[i] + sizes[i]]) for i in order]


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
    native = ss.core_plain_bars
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
                ss.core_plain_bars = hook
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
        print("the core drew nothing: no core given (--core), or one without level_plain_bars")
    print(f"{'PASS' if builds and not different else 'FAIL'} ({builds} builds, {compared} polygons the same, the "
          f"furthest corner {worst:.2g} of its build's reach apart; the core drew {used['drew']} of {used['asked']} "
          f"levels asked and left {used['left']} tiles; the Python alone {1e3 * seconds['python']:.0f} ms, with the "
          f"core {1e3 * seconds['core']:.0f} ms)")
    sys.exit(0 if builds and not different else 1)


main()
