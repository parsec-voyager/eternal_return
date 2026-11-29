"""Recorded giant-levels builds of the 3D parts (tools/probes/record_builds.py: the levels_pieces builds of the
square and triangle maps, surface.py, and of the Penrose and Darb-i Imam maps, parts_substitution.py) run with their
pieces worked out by the core (parts.core_faces(): Rust) and by the Python alone, the two answers held against each
other.

    <Blender's python> -I tools/checks/giant_pieces.py --core <folder> <folder of recordings> [...]

--core: where an eternal_return_core wheel with giant_pieces is unpacked.

The faces are compared as sets (polygon_sets.py: each its corner count, its level and color, and its corners), the
furthest any corner is apart given as a share of its build's window. Also what each way costs (each build twice over,
the second time counted). PASS or FAIL at the end.
"""

import importlib
import inspect
import os
import pickle
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polygon_sets import polygons

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
# Corners may be this share of their build's window apart
APART = 1e-9


def windowed(function, arguments):
    """A recorded build's call with each level's window (windows: level -> map units), as builds are asked for now;
    those recorded before had one window for every level"""
    names = list(inspect.signature(function).parameters)
    arguments = list(arguments)
    at = names.index("windows")
    if not isinstance(arguments[at], dict):
        given = dict(zip(names, arguments))
        levels = given["levels"] if "levels" in given else [d for d, *_rest in given["level_tiles"]]
        arguments[at] = {level: float(arguments[at]) for level in levels}
    return function, arguments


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
    parts = importlib.import_module(PACKAGE + ".parts")
    background.enabled = False
    native = parts.Shape.native
    kinds = {}

    def faces(found, window):
        """A build's faces as polygon_sets.polygons(), the window 1 across: each one's code its level and color's"""
        if not found:
            return []
        codes = np.concatenate([[kinds.setdefault((piece.level, tuple(np.round(color, 6))), len(kinds))
                                 for color in piece.colors.tolist()] for piece in found])
        return polygons(np.concatenate([piece.corners for piece in found]) / window,
                        np.concatenate([piece.sizes for piece in found]), codes)

    seconds = {"python": 0.0, "core": 0.0}
    builds = compared = different = 0
    worst = 0.0
    with_core = False
    for folder in args:
        background._shared.clear()
        background._shared_key.clear()
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)
        for name in sorted(os.listdir(folder)):
            if "levels_pieces" not in name:
                continue
            with open(os.path.join(folder, name), "rb") as f:
                call = pickle.load(f)["call"]
            answers = {}
            for way, handle in (("python", lambda shape: None), ("core", native)):
                parts.Shape.native = handle
                for _round in range(2):
                    function, arguments = windowed(*background.loads(call))
                    start = time.perf_counter()
                    answers[way] = function(*arguments)[0]
                    took = time.perf_counter() - start
                seconds[way] += took
            given = dict(zip(inspect.signature(function).parameters, arguments))
            with_core |= given["shape"].native() is not None
            builds += 1
            window = max(given["windows"].values(), default=1.0)
            a, b = faces(answers["python"], window), faces(answers["core"], window)
            same = len(a) == len(b) and all(x[:2] == y[:2] and x[2].shape == y[2].shape for x, y in zip(a, b))
            apart = max((float(np.abs(x[2] - y[2]).max()) for x, y in zip(a, b) if x[0]), default=0.0) if same else np.inf
            if not same or apart > APART:
                different += 1
                print(f"DIFFERENT {os.path.basename(folder)}/{name}: {len(a)} faces against {len(b)}, the furthest "
                      f"corner {apart:.2g} of the window apart")
            else:
                worst = max(worst, apart)
                compared += len(a)
    if not with_core:
        print("the core worked nothing out: no core given (--core), or one without giant_pieces")
    passed = builds and not different and with_core
    print(f"{'PASS' if passed else 'FAIL'} ({builds} builds, {compared} faces the same, the furthest corner "
          f"{worst:.2g} of its build's window apart; the Python alone {1e3 * seconds['python']:.0f} ms, with the core "
          f"{1e3 * seconds['core']:.0f} ms)")
    sys.exit(0 if passed else 1)


main()
