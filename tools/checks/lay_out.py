"""The 3D frames' pieces laid out on a lattice (parts.LaidOut.lay_out()) by the core (Rust: lay_out_pieces) against the
add-on's own numpy, from the same lattice: on recorded maps' instanced frames builds (tools/probes/record_builds.py's
surface.built_mesh_pieces, a mesh's) and recorded calls (tools/probes/record_calls.py's
parts_substitution.built_pieces, a substitution map's), each run both ways.

    <Blender's python> -I tools/checks/lay_out.py --core <folder> [--tolerance <t>] <recordings folder> ...

--core: where an eternal_return_core wheel with lay_out_pieces is unpacked. Every laid-out array (places, ups, sizes,
frames, kinds, tops, the points distances are measured from, the edges' scales, the middle's frame) must be within
tolerance (1e-12) of the biggest of its array, kinds and rows exactly. Also how long each way took. PASS or FAIL at the
end.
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
TOLERANCE = 1e-12
ARRAYS = ("places", "ups", "sizes", "frames", "kinds", "tops", "distance_points", "edge_scales", "inner_rows",
          "edge_rows")


def laid_out_of(answer):
    """The LaidOut in a build's answer: a MeshPieces' (its local's) or a SubstitutionPieces'"""
    for value in (answer if isinstance(answer, tuple) else (answer,)):
        local = getattr(value, "local", value)
        if hasattr(local, "frames") and hasattr(local, "edge_scales"):
            return local
    return None


def compared(a, b):
    found = []
    for name in ARRAYS:
        x, y = np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
        if x.shape != y.shape:
            found.append(f"{name}: {x.shape} against {y.shape}")
            continue
        if x.dtype.kind in "iub":
            if not np.array_equal(x, y):
                found.append(f"{name}: differ")
            continue
        size = max(float(np.abs(y).max(initial=0.0)), 1e-300)
        off = float(np.abs(x - y).max(initial=0.0))
        if not off <= TOLERANCE * size:
            found.append(f"{name}: {off:.3g} apart (of {size:.3g})")
    for k, (x, y) in enumerate(zip(a.center_frame, b.center_frame)):
        if not np.allclose(x, y, rtol=TOLERANCE, atol=0.0):
            found.append(f"center frame [{k}]")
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
    parts = importlib.import_module(PACKAGE + ".parts")
    tiling = importlib.import_module(PACKAGE + ".tiling")
    if getattr(tiling._native, "lay_out_pieces", None) is None:
        print("FAIL (no core with lay_out_pieces: --core)")
        return 1
    native = tiling._native

    class Without:
        """The core less lay_out_pieces: the add-on's own numpy lays the pieces out"""

        def __getattr__(self, name):
            if name == "lay_out_pieces":
                raise AttributeError(name)
            return getattr(native, name)

    failed = 0
    for folder in arguments:
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)
        calls = []
        for name in sorted(os.listdir(folder)):
            if name.endswith(".pickle") and (name.startswith("surface.built_mesh_pieces")
                                             or name.startswith("parts_substitution.built_pieces")):
                with open(os.path.join(folder, name), "rb") as f:
                    record = pickle.load(f)
                if "call" in record:
                    function, args = background.loads(record["call"])
                    calls.append((name, lambda function=function, args=args: function(*args)))
                else:
                    # (A recorded call: its object (for a method) and arguments before, as replay_calls.py takes them)
                    own, args, kwargs = background.loads(record["before"])
                    module_name, _, rest = record["function"].partition(".")
                    target = importlib.import_module(f"{PACKAGE}.{module_name}")
                    path = rest.split(".")
                    for part in path[:-1]:
                        target = getattr(target, part)
                    function = getattr(target, path[-1])
                    method = len(path) > 1
                    calls.append((name, lambda function=function, own=own, args=args, kwargs=kwargs, method=method:
                                  function(own, *args, **kwargs) if method else function(*args, **kwargs)))
        seconds, count, bad = [0.0, 0.0], 0, 0
        for name, work in calls:
            out = []
            for k, core in enumerate((native, Without())):
                tiling._native = core
                try:
                    parts._local.clear()
                    work()
                    parts._local.clear()
                    start = time.perf_counter()
                    out.append(laid_out_of(work()))
                    seconds[k] += time.perf_counter() - start
                finally:
                    tiling._native = native
            if out[0] is None or out[1] is None:
                continue
            count += 1
            found = compared(out[0], out[1])
            if found:
                bad += 1
                failed += 1
                print(f"    DIFFERENT {name}: " + "; ".join(found[:4]))
        print(f"{os.path.basename(folder.rstrip('/'))}: {count - bad} of {count} the same | core {seconds[0]:.3f} s, "
              f"numpy {seconds[1]:.3f} s (the whole builds)")
    print("PASS" if not failed else f"FAIL ({failed} different)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
