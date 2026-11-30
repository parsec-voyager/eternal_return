"""Flight harness probe (tools/flight_sim.py --probe): the view's reach (parts.aim(): which of a frames level's pieces
are shown) by the core (view_shown) against the add-on's numpy, in flight: each time aim() works it out, the numpy
works it out again from the same level and view, and the pieces they differ on are counted. Printed at the end (VIEW
line): how many times, how many pieces in all, how many differed (a piece right at the view's edge may go either way
by a float's last bit), and each way's time.

Fly with a core that has view_shown (PYTHONPATH and --python-use-system-env, or the installed one)."""

import importlib
import time

import numpy as np

TOTAL = {"times": 0, "pieces": 0, "differ": 0, "core": 0.0, "numpy": 0.0}


def setup(m):
    package = m.__name__.rpartition(".")[0]
    parts = importlib.import_module(package + ".parts")
    tiling = importlib.import_module(package + ".tiling")
    native = getattr(tiling._native, "view_shown", None)
    if native is None:
        print("VIEW no core with view_shown", flush=True)
        return
    inner_where = np.where

    def numpy_steps(built, camera, window, view):
        up = built.center_up
        height = float((camera - built.center_point) @ up)
        along = built.distance_points - (camera - height * up)
        along -= np.outer(along @ up, up)
        near = np.einsum("ij,ij->i", along, along) <= (view.build * built.cell) ** 2
        return inner_where(near | view.sees(built.distance_points, camera, window), parts.FADE_STEPS, 0).astype(np.int16)

    real = parts.aim

    def aim(level_obj, built, camera, window, view):
        before = built.aimed
        start = time.perf_counter()
        out = real(level_obj, built, camera, window, view)
        took = time.perf_counter() - start
        if built.aimed is not before and built.written is not None:
            start = time.perf_counter()
            expected = numpy_steps(built, camera, window, view)
            TOTAL["numpy"] += time.perf_counter() - start
            TOTAL["core"] += took
            TOTAL["times"] += 1
            TOTAL["pieces"] += len(expected)
            TOTAL["differ"] += int(np.count_nonzero(expected != built.written))
        return out
    parts.aim = aim


def report(out):
    print(f"VIEW {TOTAL['times']} times, {TOTAL['pieces']} pieces, {TOTAL['differ']} differ | aim() with the core "
          f"{1e3 * TOTAL['core']:.0f} ms, the numpy alone {1e3 * TOTAL['numpy']:.0f} ms", flush=True)
