"""flight_sim probe: the giant tint's walk (surface_substitution.giant_tint()) against a plain walk (TINT lines).
After every walk that went down from the top (a lapse, a climb, a loop or the first), the same walk asked level by
level with giant_answer() on a copy of the answers must give the same color, level and window, to the bit; and every
walk's kept levels (Walked) must be the answers the map keeps, finest first, placed as placed_at() places them, the
last marked if it's the color's. Fly it frame-stepped (it asks every level again after each walk down) on Penrose
maps: the endless plane (dive, glide), the tiled monkey, the sphere. "different 0, kept wrong 0" is the pass."""

import functools
import math
import sys
import threading

import numpy as np

MAIN = threading.main_thread()
COUNT = {"same": 0, "deeper": 0, "down": 0, "different": 0, "kept": 0, "kept wrong": 0}
SHOWN = []


def setup(m):
    package = m.__name__.rpartition(".")[0]
    ss = sys.modules[package + ".surface_substitution"]
    real = ss.giant_tint

    def plain(obj, world, faces, below, st, top, foot, sight):
        centers = [None]
        room = math.inf
        color = source = None
        for d in range(top - 1, -1, -1):
            found, left = ss.giant_answer(obj, world, faces, below, st, d, foot, sight, centers)
            room = min(room, left)
            if found is not None:
                color, source = found, d
                break
        if not math.isfinite(room):
            room = 0.0
        return color, source, sight + max(room, 0.0)

    def kept_right(world, text, st, walked):
        for i, answer in enumerate(walked.answers):
            here = st.giant.get(walked.first - i)
            if here is None or here[1] is not answer:
                return f"level {walked.first - i}: not the map's answer"
            place, reach = ss.placed_at(world, text, answer)
            if tuple(walked.places[i].tolist()) != tuple(place) or float(walked.reaches[i]) != reach:
                return f"level {walked.first - i}: placed {walked.places[i].tolist()} {walked.reaches[i]!r}, not {place} {reach!r}"
            if float(walked.windows[i]) != answer.window or walked.centers[i].tolist() != list(answer.center):
                return f"level {walked.first - i}: center or window not its answer's"
        last = st.giant[walked.first - len(walked.answers) + 1][0] is not None
        if last != walked.found_last:
            return f"last level found {last}, marked {walked.found_last}"
        return None

    @functools.wraps(real)
    def giant_tint(obj, world, faces, below, st, top, foot, sight):
        if threading.current_thread() is not MAIN or world.n < ss.FLOAT_N or top <= 0:
            return real(obj, world, faces, below, st, top, foot, sight)
        text = world.text()
        walk = st.giant_walk
        down = walk is None or not ss.covers(world, text, walk[3], foot, sight) or walk[0] > top
        if not down:
            COUNT["same" if walk[0] == top else "deeper"] += 1
        color = real(obj, world, faces, below, st, top, foot, sight)
        new = st.giant_walk
        if new is None or new is walk:
            return color
        if down:
            COUNT["down"] += 1
            saved = st.giant
            st.giant = dict(saved)
            try:
                want = plain(obj, world, faces, below, st, top, foot, sight)
            finally:
                st.giant, st.giant_walk = saved, new
            got = (new[1], new[2], new[3].window)
            colors_same = (got[0] is None and want[0] is None) or (
                got[0] is not None and want[0] is not None and np.array_equal(np.asarray(got[0]), np.asarray(want[0])))
            if not (colors_same and got[1] == want[1] and got[2] == want[2]):
                COUNT["different"] += 1
                if len(SHOWN) < 8:
                    SHOWN.append(f"top {top}: got {got!r}, plain {want!r}")
        COUNT["kept"] += 1
        wrong = kept_right(world, text, st, new[4])
        if wrong is not None:
            COUNT["kept wrong"] += 1
            if len(SHOWN) < 8:
                SHOWN.append(f"top {top}: kept {wrong}")
        return color
    ss.giant_tint = giant_tint


def frame(t, number, m, scene):
    pass


def report(out):
    print("TINT " + ", ".join(f"{k} {v}" for k, v in COUNT.items()))
    for line in SHOWN:
        print("TINT " + line)
    sys.stdout.flush()
