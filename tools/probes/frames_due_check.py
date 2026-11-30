"""Flight harness probe (tools/flight_sim.py --probe): the 3D frames' builds due in a tick decided by the core
(frames_due, Rust: frames.rs) against the add-on's own parts.rated_builds(), every time it's asked: the same builds,
in the same order, with the same priority, radius, lead and point to build round, to the bit. Printed at the end
(DUE line): how many asks and builds, how many asks differed, the first few differences.

DUE_VECTORS: a JSON file every DUE_EVERY-th ask that agreed is written to (with at least two builds due): the core's
vectors/engine/frames.json is these, from flights on every kind of map with frames. Numbers as their 64 bits."""

import importlib
import json
import os
import struct

TOTAL = {"asks": 0, "differ": 0, "builds": 0}
SHOWN = []
VECTORS = os.environ.get("DUE_VECTORS")
EVERY = int(os.environ.get("DUE_EVERY", "25"))
CASES = []
# Each part's kind: F a float, I a whole number, B true or false, V a point, O a float or None, P a point or None
TICK, TUNABLES, BUILT = "FVVVFFFIFFFIBFFF", "FFFFFI", "IIFVVFVF"


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def encoded(kinds, values):
    """values with each number as its kind says: floats as their 64 bits"""
    one = {"F": bits, "I": int, "B": bool, "V": lambda p: [bits(x) for x in p],
           "O": lambda x: None if x is None else bits(x), "P": lambda p: None if p is None else [bits(x) for x in p]}
    return [one[kind](value) for kind, value in zip(kinds, values, strict=True)]


def setup(m):
    package = m.__name__.rpartition(".")[0]
    parts = importlib.import_module(package + ".parts")
    native = getattr(parts.tiling._native, "frames_due", None)
    if native is None:
        print("DUE no core with frames_due", flush=True)
        return
    real = parts.rated_builds

    def rated_builds(*args):
        python = real(*args)
        given = parts.given_due(*args)
        core = native(*given)
        mine = [(float(p), int(level), float(radius), float(led), None if at is None else tuple(float(c) for c in at))
                for p, level, _obj, radius, led, at in python]
        theirs = [(p, level, radius, led, at) for p, level, radius, led, at in core]
        TOTAL["asks"] += 1
        TOTAL["builds"] += len(mine)
        if mine != theirs:
            TOTAL["differ"] += 1
            if len(SHOWN) < 8:
                k = next((k for k, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs)))
                SHOWN.append(f"ask {TOTAL['asks']}: [{k}] of {len(mine)} | {len(theirs)}: python "
                             f"{mine[k] if k < len(mine) else None} | core {theirs[k] if k < len(theirs) else None}")
        elif VECTORS and TOTAL["asks"] % EVERY == 0 and len(mine) >= 2:
            tick, tunables, levels = given
            CASES.append({
                "tick": encoded(TICK, tick), "tunables": encoded(TUNABLES, tunables),
                "levels": [[level, bits(size), None if early is None else bits(early), bits(reach),
                            None if built is None else encoded(BUILT, built)]
                           for level, size, early, reach, built in levels],
                "due": [[bits(p), level, bits(radius), bits(led), None if at is None else [bits(c) for c in at]]
                        for p, level, radius, led, at in mine]})
        return python
    parts.rated_builds = rated_builds


def report(out):
    print(f"DUE {TOTAL['asks']} asks, {TOTAL['builds']} builds due, {TOTAL['differ']} asks different", flush=True)
    for line in SHOWN:
        print("DUE " + line, flush=True)
    if VECTORS:
        with open(VECTORS, "w") as file:
            json.dump({"cases": CASES}, file)
        print(f"DUE {len(CASES)} asks written to {VECTORS}", flush=True)
