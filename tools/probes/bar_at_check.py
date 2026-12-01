"""Flight harness probe (tools/flight_sim.py --probe): which of a giant level's bars the drone is in, decided by the
core (bar_at, Rust: inside.rs) against the add-on's own surface_substitution.bar_at(), every time it's asked: the same
answer (outline strip, bar or none) and the same clearance, to the bit. Printed at the end (BAR line): how many asks,
how many differed, the first few differences.

BAR_VECTORS: a JSON file asks that agreed are written to (every BAR_EVERY-th, up to BAR_MOST in a bar and as many in
none, with no more than BAR_TILES tiles on the point's face): the core's vectors/engine/inside.json is these, from
flights on the Penrose maps. Only the tiles on the point's face are kept (the core looks at no others). Numbers as
their 64 bits."""

import importlib
import json
import os
import struct

import numpy as np

TOTAL = {"asks": 0, "differ": 0, "found": 0}
SHOWN = []
VECTORS = os.environ.get("BAR_VECTORS")
MOST = int(os.environ.get("BAR_MOST", "20"))
EVERY = int(os.environ.get("BAR_EVERY", "5"))
TILES = int(os.environ.get("BAR_TILES", "3000"))
CASES = []


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def setup(m):
    package = m.__name__.rpartition(".")[0]
    ss = importlib.import_module(package + ".surface_substitution")
    native = getattr(ss._native, "bar_at", None)
    if native is None:
        print("BAR no core with bar_at", flush=True)
        return
    real = ss.bar_at

    def bar_at(level, rule, motif, f, here, per, clearance):
        here = np.asarray(here, dtype=float)
        python = real(level, rule, motif, f, here, per, clearance)
        given = ss.bar_given(level, rule, motif, f, here, per, clearance)
        core = native(*given)
        TOTAL["asks"] += 1
        TOTAL["found"] += python[0] is not None
        same = core[0] == python[0] and bits(core[1]) == bits(python[1])
        if not same:
            TOTAL["differ"] += 1
            if len(SHOWN) < 8:
                SHOWN.append(f"ask {TOTAL['asks']}: python {python} | core {core}")
        elif (VECTORS and TOTAL["asks"] % EVERY == 0
              and sum((c["found"] is None) == (python[0] is None) for c in CASES) < MOST):
            (face, rel, rot, mirror, kind, f_, here_, per_, clearance_, orient, middles, radii, kinds, reach,
             bars) = given
            # Only the tiles on the face within twice the reach of the point: the rest are past what's looked at, the
            # answer the same without them (checked here)
            on = np.flatnonzero(face == f_)
            turn = rule.orient[rot[on], mirror[on]]
            cents = rel.reshape(-1, 2)[on] + np.einsum("tij,tj->ti", turn, rule.middles[kind[on]])
            on = on[np.linalg.norm(cents - here, axis=1) <= 2.0 * (reach + float(rule.radii.max()))]
            trimmed = (face[on], np.ascontiguousarray(rel.reshape(-1, 2)[on]).ravel(), rot[on], mirror[on], kind[on])
            if len(on) <= TILES and native(*trimmed, *given[5:]) == core:
                CASES.append({
                    "face": face[on].tolist(), "rel": [bits(x) for x in trimmed[1]], "rot": rot[on].tolist(),
                    "mirror": mirror[on].tolist(), "kind": kind[on].tolist(), "f": f_, "here": [bits(x) for x in here_],
                    "per": bits(per_), "clearance": bits(clearance_), "orient": [bits(x) for x in orient],
                    "middles": [bits(x) for x in middles], "radii": [bits(x) for x in radii], "kinds": kinds,
                    "reach": bits(reach),
                    "bars": [[k, [bits(x) for x in p], [bits(x) for x in r], w, [int(c) for c in counts],
                              [int(e) for e in edges]] for k, p, r, w, counts, edges in bars],
                    "found": python[0], "out_clearance": bits(python[1])})
        return python
    ss.bar_at = bar_at


def report(out):
    print(f"BAR {TOTAL['asks']} asks ({TOTAL['found']} in a bar), {TOTAL['differ']} different", flush=True)
    for line in SHOWN:
        print("BAR " + line, flush=True)
    if VECTORS:
        with open(VECTORS, "w") as file:
            json.dump({"cases": CASES}, file)
        print(f"BAR {len(CASES)} asks written to {VECTORS}", flush=True)
