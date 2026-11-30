"""Flight harness probe (tools/flight_sim.py --probe): the floor's tick in flight decided by the core (floor_decide,
Rust: settle.rs) against what the add-on's own FloorTick.act() does, every tick: before act() runs, the core is
asked with the tick as plain data (FloorTick.given(): its scalars, each level drawn and each finished build still to
write, as placed in today's map); while act() runs, its writes, recolors, build requests and cancels are recorded (and the finished
builds it dropped and the levels it let go, from its state before and after). The writes, recolors and requests must
come in the same order with the same numbers to the bit; the rest as sets. Printed at the end (DECIDE line): how many
ticks, how many differed, the first few differences.

Fly --realtime (the worker threads building: act()'s in-flight way), with a core that has floor_decide."""

import importlib
import json
import os
import pickle
import struct


TOTAL = {"ticks": 0, "differ": 0, "actions": 0}
SHOWN = []
# DECIDE_OUT: a folder each differing tick's view is kept in (decide_<tick>.pickle: the view floor_decide was given,
# and both sides' actions), to replay
OUT = os.environ.get("DECIDE_OUT")
# DECIDE_VECTORS: a JSON file every DECIDE_EVERY-th tick that agreed is written to (once a few requests were made),
# its view and the add-on's actions, numbers as their bits: the core's vectors/engine/settle.json is these, from
# flights on every kind of map
VECTORS = os.environ.get("DECIDE_VECTORS")
EVERY = int(os.environ.get("DECIDE_EVERY", "40"))
CASES = []
# Each part's kind: F a float, I a whole number, B true or false, V a point, L a list of floats, O a float or None,
# P a point or None
TICK, TUNABLES, RECORD = "FVVVVFFFFFFFFFIIILLLFFF", "FFFFFFFFFFFI", "VPFFFBBBOOOI"
ACTIONS = {"write": "IF", "recolor": "IF", "ask": "IFBFBVF"}


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def encoded(kinds, values):
    """values (a tuple) with each number as its kind says: floats as their 64 bits"""
    one = {"F": bits, "I": int, "B": bool, "V": lambda p: [bits(x) for x in p], "L": lambda xs: [bits(x) for x in xs],
           "O": lambda x: None if x is None else bits(x), "P": lambda p: None if p is None else [bits(x) for x in p]}
    return [one[kind](value) for kind, value in zip(kinds, values, strict=True)]


def case_of(seen, python):
    tick, tunables, drawn, ready, jobs = seen
    return {"tick": encoded(TICK, tick), "tunables": encoded(TUNABLES, tunables),
            "drawn": [[int(d), bool(has_object), encoded(RECORD, record)] for d, has_object, record in drawn],
            "ready": [[int(d), encoded(RECORD, record)] for d, record in ready], "jobs": [int(d) for d in jobs],
            "ordered": [[a[0]] + encoded(ACTIONS[a[0]], a[1:]) for a in python["ordered"]],
            "cancel": python["cancel"], "drop": python["drop"], "free": python["free"], "covered": python["covered"]}


def setup(m):
    package = m.__name__.rpartition(".")[0]
    ss = importlib.import_module(package + ".surface_substitution")
    bg = importlib.import_module(package + ".background")
    native = getattr(ss._native, "floor_decide", None)
    if native is None:
        print("DECIDE no core with floor_decide", flush=True)
        return

    real_act = ss.FloorTick.act

    def act(self):
        if self.first or not bg.enabled:
            return real_act(self)
        st = self.st
        seen = self.given()
        actions, _wanted, covered = native(*seen)
        done = []
        saved = (ss.write_level, ss.recolor, ss.build_level, bg.cancel, ss.giant_tint)
        before_drawn, before_ready = set(st.drawn), set(st.ready)
        tint = {"asked": False}

        def write_level(obj, st_, d, shown, built):
            done.append(("write", d, float(shown)))
            return saved[0](obj, st_, d, shown, built)

        def recolor(obj, d, level_obj, record, shown):
            done.append(("recolor", d, float(shown)))
            return saved[1](obj, d, level_obj, record, shown)

        def build_level(obj, world, faces, st_, motifs, d, shown, coarse, foot, center, reach, text, camera,
                        outline_within, height, below, wait=True, priority=0.0, urgent=True):
            done.append(("ask", d, float(shown), bool(coarse), float(priority), bool(urgent),
                         tuple(float(c) for c in center), float(reach)))
            return saved[2](obj, world, faces, st_, motifs, d, shown, coarse, foot, center, reach, text, camera,
                            outline_within, height, below, wait=wait, priority=priority, urgent=urgent)

        def cancel(key):
            done.append(("cancel", key[1]))
            return saved[3](key)

        def giant_tint(*args):
            tint["asked"] = True
            return saved[4](*args)

        ss.write_level, ss.recolor, ss.build_level, bg.cancel, ss.giant_tint = (write_level, recolor, build_level,
                                                                               cancel, giant_tint)
        try:
            return real_act(self)
        finally:
            ss.write_level, ss.recolor, ss.build_level, bg.cancel, ss.giant_tint = saved
            written = {a[1] for a in done if a[0] == "write"}
            ordered = lambda found: [tuple(a) for a in found if a[0] in ("write", "recolor", "ask")]
            sets = lambda found, kind: sorted(a[1] for a in found if a[0] == kind)
            python = {"ordered": ordered(done), "cancel": sets(done, "cancel"),
                      "drop": sorted(before_ready - set(st.ready) - written),
                      "free": sorted((before_drawn | written) - set(st.drawn)), "covered": not tint["asked"]}
            core = {"ordered": ordered(actions), "cancel": sets(actions, "cancel"), "drop": sets(actions, "drop"),
                    "free": sets(actions, "free"), "covered": bool(covered)}
            TOTAL["ticks"] += 1
            TOTAL["actions"] += len(python["ordered"])
            if VECTORS and python == core and TOTAL["ticks"] % EVERY == 0 and len(python["ordered"]) >= 3:
                CASES.append(case_of(seen, python))
            if python != core:
                TOTAL["differ"] += 1
                if len(SHOWN) < 12:
                    for key in python:
                        a, b = python[key], core[key]
                        if a == b:
                            continue
                        if isinstance(a, list) and isinstance(b, list):
                            k = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                            SHOWN.append(f"tick {TOTAL['ticks']}: {key} [{k}] of {len(a)} | {len(b)}: python "
                                         f"{a[k] if k < len(a) else None!r} | core {b[k] if k < len(b) else None!r}")
                        else:
                            SHOWN.append(f"tick {TOTAL['ticks']}: {key}: python {a!r:.300} | core {b!r:.300}")
                    if OUT:
                        with open(os.path.join(OUT, f"decide_{TOTAL['ticks']}.pickle"), "wb") as file:
                            pickle.dump({"view": seen, "python": python, "core": core}, file)
    ss.FloorTick.act = act


def report(out):
    print(f"DECIDE {TOTAL['ticks']} ticks, {TOTAL['actions']} writes, recolors and requests, {TOTAL['differ']} ticks "
          f"different", flush=True)
    for line in SHOWN:
        print("DECIDE " + line, flush=True)
    if VECTORS:
        with open(VECTORS, "w") as file:
            json.dump({"cases": CASES}, file)
        print(f"DECIDE {len(CASES)} ticks written to {VECTORS}", flush=True)
