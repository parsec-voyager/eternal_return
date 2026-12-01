"""Flight harness probe (tools/flight_sim.py --probe): the drone's motion (schedule.Motion and its Costs) held to the
bit against the core's (eternal_return_core's Motion, Rust: motion.rs; a core after 0.20.0), call by call in
flight (MOTION lines). Every
Motion the add-on makes gets a twin in the core, and every call to it is made of the twin too, with the same
arguments: velocity() (with where the last point's world's map is in this one when a loop or a recenter made the
world anew: the add-on's transform, as velocity() itself asks it), wait(), travel(), took(), and the costs' guess()
and took(). The answers, and the descent after each velocity(), must be the same floats.

With MOTION_VECTORS=<file>, the first MOTION_MOST (400) calls of the first Motion are saved as the core's test
vectors (vectors/engine/motion.json: each call's name, arguments and answer, floats as their 64 bits), in their
order: the core's tests replay them in turn on one Motion."""

import functools
import json
import os
import struct
import sys

import numpy as np

COUNT = {"calls": 0, "different": 0}
SHOWN = []
TWINS = {}           # id(Motion) -> the core's twin
OF_COSTS = {}        # id(Costs) -> the Motion it's of
VECTORS = os.environ.get("MOTION_VECTORS")
MOST = int(os.environ.get("MOTION_MOST", "400"))
CASES = []
FIRST = []


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def setup(m):
    package = m.__name__.rpartition(".")[0]
    schedule = sys.modules[package + ".schedule"]
    background = sys.modules[package + ".background"]
    from eternal_return_core import _native
    real_init = schedule.Motion.__init__

    @functools.wraps(real_init)
    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        TWINS[id(self)] = _native.Motion()
        OF_COSTS[id(self.costs)] = self
        if not FIRST:
            FIRST.append(id(self))
    schedule.Motion.__init__ = init
    # Those made before the flight (a file's load makes its maps' motions, and asks one velocity of them): a twin for
    # each that's where a first velocity leaves a fresh one (no velocity, no descent yet), brought there the same way
    for motion in schedule._motions.values():
        if motion.latency or motion.costs.per or motion.descent != 0.0:
            continue
        twin = _native.Motion()
        seed = None
        if motion.last is not None:
            at, when, relative, h = motion.last
            if np.any(relative != 0.0):
                continue
            seed = (at.world_text, tuple(float(c) for c in at.center), float(h), float(when), False, None)
            twin.velocity(*seed[:5])
        TWINS[id(motion)] = twin
        OF_COSTS[id(motion.costs)] = motion
        if not FIRST:
            FIRST.append(id(motion))
            if VECTORS and seed is not None:
                # (The vectors start where the twin did: with that first velocity)
                CASES.append({"call": "velocity", "args": [seed[0], [bits(c) for c in seed[1]], bits(seed[2]),
                                                           bits(seed[3]), False, None],
                              "answer": [bits(0.0)] * 4})

    def same(a, b):
        return all(bits(x) == bits(y) for x, y in zip(a, b)) and len(a) == len(b)

    def checked(name, motion, args, got, want):
        COUNT["calls"] += 1
        if not same(got, want):
            COUNT["different"] += 1
            if len(SHOWN) < 8:
                SHOWN.append(f"{name}{args}: add-on {want}, core {got}")
        if VECTORS and id(motion) == FIRST[0] and len(CASES) < MOST:
            CASES.append({"call": name, "args": [a if isinstance(a, (str, bool)) or a is None else
                                                  [bits(x) for x in a] if isinstance(a, (tuple, list)) else bits(a)
                                                  for a in args],
                          "answer": [bits(x) for x in want]})

    real_velocity = schedule.Motion.velocity

    @functools.wraps(real_velocity)
    def velocity(self, world, text, point, h, now, transform):
        twin = TWINS.get(id(self))
        last = self.last
        placed = None
        if twin is not None and last is not None and last[0].world_text != text:
            offset, scale = transform(world, text, last[0])
            placed = (tuple(float(c) for c in offset), float(scale))
        enabled = bool(background.enabled)
        out = real_velocity(self, world, text, point, h, now, transform)
        if twin is not None:
            point_t = tuple(float(c) for c in point)
            got = twin.velocity(text, point_t, float(h), float(now), enabled, placed)
            checked("velocity", self, (text, point_t, float(h), float(now), enabled,
                                       None if placed is None else (*placed[0], placed[1])),
                    list(got) + [twin.descent], [float(c) for c in out] + [float(self.descent)])
        return out
    schedule.Motion.velocity = velocity

    # (Asked by took()'s check unwrapped: wrapped, its own case went in before the took it checks)
    real_wait = schedule.Motion.wait
    for name in ("wait", "travel"):
        real = getattr(schedule.Motion, name)

        def wrapper(self, x, _real=real, _name=name):
            out = _real(self, x)
            twin = TWINS.get(id(self))
            if twin is not None:
                checked(_name, self, (x,), [getattr(twin, _name)(x)], [float(out)])
            return out
        setattr(schedule.Motion, name, functools.wraps(real)(wrapper))

    real_took = schedule.Motion.took

    @functools.wraps(real_took)
    def took(self, engine, seconds):
        real_took(self, engine, seconds)
        twin = TWINS.get(id(self))
        if twin is not None:
            twin.took(engine, float(seconds))
            checked("took", self, (engine, float(seconds)), [twin.wait(engine)], [float(real_wait(self, engine))])
    schedule.Motion.took = took

    real_guess, real_costs_took = schedule.Costs.guess, schedule.Costs.took

    @functools.wraps(real_guess)
    def guess(self, kind, units=1.0, first=schedule.COST_FIRST):
        out = real_guess(self, kind, units, first)
        motion = OF_COSTS.get(id(self))
        twin = TWINS.get(id(motion)) if motion is not None else None
        if twin is not None:
            checked("costs_guess", motion, (kind, float(units), float(first)),
                    [twin.costs_guess(kind, float(units), float(first))], [float(out)])
        return out

    @functools.wraps(real_costs_took)
    def costs_took(self, kind, seconds, units=1.0):
        real_costs_took(self, kind, seconds, units)
        motion = OF_COSTS.get(id(self))
        twin = TWINS.get(id(motion)) if motion is not None else None
        if twin is not None:
            twin.costs_took(kind, None if seconds is None else float(seconds), float(units))
            checked("costs_took", motion, (kind, None if seconds is None else float(seconds), float(units)),
                    [twin.costs_guess(kind, 1.0)], [float(real_guess(self, kind, 1.0))])
    schedule.Costs.guess, schedule.Costs.took = guess, costs_took


def frame(t, number, m, scene):
    pass


def report(out):
    print(f"MOTION {COUNT['calls']} calls, {COUNT['different']} different", flush=True)
    for line in SHOWN:
        print("MOTION " + line, flush=True)
    if VECTORS and CASES:
        with open(VECTORS, "w") as f:
            json.dump({"about": "schedule.Motion's calls in a flight, in their order on one Motion, as the add-on "
                                "answered them (tools/probes/motion_check.py); floats as their 64 bits; a velocity's "
                                "answer is the velocity and the descent after it", "cases": CASES}, f)
        print(f"MOTION {len(CASES)} calls saved to {VECTORS}", flush=True)
