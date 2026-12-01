"""Flight harness probe (tools/flight_sim.py --probe): where one world's map is in another's (surface.transform(): a
record built before a loop or a recenter, placed in today's map) held to the bit against the core's
(SurfaceWorld.place_of(), Rust: below.rs; a core after 0.20.0), call by call in flight (TRANSFORM lines): the same
offset and scale, every call (those answered from what transform() keeps too)."""

import functools
import struct
import sys

COUNT = {"calls": 0, "different": 0, "skipped": 0}
SHOWN = []


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def setup(m):
    package = m.__name__.rpartition(".")[0]
    surface = sys.modules[package + ".surface"]
    real = surface.transform

    @functools.wraps(real)
    def transform(world, text, built):
        out = real(world, text, built)
        top = world.topology
        here, mesh = world.core(), top.core_mesh()
        then = surface.World.from_text(built.world_text, world.rho, top, world.k)
        there = then.core()
        if here is None or there is None or mesh is None or not hasattr(here, "place_of"):
            COUNT["skipped"] += 1
            return out
        chart = top.chart
        if chart.flat_cells:
            got = here.place_of(there, mesh, None, world.k, world.n, then.n)
        else:
            core = chart.core()
            got = chart._core_ask(core, lambda: here.place_of(there, mesh, core, world.k, world.n, then.n))
        offset, scale = out
        COUNT["calls"] += 1
        want = [float(c) for c in offset] + [float(scale)]
        mine = list(got[0]) + [got[1]]
        if [bits(x) for x in want] != [bits(x) for x in mine]:
            COUNT["different"] += 1
            if len(SHOWN) < 6:
                SHOWN.append(f"n {world.n} from {then.n}: add-on {want}, core {mine}")
        return out
    surface.transform = transform


def frame(t, number, m, scene):
    pass


def report(out):
    print(f"TRANSFORM {COUNT['calls']} calls, {COUNT['different']} different, {COUNT['skipped']} skipped", flush=True)
    for line in SHOWN:
        print("TRANSFORM " + line, flush=True)
