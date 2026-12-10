"""A substitution map's floor as the Godot host drew it, against the add-on's Python at the same spots: for each file of
the levels drawn there (the Godot project's tests/sub_floor_flight.gd writes one where it holds the drone:
ErSurfaceMap.levels_drawn(), floats as their 64 bits), in headless Blender on the map's .blend (never saved):
- the levels the add-on would draw there from a start (FloorTick._take() at that world, camera and clip end, then
  decide_here(), every level built here, nothing drawn before): how many, their range of d, and the bars of each, beside
  the host's (its builds were asked in flight, round where the drone was then: their bars differ by that);
- each level the host drew built again by the add-on's own build (built_from_tiles(), a fresh store of kept levels, as
  the engine's built.json test has it) from what the host built it from (its world, middle, reach, coarse, the drone's
  height and foot, the camera, the outline reach, the point below the camera when it was asked): its bars, which
  should be the host's to the bar.
    Blender -b <map.blend> --python tools/sub_floor_compare.py -- [--object=<name>] <levels.json> ...
"""

import importlib
import os
import struct
import sys
import types
import json

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "eternal_return"


def floats(bits):
    return np.array([struct.unpack("<d", struct.pack("<Q", int(b)))[0] for b in bits], dtype=float)


def number(bits):
    return float(floats([bits])[0])


def main():
    import bpy
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    name = next((a.split("=", 1)[1] for a in arguments if a.startswith("--object=")), None)
    files = [a for a in arguments if not a.startswith("--")]
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    surface = importlib.import_module(PACKAGE + ".surface")
    SS = importlib.import_module(PACKAGE + ".surface_substitution")
    if name is None:
        name = next(o.name for o in bpy.data.objects if o.get(surface.PROPERTY) is not None and surface.is_substitution(o))
    obj = bpy.data.objects[name]
    saved = surface.world_of(obj)
    top = saved.topology
    faces = SS.faces_of(obj, top)
    motifs = SS.motifs_of(obj)
    # A start's builds written as records only (no level objects: nothing here is drawn)
    SS.write_level = lambda obj_, st, d, shown, built: st.drawn.__setitem__(
        d, (None if built[1].empty else built, built[1]))
    SS.recolor = lambda *args: 0
    same_bars = differing = 0
    for path in files:
        spot = json.load(open(path))
        world = surface.World.from_text(spot["world"], saved.rho, top, saved.k)
        camera = floats(spot["camera"])
        clip_end = number(spot["clip_end"])
        # The add-on's start there
        st = SS.State(0, f"compare {os.path.basename(path)}")
        SS.state_of = lambda obj_, top_: st
        tick = SS.FloorTick()
        tick._take(obj, world, camera, surface.Below(world, camera), clip_end, True)
        wanted, covered = tick.decide_here()
        python = {d: entry for d, entry in st.drawn.items() if entry[0] is not None}
        host = {int(level["d"]): level for level in spot["drawn"] if level["object"]}
        span = lambda ds: f"{len(ds)} levels (d {min(ds)}..{max(ds)})" if ds else "no level"
        print(f"SPOT {os.path.basename(path)}: world {spot['world']}, height {spot['height']:.4g}")
        print(f"  add-on: finest {tick.finest}, plain {tick.plain}, drawable {tick.drawable}; wanted {span([d for d, _s, _c in wanted])}"
              f"{', a bar holds the view' if covered else ''}; drawn {span(sorted(python))}")
        print(f"  host:   drawn {span(sorted(host))}")
        print("  bars by level (add-on's start / host's):",
              " ".join(f"{d}:{len(python[d][1].sizes) if d in python else '-'}/{host[d].get('bars', '-') if d in host else '-'}"
                       for d in sorted(set(python) | set(host))))
        # Each level the host drew, built again as the host built it
        rebuilt = []
        for d in sorted(host):
            built = host[d].get("built")
            if built is None:
                continue
            then = surface.World.from_text(built["world"], saved.rho, top, saved.k)
            below = surface.Below(then, floats(built["asked_camera"]))
            store = SS.State(0, f"compare {os.path.basename(path)} {d}")
            _corners, record, _level = SS.built_from_tiles(
                store, then, faces, d, motifs, bool(built["coarse"]), floats(built["foot"]), floats(built["center"]),
                number(built["reach"]), floats(built["camera"]), number(built["outline_within"]), number(built["height"]), below)
            bars = len(record.sizes)
            same = bars == host[d]["bars"]
            same_bars += same
            differing += not same
            # (where they differ: whether the level was coarse, how many tiles the add-on's level kept (MAX_TILES: capped
            # round where it was cut) and whether its tiles held the build's reach)
            why = "" if same else (f"!={host[d]['bars']}({'coarse' if built['coarse'] else 'plain'}, {len(_level.face)} tiles"
                                   f"{', short' if record.window < number(built['reach']) else ''})")
            rebuilt.append(f"{d}:{bars}{why}")
        print("  the host's levels built again by the add-on (bars; != the host's where they differ):", " ".join(rebuilt))
    print(f"COMPARE {name}: {same_bars} levels with the host's bars, {differing} not")


main()
