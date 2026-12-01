"""A cells surface map exported for a host without Python (the Rust engine's own: Godot), R7a's first cut: one JSON
file with what the engine's floor needs and never changes while flying. The mesh (each face's corners, positions,
stretch, bend, each face's ball for the point below's search), the world (its text, rho, k), each vertex's tile edge,
the rule's cell kinds, the motif's bars as the floor's builds take them and its pieces as the giant levels' tint does,
the colors, the floor's settings, the add-on's constants the builds and the tick use, and where the drone's camera
starts (map units). A flat-faced map only for now: a smooth one's chart needs the add-on's subdivision code as it
flies (R2b).
    Blender -b <map.blend> --python tools/export_map.py -- <out.json> [<object name>]
Without a name, the first cells surface map object in the file.
"""

import importlib
import json
import math
import os
import sys
import types

import bpy
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "eternal_return"


def floats(a):
    return [float(x) for x in np.asarray(a, dtype=np.float64).ravel()]


def ints(a):
    return [int(x) for x in np.asarray(a).ravel()]


def flight(obj):
    """The scene's flight as the core flies it (the add-on's physics.stick_settings() and frame_inputs()): the stick
    settings, which controller axis is each stick, the drone's physics (gravity: its pull's strength, toward the
    selected object: here the surface), and how its camera sits: its rotation in the map's axes now, and on the drone
    at rest (the physics turns the drone's mesh, not its object; quaternions w, x, y, z)"""
    scene = bpy.context.scene
    controls, rates, axes, physics = scene.control_settings, scene.stick_rates, scene.control_axes, scene.drone_physics
    sticks = ("throttle", "yaw", "pitch", "roll")
    turns = ("yaw", "pitch", "roll")
    rig = scene.drone_rig
    drone, camera = rig.drone, rig.camera
    rotation = lambda m: m.to_3x3().normalized()
    out = {
        "mode": str(controls.flight_mode),
        "invert": {a: bool(getattr(controls, f"{a}_invert")) for a in sticks},
        "deadzone": {a: min(float(getattr(controls, f"{a}_deadzone")) / 100.0, 0.999) for a in sticks},
        "throttle_centered": bool(controls.throttle_centered),
        "max_thrust": float(controls.max_thrust),
        "center_rate": {a: float(getattr(rates, f"{a}_center_sensitivity")) for a in turns},
        "max_rate": {a: float(getattr(rates, f"{a}_max_rate")) for a in turns},
        "expo": {a: float(getattr(rates, f"{a}_expo")) for a in turns},
        "level_strength": float(controls.level_strength) / 100.0,
        "angle_limit": float(controls.angle_limit),
        "axes": {a: (None if getattr(axes, a) == "none" else int(getattr(axes, a))) for a in sticks},
        "mass": float(physics.mass), "drag_coefficient": float(physics.drag_coefficient),
        "air_density": float(physics.air_density), "reference_area": float(physics.reference_area),
        "gravity": float(physics.gravity),
    }
    if camera is not None:
        out["camera_rotation"] = list((rotation(obj.matrix_world).transposed() @ rotation(camera.matrix_world)).to_quaternion())
    if drone is not None and camera is not None:
        out["camera"] = list((rotation(drone.matrix_world).transposed() @ rotation(camera.matrix_world)).to_quaternion())
    return out


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = arguments[0]
    name = arguments[1] if len(arguments) > 1 else None
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    surface = importlib.import_module(PACKAGE + ".surface")
    ss = importlib.import_module(PACKAGE + ".surface_substitution")
    cells = importlib.import_module(PACKAGE + ".surface_cells")
    substitution = importlib.import_module(PACKAGE + ".substitution")
    schedule = importlib.import_module(PACKAGE + ".schedule")
    tiling = importlib.import_module(PACKAGE + ".tiling")
    if name is None:
        name = next(o.name for o in bpy.data.objects if o.get(surface.PROPERTY) is not None
                    and not surface.is_substitution(o))
    obj = bpy.data.objects[name]
    world = surface.world_of(obj)
    top = world.topology
    chart = top.chart
    if not chart.flat_cells:
        raise SystemExit(f"{name}: a smooth chart (R2b first): flat-faced maps only for now")
    faces = ss.faces_of(obj, top)
    rule = faces.rule
    outlined, cores = ss.motifs_of(obj)

    def bars(motif):
        out = []
        for kind in rule.kinds:
            polygons, counts, codes, flat, _middles, _by_size = ss.motif_bars(motif, int(kind), False)
            out.append({"kind": int(kind), "polygons": floats(polygons), "width": int(polygons.shape[1]),
                        "counts": ints(counts), "codes": ints(codes), "span": float(ss.bar_span(motif, int(kind), False)),
                        "outermost": ints(ss.outermost(flat))})
        return out

    motif = ss.motif_of(obj)
    pieces = [{"kind": int(kind), "polygons": floats(polygons), "width": int(np.asarray(polygons).shape[1]),
               "counts": ints(counts), "edges": ints(motif.edges[kind]), "paints": ints(motif.paints[kind])}
              for kind, (polygons, counts) in motif.bars.items()]
    floor_color, outline_color, share, palette, paints = ss.colors_of(obj)
    camera_obj = bpy.context.scene.camera or bpy.data.objects.get("Drone_Camera")
    camera = surface.map_point(obj, camera_obj.matrix_world.translation) if camera_obj is not None else None
    fade = list(ss.setting(obj, "fade") or [])[:2]
    data = {
        "format": 1,
        "name": name,
        "mesh": {"corners": [ints(c) for c in top.corners], "positions": floats(top.positions),
                 "sigma_lo": floats(top.sigma_lo), "sigma_hi": floats(top.sigma_hi), "bend": floats(chart.bend_norms()),
                 "middle": floats(top.middle), "radius": floats(top.radius)},
        "world": {"text": world.text(), "rho": float(world.rho), "k": int(world.k)},
        "corner_edges": floats(ss.corner_edges(top)),
        "faces": {"sigma": floats(faces.sigma), "sigma_hi": floats(faces.sigma_hi)},
        "rule": {"kinds": ints(rule.kinds), "orient": floats(rule.orient), "middles": floats(rule.middles),
                 "radii": floats(rule.radii)},
        "bars": {"outlined": bars(outlined), "cores": None if cores is outlined else bars(cores)},
        "pieces": pieces,
        "colors": {"floor": floats(floor_color), "outline": floats(outline_color), "share": float(share),
                   "palette": [floats(c) for c in palette],
                   "paints": None if paints is None else [None if p is None else [floats(c) for c in p] for p in paints]},
        "settings": {"focal": float(ss.setting(obj, "focal")), "half_width": float(ss.setting(obj, "half_width")),
                     "outline": float(ss.setting(obj, "outline")), "radius": float(ss.setting(obj, "radius")),
                     "min_bar_px": float(ss.setting(obj, "min_bar_px")), "window": float(surface.setting(obj, "window")),
                     "fade": [float(b) for b in fade]},
        "constants": {
            "tunables": [ss.FADE_STEPS, substitution.FADE_STEPS, ss.FADE_HOLD, ss.INK, ss.URGENT_SHARE,
                         schedule.REFRESH, schedule.VIEW_REACH, schedule.URGENCY_TIME, ss.BUILD_SLACK,
                         schedule.OVERBUILT, ss.SPLIT_FOLLOW, ss.WRITE_FACES],
            "fade_grain": float(substitution.FADE_STEPS), "fade_steps": float(ss.FADE_STEPS),
            "cell_reach": int(cells.CELL_REACH), "coarse_coef": int(ss.COARSE_COEF), "box_corner": ss.BOX_CORNER,
            "cover_share": ss.COVER_SHARE,
            "measures": [ss.BAR_FLATNESS, surface.PUSH_SHARE, ss.PUSH_STEP, surface.PUSH_LEAST_HEIGHT,
                         math.sin(surface.PUSH_LEAST_ANGLE), ss.SPLIT_AHEAD],
            "split_ahead": ss.SPLIT_AHEAD, "split_tile": ss.SPLIT_TILE, "split_ratio": tiling.SPLIT_RATIO,
            "stale_height": ss.STALE_HEIGHT, "push_step": float(ss.PUSH_STEP),
            "recenter_units": surface.RECENTER_UNITS, "recenter_heights": surface.RECENTER_HEIGHTS,
        },
        "camera": None if camera is None else floats(camera),
        "flight": flight(obj),
    }
    with open(out, "w") as f:
        json.dump(data, f)
    print(f"EXPORT {name}: {len(top.corners)} faces, world {world.text()}, k {world.k}, {os.path.getsize(out)} bytes")


main()
