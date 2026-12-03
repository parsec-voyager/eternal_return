"""A cells surface map exported for a host without Python (the Rust engine's own: Godot), R7a's first cut: one JSON
file with what the engine's floor needs and never changes while flying. The mesh (each face's corners, positions,
stretch, bend, each face's ball for the point below's search), the world (its text, rho, k), each vertex's tile edge,
the rule's cell kinds, the motif's bars as the floor's builds take them and its pieces as the giant levels' tint does,
the colors, the floor's settings, the add-on's constants the builds and the tick use, and where the drone's camera
starts (map units). A flat-faced map, or a smooth one of quads alone or of triangles alone, whose chart the host makes
from the mesh itself (its floor only: no frames yet).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_common  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "eternal_return"


def floats(a):
    return [float(x) for x in np.asarray(a, dtype=np.float64).ravel()]


def ints(a):
    return [int(x) for x in np.asarray(a).ravel()]


def frames_of(obj, parts, surface, schedule):
    """The map's 3D frames (parts.py), or None: its settings (with parts.DEFAULTS for those it leaves out), its pieces
    (their solids' polygons, axes, extents, open caps and colors, by kind) and parts' constants the frames' tick uses"""
    settings = obj.get(parts.PROPERTY)
    if settings is None:
        return None
    plain = json.loads(json.dumps(settings.to_dict() if hasattr(settings, "to_dict") else dict(settings),
                                  default=parts._plain))
    fade = plain.get("fade", parts.DEFAULTS["fade"])
    return {
        "settings": {**{k: float(parts.setting(plain, k)) for k in ("first_level", "build", "ahead", "margin", "fine",
                                                                    "exact_from", "window", "count")},
                     "fade": [float(f) for f in fade] if fade else None},
        "pieces": [{"on": p.get("on", "vertex"), "polygon": [[float(u) for u in c] for c in p["polygon"]],
                    "axes": p.get("axes", "xy"), "low": float(p.get("low", 0.0)), "high": float(p.get("high", 1.0)),
                    "open": list(p.get("open", [])),
                    "colors": [[float(u) for u in c] for c in p.get("colors", [[0.8, 0.8, 0.8, 1.0]])]}
                   for p in plain["pieces"]],
        "constants": {"build_budget": parts.BUILD_BUDGET, "loops_stale": parts.LOOPS_STALE, "ink": parts.INK,
                      "lead_most": parts.LEAD_MOST, "cost_first": parts.COST_FIRST, "level_batch": parts.LEVEL_BATCH,
                      "rising_late": parts.RISING_LATE, "global_points": surface.GLOBAL_POINTS,
                      "first_reach": surface.FIRST_REACH, "level_cells": parts.LEVEL_CELLS,
                      "climb_lead": parts.CLIMB_LEAD, "views_least": parts.VIEWS_LEAST, "views_most": parts.VIEWS_MOST,
                      "shell_step": parts.SHELL_STEP, "overbuilt": schedule.OVERBUILT},
    }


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
    parts = importlib.import_module(PACKAGE + ".parts")
    if name is None:
        name = next(o.name for o in bpy.data.objects if o.get(surface.PROPERTY) is not None
                    and not surface.is_substitution(o))
    obj = bpy.data.objects[name]
    world = surface.world_of(obj)
    top = world.topology
    chart = top.chart
    # A smooth chart of quads alone or of triangles alone: the host makes it from the mesh itself (the core's
    # supply.rs). Quads and triangles together (Stam and Loop's) aren't there yet.
    if not chart.flat_cells and chart.name not in ("catmull_clark", "loop"):
        raise SystemExit(f"{name}: a {chart.name} chart: flat-faced maps and smooth ones of quads or of triangles only")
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
    # The map selected (it's what's flown): its scaling config applied first, as the add-on does on a click
    export_common.apply_scaling_config(obj)
    data = {
        "format": 1,
        "name": name,
        "mesh": {"chart": "bilinear" if chart.flat_cells else chart.name,
                 "corners": [ints(c) for c in top.corners], "positions": floats(top.positions),
                 "sigma_lo": floats(top.sigma_lo), "sigma_hi": floats(top.sigma_hi), "bend": floats(chart.bend_norms()),
                 "middle": floats(top.middle), "radius": floats(top.radius)},
        "world": {"text": world.text(), "rho": float(world.rho), "k": int(world.k)},
        # A smooth chart's polynomials for the search for the face below a far point (a regular face's own, an
        # irregular one's fitted to its points), order x order x 3 a face
        "search": None if chart.flat_cells else {"order": int(chart.order), "patches": floats(chart._search_patches())},
        "corner_edges": floats(ss.corner_edges(top)),
        "faces": {"sigma": floats(faces.sigma), "sigma_hi": floats(faces.sigma_hi)},
        "rule": {"kinds": ints(rule.kinds), "orient": floats(rule.orient), "middles": floats(rule.middles),
                 "radii": floats(rule.radii)},
        "bars": {"outlined": bars(outlined), "cores": None if cores is outlined else bars(cores)},
        "pieces": pieces,
        # (a smooth map's frames aren't flown by the host yet: its floor alone)
        "frames": frames_of(obj, parts, surface, schedule) if chart.flat_cells else None,
        "sky": export_common.sky(obj.matrix_world),
        # Scaling configs in flight: the map's own (applied again when a click selects it) and the scene's default
        "config": export_common.config_json(obj.get("scaling_config")),
        "configs": export_common.configs(obj.matrix_world),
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
        "scene": export_common.scene_settings(),
        "rig": export_common.rig(obj.matrix_world),
    }
    with open(out, "w") as f:
        json.dump(data, f)
    print(f"EXPORT {name}: {len(top.corners)} faces, world {world.text()}, k {world.k}, {os.path.getsize(out)} bytes")


main()
