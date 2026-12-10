"""Fly by the Core (core_flight.py) against the add-on's own flight: the core repo's recorded features scenarios
(eternal_return_core's tools/record_reference_features.py: scale, zoom, lens clip, loop, orbit, auto scale, tidal
lock, on the features scene's cube) flown through this repo's flight harness twice, once by the add-on and once by the
core (tools/probes/core_flight.py turns it on), and compared frame by frame: the camera's place (world units, and as a
share of its distance from the target), the drone's scale and the clip planes. They don't match to the bit: the
add-on's physics steps a frame at a time (1/60 s), the core's a tick at a time (0.01 s). Flown by the core, the probe
also checks the rig Blender draws shows the core's pose. Some are flown again with Camera Tilt changed mid-flight
(TILTED: tools/probes/tilt_change.py), the core's flight to follow it as the add-on's does, and some flown longer
with other settings (LONGER: the scale held at its least without a loop), and some with the world moved off its first
coordinates before the flight (MOVED).

With --baseline <repo>, the add-on's flight is also flown by another checkout's add-on (the commit before, say) and
compared to this one's with the switch off: they must match exactly.

The maps (MAPS: the core repo's shadow run's dives, tools/core_shadow_all.py's, at a surface map, a sphere, the Earth,
an endless fractal, a Mandelbrot floor and an Earth of 3D tiles) fly the same way, the map's loops and recenters the
host's, relabeling the core's drone. Their places don't compare (each loop and recenter relabels the world, the two
flights a frame apart at times), so they're compared by what a relabel leaves as it was: the drone's height over the
map in drone scales, and its depth (log2 of its true scale); and each flight's worst change of them from one frame to
the next, a jump at a loop showing there. Over a Mandelbrot floor, also how far each flight's drone moves in the set
from one frame to the next (the c under it and the zoom): a floor that didn't follow a loop jumps there.

Run with the system Python, from anywhere:

    python3 tools/core_flight_check.py <work dir> [--baseline <repo>] [scenario or map ...]

The features scene (~/blender_tests/features_vectors/features.blend) and each map flown are copied into the work dir
(opened and saved there, their relative paths remapped to the originals); nothing else is written.
"""
import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
from fractions import Fraction

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.expanduser("~/workspaces/eternal_return_core")
SCENE = os.path.expanduser("~/blender_tests/features_vectors/features.blend")
TARGET = (0.0, 60.0, 0.0)
TESTS = os.path.expanduser("~/blender_tests")
# A dive (the core repo's core_shadow_all.py's): the click held from just after the start, the throttle eased in from
# half a second to 1.5 s
DIVE = lambda throttle: [{"t": 0.0, "throttle": 0.0, "click": 0}, {"t": 0.02, "click": 1}, {"t": 0.5, "throttle": 0.0},
                         {"t": 1.5, "throttle": throttle}]
SPHERE = {"start": {"click_select": "Sphere", "look_at": [0.0, 0.0, 0.0], "track": True}, "duration": 20.0,
          "sticks": DIVE(0.6)}
MANDELBROT = {"relative_to": "Mandelbrot", "scale": 1.0, "clip": [0.5, 50000.0]}
# name: (the map, its flight plan or a plan file's path)
MAPS = {
    "darb_dive": (f"{TESTS}/darb_surface/darb_torus.blend",
                  {"start": {"click_select": "DarbTorus", "look_at": [0.0, -60.0859430858067, 8.782375786985668],
                             "track": True}, "duration": 20.0, "sticks": DIVE(1.0)}),
    "sphere_dive": (f"{TESTS}/sphere/sphere_cube.blend", SPHERE),
    "earth_dive": (f"{TESTS}/sphere/earth/earth.blend", SPHERE),
    "gems_dive": (f"{TESTS}/gem_galaxy/gem_galaxy.blend", f"{TESTS}/gem_galaxy/flights/gems_dive.json"),
    # A Mandelbrot floor: its config's auto scale to the mesh, loops by 2 about the point below, the floor's mapping
    # following each (the add-on's loops, flown by the core too: core_flight.host_loops())
    "mandelbrot_dive": (f"{TESTS}/mandelbrot/mandelbrot_exact.blend",
                        {"start": dict(MANDELBROT, location=[-6.0, 0.0, 6.0], click_at=[0.0, 0.0, 0.0],
                                       look_at=[0.0, 0.0, 0.0], track=True), "duration": 30.0, "sticks": DIVE(0.5)}),
    "mandelbrot_climb": (f"{TESTS}/mandelbrot/mandelbrot_exact.blend",
                         {"start": dict(MANDELBROT, location=[0.0, 0.0, 9.0], click_at=[10.0, 0.0, 0.0], turn_at=0.3,
                                        look_at=[40.0, 0.0, 30.0]),
                          "settings": {"auto_scale_max_at_start": False}, "duration": 20.0, "sticks": DIVE(0.6)}),
    # An Earth of 3D tiles: headless, no tile streams (no window to draw in), so its floor over their ground (the core's
    # floor hook) never comes into it; measured to the sphere at the valley level it starts with (tiles_base)
    "google_earth_dive": (f"{TESTS}/sphere/earth/google_earth.blend", dict(SPHERE, duration=8.0)),
}
# Recorded scenarios flown again with Camera Tilt changed from 90 to 60 degrees halfway (tools/probes/tilt_change.py),
# name: (the scenario, its duration, its sticks in place of its own or None, more probes). Orbiting about the drone's
# axes (the camera's), the yaw stick turns the drone about the camera's Z, which the tilt turns: a flight by the core
# that kept the camera's old turn on the drone orbits off the add-on's, and looks the old way. At rest (no sticks but
# the click, zero gravity: tools/probes/zero_gravity.py), nothing of the drone's pose changes, and the core's write()
# skips such frames: the camera must turn all the same.
CLICK = [{"t": 0.0, "click": 0.0}, {"t": 0.02, "click": 1.0}]
TILTED = {"orbit_yaw_tilted": ("orbit_yaw", 1.0, None, ()),
          "rest_tilted": ("orbit_yaw", 1.5, CLICK, ("zero_gravity",))}

# Recorded scenarios flown again longer with other settings, name: (the scenario, its settings in place of its own, its
# duration). The scale control held down for 20 s, the scene not looping: Blender draws the drone in float32, so both
# flights hold it at the add-on's least scale (scaling_settings.DEFAULT_MIN_SCALE); the core's float64 flight, not
# held, shrank on past it (its float32 matrix a scale of 0 by 25 s: core_flight.held_limits()).
LONGER = {"scale_down_held": ("scale_loop", {"loop": False}, 20.0)}

# Recorded scenarios flown again with the world moved off its first coordinates before the flight (Keep Drone at
# Origin's move: tools/probes/world_moved.py), name: (the scenario, the probe). The two flights must agree as they do
# unmoved. With the scene not evaluated after the move (world_moved_stale.py) the add-on's own flight starts from the
# drone's old place in the harness, so the places are the move (6.2) apart throughout: there the check is the rig
# against the core's pose, which was 28 off after a second of scaling up (the core's flight started from the Drone
# object's stale matrix_world).
MOVED = {"scale_up_moved": ("scale_up", "world_moved"), "auto_scale_moved": ("auto_scale_capped", "world_moved"),
         "scale_up_moved_stale": ("scale_up", "world_moved_stale")}


def scenarios():
    """The core repo's recorded scenarios and their starts (record_reference_features.py, read, not run)"""
    path = os.path.join(CORE, "tools", "record_reference_features.py")
    spec = importlib.util.spec_from_file_location("record_reference_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SCENARIOS, module.START, module.STARTS


def fly(repo, scene, plan, out, core, probes=()):
    """One flight through repo's harness and add-on, with more probes (tools/probes/) after the core_flight one; the
    probe's log, or None (with the output's tail printed)"""
    # (a key that isn't one: headless, no tile streams, but an Earth of 3D tiles never asks Google with the real one)
    env = dict(os.environ, CORE_FLIGHT="1" if core else "0", GOOGLE_MAPS_API_KEY="no-key-in-tests")
    probe_args = []
    for name in ("core_flight",) + tuple(probes):
        probe_args += ["--probe", os.path.join(REPO, "tools", "probes", name + ".py")]
    run = subprocess.run([BLENDER, "-b", scene, "--python", os.path.join(repo, "tools", "flight_sim.py"), "--", plan,
                          "--out", out, "--every", "100000", "--timing", "--addon", "working"] + probe_args,
                         env=env, capture_output=True, text=True)
    path = os.path.join(out, "core_flight.json")
    if run.returncode != 0 or not os.path.exists(path) or "Traceback" in run.stdout + run.stderr:
        print((run.stdout + run.stderr)[-3000:])
        return None
    with open(path) as f:
        log = json.load(f)
    log["events"] = [line[6:] for line in run.stdout.splitlines() if line.startswith("EVENT")]
    log["tilt"] = next((line[5:] for line in run.stdout.splitlines() if line.startswith("TILT")), None)
    timing = [line.split() for line in run.stdout.splitlines() if line.startswith("TIMING")]
    # The main thread's ms a frame: its ticks' (the add-on's features), and its frame step's (the add-on's physics, or
    # the core's frame), medians
    log["tick_ms"] = (f"{timing[0][timing[0].index('ms/frame') + 2]}+{timing[0][timing[0].index('step') + 2]}"
                      if timing else "?")
    return log


def loops(log):
    """The frames a loop jumped the drone's scale at (by more than 1.5 times either way)"""
    frames = log["frames"]
    return [y["frame"] for x, y in zip(frames, frames[1:]) if not 1 / 1.5 < y["scale"] / x["scale"] < 1.5]


def compare(a, b, step=False):
    """How far two logs' flights part, frame by frame: (worst place in world units, worst place as a share of the
    distance to the target, worst scale ratio - 1, worst clip ratio - 1, frames compared). With step, b's core's last
    step in place of the pose it showed. Not on the frames between a loop of one and the same loop of the other (a
    frame apart: the steps' timing), where the two are a loop's factor apart."""
    worst = [0.0, 0.0, 0.0, 0.0]
    apart = set()
    for p, q in zip(loops(a), loops(b)):
        apart |= set(range(min(p, q), max(p, q)))
    frames = [(x, y) for x, y in zip(a["frames"], b["frames"]) if x["frame"] not in apart]
    for x, y in frames:
        if step:
            y = y["core_step"]
        place = math.dist(x["location"], y["location"])
        away = max(math.dist(x["location"], TARGET), 1e-9)
        scale = abs(x["scale"] / y["scale"] - 1.0)
        clip = max(abs(p / q - 1.0) for p, q in zip(x["clip"], y["clip"]))
        worst = [max(w, v) for w, v in zip(worst, (place, place / away, scale, clip))]
    return (*worst, len(frames))


def map_compare(a, b):
    """How far two logs' flights on a map part, frame by frame (MAPS): (worst height ratio - 1, worst depth apart, frames
    compared), and each flight's worst change from one frame to the next of its height (as a ratio - 1) and depth"""
    frames = [(x, y) for x, y in zip(a["frames"], b["frames"]) if "height" in x and "height" in y and x["height"] > 0.0]
    height = max((abs(y["height"] / x["height"] - 1.0) for x, y in frames), default=0.0)
    depth = max((abs(y["depth"] - x["depth"]) for x, y in frames), default=0.0)

    def jumps(log):
        on = [f for f in log["frames"] if "height" in f and f["height"] > 0.0]
        return (max((abs(y["height"] / x["height"] - 1.0) for x, y in zip(on, on[1:])), default=0.0),
                max((abs(y["depth"] - x["depth"]) for x, y in zip(on, on[1:])), default=0.0))
    return height, depth, len(frames), jumps(a), jumps(b)


def mandelbrot_compare(a, b):
    """Over a Mandelbrot floor, where each log's drone is in the set from one frame to the next: (the worst move of the
    c under the camera, in drone scales, and the worst change of the zoom, log2), for a then b, or None without a
    floor. A floor that didn't follow a loop jumps there: the zoom by the loop's factor, the c under the drone too. (Not
    one flight's c against the other's: tracking aims at a world point, which each loop, about a point below a frame
    apart in the two, maps to a slightly different c, so the two drift apart in the set.) The c's are exact (fixed
    point, "re im bits"): deep down, a drone scale is far finer than a float64 c can tell."""
    def c(entry):
        re, im, bits = entry["c"].split()
        return Fraction(int(re, 16), 2 ** int(bits)), Fraction(int(im, 16), 2 ** int(bits))

    def jumps(log):
        frames = [f for f in log["frames"] if "c" in f]
        moved = zoomed = 0.0
        for x, y in zip(frames, frames[1:]):
            (re_x, im_x), (re_y, im_y) = c(x), c(y)
            # (in drone scales: the set's units over its units a drone scale, 2^zoom, the power of 2 exact)
            per_scale = Fraction(2) ** round(x["zoom"])
            across = math.hypot(float((re_y - re_x) / per_scale), float((im_y - im_x) / per_scale))
            moved = max(moved, across * 2.0 ** (round(x["zoom"]) - x["zoom"]))
            zoomed = max(zoomed, abs(y["zoom"] - x["zoom"]))
        return (moved, zoomed) if frames else None
    first, second = jumps(a), jumps(b)
    return None if first is None or second is None else (*first, *second)


def fly_map(name, path, plan, work, baseline):
    """A map's dive (MAPS) by the add-on and by the core, compared (map_compare()), in a copy of the map"""
    scene = os.path.join(work, name + ".blend")
    subprocess.run([BLENDER, "-b", path, "--python-expr",
                    f"import bpy\nbpy.ops.wm.save_as_mainfile(filepath={scene!r}, copy=True)\n"],
                   check=True, capture_output=True)
    if isinstance(plan, str):
        with open(plan) as f:
            plan = json.load(f)
    plan_path = os.path.join(work, name + ".json")
    with open(plan_path, "w") as f:
        json.dump(plan, f)
    addon = fly(REPO, scene, plan_path, os.path.join(work, name + "_addon"), False)
    core = fly(REPO, scene, plan_path, os.path.join(work, name + "_core"), True)
    if addon is None or core is None:
        print(f"CHECK {name}: a flight failed")
        return None
    height, depth, frames, (jump_a, step_a), (jump_c, step_c) = map_compare(addon, core)
    end_a, end_c = addon["frames"][-1], core["frames"][-1]
    line = (f"CHECK {name}: modes {addon['mode']}/{core['mode']}, {frames} frames on the map; core against add-on: "
            f"height {height:.2%}, depth {depth:.3g} (log2); end height {end_a.get('height', 0):.4g}/"
            f"{end_c.get('height', 0):.4g} drone scales, depth {end_a.get('depth', 0):.4g}/{end_c.get('depth', 0):.4g}; "
            f"worst frame to frame, add-on/core: height {jump_a:.2%}/{jump_c:.2%}, depth {step_a:.3g}/{step_c:.3g}; "
            f"rig against the core's pose: place {core['worst_place']:.1e}, turn {core['worst_turn']:.1e}; loops "
            f"{len(loops(addon))}/{len(loops(core))}; ms a frame, ticks + frame step, median "
            f"{addon['tick_ms']}/{core['tick_ms']}")
    in_set = mandelbrot_compare(addon, core)
    if in_set is not None:
        line += (f"; in the Mandelbrot set, worst frame to frame, add-on/core: c below moved {in_set[0]:.3g}/"
                 f"{in_set[2]:.3g} drone scales, zoom {in_set[1]:.3g}/{in_set[3]:.3g} (log2); end zoom "
                 f"{end_a.get('zoom', 0):.4g}/{end_c.get('zoom', 0):.4g}")
    if baseline:
        before = fly(os.path.abspath(baseline), scene, plan_path, os.path.join(work, name + "_baseline"), False)
        same = before is not None and before["frames"] == addon["frames"]
        line += f"; switch off against the baseline: {'the same' if same else 'DIFFERENT'}"
    print(line, flush=True)
    return {"addon": addon, "core": core}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work")
    parser.add_argument("--baseline", help="another checkout whose add-on the switch-off flights must match exactly")
    parser.add_argument("only", nargs="*")
    args = parser.parse_args()
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    base = os.path.join(work, "features.blend")
    shutil.copyfile(SCENE, base)
    all_scenarios, start, starts = scenarios()
    results = {}
    for name, (path, plan) in MAPS.items():
        if name in args.only:
            results[name] = fly_map(name, path, plan, work, args.baseline)
    runs = [(name, scenario, ()) for name, scenario in all_scenarios.items()]
    runs += [(name, all_scenarios[base][:2] + (sticks or all_scenarios[base][2], duration) + all_scenarios[base][4:],
              tuple(probes) + ("tilt_change",))
             for name, (base, duration, sticks, probes) in TILTED.items()]
    runs += [(name, all_scenarios[base][:1] + (settings, all_scenarios[base][2], duration) + all_scenarios[base][4:], ())
             for name, (base, settings, duration) in LONGER.items()]
    runs += [(name, all_scenarios[base], (probe,)) for name, (base, probe) in MOVED.items()]
    for name, (_description, settings, sticks, duration, axes), probes in runs:
        if args.only and name not in args.only:
            continue
        scene = base
        if axes:
            # A control the scene leaves unmapped (zoom) takes another's axis, in a copy of its own
            scene = os.path.join(work, name + ".blend")
            expr = ("import bpy\n" + "".join(f"bpy.context.scene.control_axes.{k} = {v!r}\n" for k, v in axes.items())
                    + f"bpy.ops.wm.save_as_mainfile(filepath={scene!r})\n")
            subprocess.run([BLENDER, "-b", base, "--python-expr", expr], check=True, capture_output=True)
        plan = os.path.join(work, name + ".json")
        with open(plan, "w") as f:
            json.dump({"start": starts.get(name, start), "settings": settings, "duration": duration,
                       "sticks": sticks}, f)
        addon = fly(REPO, scene, plan, os.path.join(work, name + "_addon"), False, probes)
        core = fly(REPO, scene, plan, os.path.join(work, name + "_core"), True, probes)
        if addon is None or core is None:
            print(f"CHECK {name}: a flight failed")
            continue
        place, share, scale, clip, frames = compare(addon, core)
        step_place, step_share, step_scale, step_clip, _frames = compare(addon, core, step=True)
        end_a, end_c = addon["frames"][-1], core["frames"][-1]
        line = (f"CHECK {name}: modes {addon['mode']}/{core['mode']}, {frames} frames; core against add-on: place "
                f"{place:.3g} ({share:.2%} of the distance to the target), scale {scale:.2%}, clip {clip:.2%}; end "
                f"scale {end_a['scale']:.4g}/{end_c['scale']:.4g}, selected {end_a['selected'] or '-'}/"
                f"{end_c['selected'] or '-'}; the core's last step against the add-on: place {step_place:.3g} "
                f"({step_share:.2%}), scale {step_scale:.2%}, clip {step_clip:.2%}; rig against the core's pose: "
                f"place {core['worst_place']:.1e}, turn {core['worst_turn']:.1e}; loops at frames {loops(addon)}/"
                f"{loops(core)}; ms a frame, ticks + frame step, median {addon['tick_ms']}/{core['tick_ms']}")
        if core["tilt"] is not None:
            line += f"; tilt, add-on/core: {addon['tilt']} / {core['tilt']}"
        if args.baseline:
            before = fly(os.path.abspath(args.baseline), scene, plan, os.path.join(work, name + "_baseline"), False,
                         probes)
            same = before is not None and before["frames"] == addon["frames"]
            line += f"; switch off against the baseline: {'the same' if same else 'DIFFERENT'}"
        print(line)
        results[name] = {"addon": addon, "core": core}
    with open(os.path.join(work, "results.json"), "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
