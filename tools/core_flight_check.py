"""Fly by the Core (core_flight.py) against the add-on's own flight: the core repo's recorded features scenarios
(eternal_return_core's tools/record_reference_features.py: scale, zoom, lens clip, loop, orbit, auto scale, tidal
lock, on the features scene's cube) flown through this repo's flight harness twice, once by the add-on and once by the
core (tools/probes/core_flight.py turns it on), and compared frame by frame: the camera's place (world units, and as a
share of its distance from the target), the drone's scale and the clip planes. They don't match to the bit: the
add-on's physics steps a frame at a time (1/60 s), the core's a tick at a time (0.01 s). Flown by the core, the probe
also checks the rig Blender draws shows the core's pose.

With --baseline <repo>, the add-on's flight is also flown by another checkout's add-on (the commit before, say) and
compared to this one's with the switch off: they must match exactly.

Run with the system Python, from anywhere:

    python3 tools/core_flight_check.py <work dir> [--baseline <repo>] [scenario ...]

The features scene (~/blender_tests/features_vectors/features.blend) is copied into the work dir; nothing else is
written.
"""
import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.expanduser("~/workspaces/eternal_return_core")
SCENE = os.path.expanduser("~/blender_tests/features_vectors/features.blend")
TARGET = (0.0, 60.0, 0.0)


def scenarios():
    """The core repo's recorded scenarios and their starts (record_reference_features.py, read, not run)"""
    path = os.path.join(CORE, "tools", "record_reference_features.py")
    spec = importlib.util.spec_from_file_location("record_reference_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SCENARIOS, module.START, module.STARTS


def fly(repo, scene, plan, out, core):
    """One flight through repo's harness and add-on; the probe's log, or None (with the output's tail printed)"""
    env = dict(os.environ, CORE_FLIGHT="1" if core else "0")
    probe = os.path.join(REPO, "tools", "probes", "core_flight.py")
    run = subprocess.run([BLENDER, "-b", scene, "--python", os.path.join(repo, "tools", "flight_sim.py"), "--", plan,
                          "--out", out, "--every", "100000", "--timing", "--addon", "working", "--probe", probe],
                         env=env, capture_output=True, text=True)
    path = os.path.join(out, "core_flight.json")
    if run.returncode != 0 or not os.path.exists(path) or "Traceback" in run.stdout + run.stderr:
        print((run.stdout + run.stderr)[-3000:])
        return None
    with open(path) as f:
        log = json.load(f)
    log["events"] = [line[6:] for line in run.stdout.splitlines() if line.startswith("EVENT")]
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
    for name, (_description, settings, sticks, duration, axes) in all_scenarios.items():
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
        addon = fly(REPO, scene, plan, os.path.join(work, name + "_addon"), False)
        core = fly(REPO, scene, plan, os.path.join(work, name + "_core"), True)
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
        if args.baseline:
            before = fly(os.path.abspath(args.baseline), scene, plan, os.path.join(work, name + "_baseline"), False)
            same = before is not None and before["frames"] == addon["frames"]
            line += f"; switch off against the baseline: {'the same' if same else 'DIFFERENT'}"
        print(line)
        results[name] = {"addon": addon, "core": core}
    with open(os.path.join(work, "results.json"), "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
