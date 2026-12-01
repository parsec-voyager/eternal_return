"""Flight harness probe (tools/flight_sim.py --probe): how much of the view is missing, the floor's levels and the 3D
frames not keeping up with the drone, against the map fully built where the camera is. The test that matters for any
change to an endless map's builds, scheduling or speed (whether frames and floors keep up, not just fps): fly it
--realtime, diving and flying backward away from the floor fast (tools/dive_back_plan.py), on every map the change
touches, and look at the worst pictures.

Every MISSING_EVERY frames from MISSING_FROM s: the view rendered as it is (live); then every surface map settled here
and now (the worker threads off, build budgets unbounded, MISSING_ROUNDS rounds) and rendered again (settled). The
share of the view's pixels that changed (by more than CHANGED in any channel) is what the pilot was missing. The settle
builds again only the floor levels missing or no longer covering the drone, not those merely due for a refresh
(outlines round where the camera is now, finer cuts, trims), whose detail changed the picture by some 3% at every
sample without anything missing. MISSING lines (and which levels the settle added or built again); MISSING_OUT gets
the worst samples as live|settled pictures. The settle builds what was missing, so the flight goes on from a fully
built map after a sample (fewer misses after it than a real flight would have): compare versions on the same plan.

With MISSING_WHY (a share of the view, e.g. 0.04), a sample missing that much says which objects the missing pixels
are (WHY lines): the settled picture rendered again with each kind hidden in turn (floor levels, 3D frames' instanced
levels, giant levels), then each object of a kind holding over a tenth of them, each with how its live build stood: a
frames level's distance from the drone in its cells against its reach, its cells in drone heights and whether a build
for it was waiting or running on a worker (and since when); a giant level's window, how far the view had outgrown it;
a floor level's: drawn (the camera's distance from its window's middle, in windows, and the world n it was built
for), a build of it waiting or running on a worker (since when, coarse or plain), built and not yet written, or none
asked. Some 0.3 s a render, a few dozen at such a sample."""

import importlib
import math
import os
import time

import numpy as np

EVERY = int(os.environ.get("MISSING_EVERY", "90"))
FROM = float(os.environ.get("MISSING_FROM", "1.0"))
ROUNDS = int(os.environ.get("MISSING_ROUNDS", "40"))
WHY = float(os.environ.get("MISSING_WHY", "inf"))
CHANGED = 0.12
ROWS = []


def setup(m):
    pass


def _render(scene, path):
    import bpy
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path, check_existing=False)
    w, h = image.size
    pixels = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(h, w, 4)[::-1, :, :3]


def frame(t, number, m, scene):
    if number % EVERY or t < FROM:
        return
    import bpy
    package = m.__name__.rpartition(".")[0]
    surface = importlib.import_module(package + ".surface")
    parts = importlib.import_module(package + ".parts")
    ss = importlib.import_module(package + ".surface_substitution")
    bg = importlib.import_module(package + ".background")
    out = os.environ.get("MISSING_OUT") or os.path.dirname(bpy.data.filepath)
    maps = [o for o in scene.objects if surface.is_surface(o)]
    if not maps:
        return

    def levels():
        found = {}
        for obj in maps:
            st = ss._states.get(obj.name)
            for d, entry in (st.drawn.items() if st else ()):
                if entry is not None:
                    found[("floor", d)] = id(entry[1])
            for o in obj.children:
                if o.get(parts.OWNER_KEY) == obj.name and o.get(parts.LEVEL_KEY) is not None:
                    found[("frames", int(o[parts.LEVEL_KEY]))] = id(parts._built.get(o.name))
            # The frames' giant levels with faces in their windows, by the build that holds each
            state = parts._maps.get(obj.name)
            for d, built in (state.exact.items() if state is not None and isinstance(state.exact, dict) else ()):
                if built.levels[d][1] is not None:
                    found[("giant", d)] = built.number
        return found

    def covering_only(world, text, record, foot, window, camera, outline_within, height, reach_wanted=None):
        """stale() for the settle: only a level no longer covering the drone's window"""
        _text, center, _camera, scale = ss.placed(world, text, record)
        return not record.covers(math.dist(center, foot), window, scale)

    live = _render(scene, os.path.join(out, "_live.png"))
    before = levels()
    stood = live_builds(m, maps, parts, bg, package) if math.isfinite(WHY) else ({}, [])
    saved = (bg.enabled, ss.BUILD_BUDGET, parts.BUILD_BUDGET, ss.stale)
    try:
        bg.enabled, ss.BUILD_BUDGET, parts.BUILD_BUDGET, ss.stale = False, 60.0, 60.0, covering_only
        for _ in range(ROUNDS):
            camera = m.drone_camera.matrix_world
            for obj in maps:
                surface.settle(obj, camera.translation)
                if parts.is_parts(obj):
                    parts.settle(obj, camera.translation, budget=60.0, view=camera.to_3x3())
            bpy.context.view_layer.update()
    finally:
        bg.enabled, ss.BUILD_BUDGET, parts.BUILD_BUDGET, ss.stale = saved
    settled = _render(scene, os.path.join(out, "_settled.png"))
    after = levels()
    added = sorted(k for k in after if k not in before)
    rebuilt = sorted(k for k in after if k in before and after[k] != before[k])
    share = float((np.abs(live - settled).max(axis=2) > CHANGED).mean())
    ROWS.append((t, number, share))
    print(f"MISSING t={t:.2f} f{number}: {100 * share:.1f}% of the view; the settle added {added}, built again "
          f"{rebuilt}", flush=True)
    if share >= WHY:
        why(scene, maps, parts, ss, live, settled, out, number, stood, before, after)
    if share >= max(r[2] for r in ROWS) and share > 0.01:
        h, w = live.shape[:2]
        both = np.zeros((h, 2 * w + 8, 4), np.float32)
        both[..., 3] = 1.0
        both[:, :w, :3] = live
        both[:, w + 8:, :3] = settled
        image = bpy.data.images.new("_missing_pair", 2 * w + 8, h)
        image.pixels.foreach_set(both[::-1].ravel())
        image.filepath_raw = os.path.join(out, f"missing_{number:05d}.png")
        image.file_format = 'PNG'
        image.save()
        bpy.data.images.remove(image)


def live_builds(m, maps, parts, bg, package):
    """How each 3D frames level's live build stood, before the settle: (level key -> a note, the maps' notes)"""
    clip = importlib.import_module(package + ".sphere").drone_clip_end()
    notes, heads = {}, []
    now = time.perf_counter()
    ss = importlib.import_module(package + ".surface_substitution")
    surface = importlib.import_module(package + ".surface")
    for obj in maps:
        floor_notes(obj, ss, surface, parts, bg, m, notes, now)
    for obj in maps:
        state = parts._maps.get(obj.name)
        if state is None or state.boundary is None:
            continue
        lattice = parts.lattice_of(obj)
        world = lattice.world(obj)
        text = world.text()
        camera, q, h = lattice.camera(obj, world, m.drone_camera.matrix_world.translation)
        clip_end = clip / float(np.linalg.norm(lattice.world_vector(obj, (1.0, 0.0, 0.0))))
        heads.append(f"{obj.name}: boundary {state.boundary}, h {h:.3g}, descent {state.motion.descent:+.1f}, parts "
                     f"wait {state.motion.wait('parts'):.3f} s")
        # A giant level's window: how far the view had outgrown it (its distance from the window's middle plus the
        # clip end, over its reach)
        for d, built in state.exact.items():
            offset, scale = lattice.transform(world, text, built)
            at = (camera - offset) / scale - built.center
            outgrown = (float(np.linalg.norm(at)) + clip_end / scale) / built.levels[d][0]
            notes[("giant", d)] = f"live: window outgrown {outgrown:.2f}x"
        # An instanced level's: the drone's distance from its middle, in its cells, against its reach
        ground = lattice.ground(obj, world, camera, q)
        below = lattice.below(obj, world, q)
        owner = parts.jobs_owner(obj)
        for o in obj.children:
            level = o.get(parts.LEVEL_KEY)
            if o.get(parts.OWNER_KEY) != obj.name or level is None:
                continue
            level = int(level)
            key = (owner, level)
            job = ("running" if bg.running(key) else "waiting" if bg.pending(key) else "finished, not yet taken"
                   if key in bg._results else "none")
            asked = state.asked.get(level)
            if asked is not None:
                job += f", asked {now - asked:.2f} s ago"
            built = parts._built.get(o.name)
            if built is None:
                notes[("frames", level)] = f"live: unbuilt; job {job}"
                continue
            offset, scale = lattice.transform(world, text, built)
            cell = lattice.cell_sizes(world, [level], below)[level]
            notes[("frames", level)] = (f"live: {built.away((ground - offset) / scale):.1f} of {built.radius:.0f} "
                                        f"cells out, cells {cell / h:.2g} h; job {job}")
    return notes, heads


def floor_notes(obj, ss, surface, parts, bg, m, notes, now):
    """How each of a map's floor levels stood live (notes: ("floor", d) -> a note): drawn, a build waiting or running,
    built and not yet written, or none asked"""
    st = ss._states.get(obj.name)
    if st is None:
        return
    lattice = parts.lattice_of(obj) if parts.is_parts(obj) else None
    world = surface.world_of(obj)
    text = world.text()
    camera = None
    if lattice is not None:
        camera, _q, _h = lattice.camera(obj, world, m.drone_camera.matrix_world.translation)
    for d in sorted(set(st.drawn) | set(st.jobs) | set(st.ready)):
        bits = []
        entry = st.drawn.get(d)
        if entry is not None:
            record = entry[1]
            where = ""
            if camera is not None:
                _text, center, _camera, scale = ss.placed(world, text, record)
                reach = max(float(record.window) * float(scale), 1e-300)
                where = f" {float(np.linalg.norm(np.asarray(camera) - np.asarray(center))) / reach:.2f} windows out,"
            bits.append(f"drawn{where} built at n {record.n} (now {world.n}){' coarse' if record.coarse else ''}")
        job = st.jobs.get(d)
        if job is not None:
            key = (obj.name, d)
            stage = ("running" if bg.running(key) else "waiting" if bg.pending(key) else "finished, not yet taken"
                     if key in bg._results else "asked, none under way")
            bits.append(f"build {stage} {now - job[0]:.2f} s{' coarse' if job[4] else ''}")
        if d in st.ready:
            bits.append("built, not yet written")
        notes[("floor", d)] = "live: " + ", ".join(bits)


def why(scene, maps, parts, ss, live, settled, out, number, stood, before, after):
    """Which of the settled picture's objects the missing pixels are (see MISSING_WHY): each kind hidden in turn, then
    each object of a kind holding over a tenth of them, by the share of the missing pixels hiding it changes"""
    notes, heads = stood
    missing = np.abs(live - settled).max(axis=2) > CHANGED
    total = max(int(missing.sum()), 1)
    kinds = {"floor": [], "frames": [], "giant": []}
    keys = {}
    for obj in maps:
        state = parts._maps.get(obj.name)
        giant = {name: d for d, name in (state.exact_objects.items() if state is not None else ())}
        st = ss._states.get(obj.name)
        floor = {entry[0].name: d for d, entry in (st.drawn.items() if st else ()) if entry is not None
                 and entry[0] is not None}
        for o in obj.children:
            if o.hide_render:
                continue
            if o.get(ss.LEVEL_KEY) == obj.name:
                kinds["floor"].append(o)
                keys[o.name] = ("floor", floor.get(o.name))
            elif o.get(parts.OWNER_KEY) == obj.name and o.get(parts.LEVEL_KEY) is not None:
                kinds["frames"].append(o)
                keys[o.name] = ("frames", int(o[parts.LEVEL_KEY]))
            elif o.get(parts.EXACT_KEY) == obj.name:
                kinds["giant"].append(o)
                keys[o.name] = ("giant", giant.get(o.name))

    def share_of(objects):
        for o in objects:
            o.hide_render = True
        try:
            picture = _render(scene, os.path.join(out, "_why.png"))
        finally:
            for o in objects:
                o.hide_render = False
        return float(((np.abs(picture - settled).max(axis=2) > CHANGED) & missing).sum() / total)

    lines = []
    for kind, part in sorted(((k, share_of(objects)) for k, objects in kinds.items() if objects),
                             key=lambda kp: -kp[1]):
        found = []
        for o in (kinds[kind] if part > 0.1 else ()):
            each = share_of([o])
            if each > 0.02:
                key = keys[o.name]
                settle = ("left it" if before.get(key) == after.get(key) else "built it again" if key in before
                          else "added it")
                note = "; ".join(s for s in (notes.get(key), "the settle " + settle) if s)
                found.append((each, f"{key[0]} {key[1]} {100 * each:.0f}% ({note})"))
        lines.append(f"{kind} {100 * part:.0f}%" + (": " + "; ".join(s for _e, s in sorted(found, reverse=True))
                                                     if found else ""))
    print(f"WHY f{number}: {', '.join(lines)} | {'; '.join(heads)}", flush=True)


def report(out):
    if not ROWS:
        print("MISSING no samples", flush=True)
        return
    shares = np.array([r[2] for r in ROWS])
    worst = ROWS[int(np.argmax(shares))]
    print(f"MISSING {len(ROWS)} samples: over 1% of the view in {100 * (shares > 0.01).mean():.0f}% of them, median "
          f"{100 * np.median(shares):.1f}%, mean {100 * shares.mean():.1f}%, worst {100 * worst[2]:.1f}% at "
          f"t={worst[0]:.2f} (f{worst[1]})", flush=True)
