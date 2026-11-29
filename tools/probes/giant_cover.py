"""Flight harness probe (tools/flight_sim.py --probe): whether the 3D frames' giant levels the view needs are in their
windows (parts.settle_exact()), as the pilot sees them. missing_view.py can't tell: its settle builds every giant
window again at every sample, so the flight goes on from windows built for the camera there.

Every COVER_EVERY frames from COVER_FROM s: the giant levels' faces within the clip end of the camera, worked out here
and now (lattice.add_levels() with a window as wide as the view; a surface map's mesh lattice only, whose builds change
nothing of the map's state), against the map's windows: a level is covered if its window reaches past the view (its
distance from the window's middle plus the clip end within its reach), and a face if its box is inside its level's
window's cube. COVER lines (the levels left out, and why: never built, or by how much the view outgrew the window);
at the end, COVER_SUMMARY (levels and faces covered) and COVER_RANKS (faces covered, by how many levels below the
boundary each level is: 0 the finest giant one). Fly it on a dive and a fast climb (the climb is what outgrows
windows), e.g. tile_text's."""
import importlib
import os

import numpy as np

EVERY = int(os.environ.get("COVER_EVERY", "15"))
FROM = float(os.environ.get("COVER_FROM", "18.5"))
ROWS = []
FACES = [0, 0]           # giant faces in the view inside their level's window, of all of them
BY_RANK = {}             # levels below the boundary -> [faces in the view inside its window, all of them]


def frame(t, number, m, scene):
    if t < FROM or number % EVERY:
        return
    package = m.__name__.rpartition(".")[0]
    parts = importlib.import_module(package + ".parts")
    sphere = importlib.import_module(package + ".sphere")
    for obj in scene.objects:
        state = parts._maps.get(obj.name)
        settings = obj.get(parts.PROPERTY)
        if state is None or settings is None or state.boundary is None:
            continue
        lattice = parts.lattice_of(obj)
        if type(lattice).__name__ != "MeshLattice":
            continue
        world = lattice.world(obj)
        text = world.text()
        camera, q, h = lattice.camera(obj, world, m.drone_camera.matrix_world.translation)
        unit = float(np.linalg.norm(lattice.world_vector(obj, (1.0, 0.0, 0.0))))
        clip_end = sphere.drone_clip_end() / unit
        window = float(parts.setting(settings, "window")) * clip_end
        first = int(parts.setting(settings, "first_level"))
        giant = [k for k in range(first, state.boundary) if parts.drawn(lattice, k, first)]
        if not giant:
            continue
        _collection, phases, shape = parts.references(obj, settings)
        plain = settings.to_dict() if hasattr(settings, "to_dict") else settings
        found = lattice.add_levels(world, camera, q, h, {k: window for k in giant}, giant, plain, shape, phases,
                                   lattice.placer(world, h))
        # Each level's faces in the view, as their boxes (corners from the camera, map units)
        in_view = {}
        for faces in found:
            if not len(faces.sizes):
                continue
            starts = np.concatenate([[0], np.cumsum(faces.sizes)[:-1]])
            lo = np.minimum.reduceat(faces.corners, starts, axis=0)
            hi = np.maximum.reduceat(faces.corners, starts, axis=0)
            seen = np.linalg.norm(np.maximum(np.maximum(lo, -hi), 0.0), axis=1) < clip_end
            if seen.any():
                boxes = in_view.setdefault(faces.level, ([], []))
                boxes[0].append(lo[seen])
                boxes[1].append(hi[seen])
        covered, why = set(), {}
        for level, (lows, highs) in in_view.items():
            lo, hi = np.concatenate(lows), np.concatenate(highs)
            rank = BY_RANK.setdefault(state.boundary - 1 - level, [0, 0])
            rank[1] += len(lo)
            FACES[1] += len(lo)
            built = state.exact.get(level)
            if built is None:
                why[level] = "none"
                continue
            reach = built.levels[level][0]
            offset, scale = lattice.transform(world, text, built)
            at = (camera - offset) / scale - built.center
            outgrown = (float(np.linalg.norm(at)) + clip_end / scale) / reach
            if outgrown <= 1.0:
                covered.add(level)
            else:
                why[level] = f"{outgrown:.2g}x"
            inside = int(((np.abs(at + lo / scale) <= reach).all(axis=1)
                          & (np.abs(at + hi / scale) <= reach).all(axis=1)).sum())
            rank[0] += inside
            FACES[0] += inside
        ROWS.append((t, len(in_view), len(covered)))
        print(f"COVER t={t:.2f}: {len(covered)} of {len(in_view)} giant levels in the view covered (left out "
              f"{[(k, why[k]) for k in sorted(why)]}), boundary {state.boundary}, h {h:.3g}, descent "
              f"{state.motion.descent:+.1f}", flush=True)


def report(out):
    if not ROWS:
        print("COVER_SUMMARY no samples")
        return
    needed = sum(n for _t, n, _c in ROWS)
    covered = sum(c for _t, _n, c in ROWS)
    print(f"COVER_SUMMARY {len(ROWS)} samples: {covered} of {needed} giant levels in the view covered "
          f"({100.0 * covered / max(needed, 1):.0f}%); {FACES[0]} of {FACES[1]} giant faces in the view in their "
          f"windows ({100.0 * FACES[0] / max(FACES[1], 1):.0f}%)")
    print("COVER_RANKS " + ", ".join(f"{rank}: {c}/{n}" for rank, (c, n) in sorted(BY_RANK.items())[:12]))
