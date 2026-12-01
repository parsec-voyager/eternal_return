"""A cells map's giant levels (the add-on's giant_answer(), the giant levels' edge of FloorTick._take() and
giant_tint()) by the core (CellGiants, Rust: giants.rs) against the add-on's own, on recorded cells maps' meshes made
deep worlds (k = 2 and 3, 30 to 300 levels): random walks of the foot, the point below and the sight (some steps a
hundredth of a sight, some three sights), the drawable level and the levels drawn, and every so often a loop to another
world (the foot carried over as surface.transform() places it, the kept answers and walk placed anew). Each step the
edge, the tint (its piece and the level it's from) and a level's answer (its piece and how far past the sight its
nearest edge is) to the bit. A flight's edges seldom move: this is their coverage.
    <Blender's python> -I tools/checks/giants.py --core <folder> <recordings folder> ...
--core: where an eternal_return_core wheel with CellGiants is unpacked. PASS or FAIL at the end.
"""

import copy
import importlib
import math
import os
import pickle
import random
import struct
import sys
import threading
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"
STEPS = 80          # a walk's steps
LOOP_EVERY = 20     # steps between loops


def bits(x):
    if isinstance(x, float):
        return ("f", struct.unpack("<Q", struct.pack("<d", x))[0])
    if isinstance(x, (list, tuple)):
        return tuple(bits(y) for y in x)
    return x


class State:
    """What giant_answer() and giant_tint() keep on a floor's state"""
    def __init__(self):
        self.giant, self.giant_walk, self.levels, self.lock = None, None, {}, threading.Lock()


def main():
    arguments = sys.argv[1:]
    if arguments[:1] == ["--core"]:
        sys.path.insert(0, arguments[1])
        arguments = arguments[2:]
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    background = importlib.import_module(PACKAGE + ".background")
    surface = importlib.import_module(PACKAGE + ".surface")
    cells = importlib.import_module(PACKAGE + ".surface_cells")
    ss = importlib.import_module(PACKAGE + ".surface_substitution")
    native = surface._native
    if getattr(native, "CellGiants", None) is None:
        print("FAIL (no core with CellGiants: --core)")
        return 1
    rng = random.Random(5)
    motif_now = [None]
    # The piece itself, not its color (no Blender object here): the core answers with the piece too
    ss.inside_cell = lambda obj, world, faces, below, d: cells.inside(world, faces, below, d, motif_now[0])
    total = {"steps": 0, "edge_moved": 0, "tinted": 0, "found": 0, "loops": 0, "different": 0}
    shown = []

    def core_motif(motif):
        kinds = []
        for kind, (polygons, counts) in motif.bars.items():
            polygons = np.ascontiguousarray(polygons, dtype=np.float64)
            kinds.append((int(kind), polygons.ravel(), int(polygons.shape[1]),
                          np.ascontiguousarray(counts, dtype=np.int64),
                          np.ascontiguousarray(motif.edges[kind], dtype=np.int64),
                          np.ascontiguousarray(motif.paints[kind], dtype=np.int64)))
        return native.CellMotif(kinds)

    def ask(world, faces, below, foot, sight, motif, call):
        top = world.topology
        f = below.face
        chart = top.chart
        core = None if chart.flat_cells else chart.core()
        here = (world.text(), world.core(), world.n, world.k, top.core_mesh(), core, f, int(top._sides[f]),
                float(faces.sigma[f]), below.base[0], below.base[1], (float(below.d[0]), float(below.d[1])),
                tuple(float(c) for c in foot), float(sight), motif)
        if core is None:
            return call(here)
        return chart._core_ask(core, lambda: call(here))

    def edge_here(world, faces, below, st, drawable, foot, sight, drawn):
        """The edge loop of FloorTick._take(), for a periodic map"""
        for _ in range(ss.EDGE_LEVELS if world.n >= ss.FLOAT_N else 0):
            d = drawable - 1
            if d < 0:
                break
            _found, left = ss.giant_answer(None, world, faces, below, st, d, foot, sight, [None])
            if left > (ss.EDGE_KEEP if d in drawn else ss.EDGE_DRAW) * sight:
                break
            drawable = d
        return drawable

    def differ(text):
        total["different"] += 1
        if len(shown) < 10:
            shown.append(text)

    def make_world(top, k, n, f):
        N = k ** n
        if top._sides[f] == 4:
            I, J = rng.randint(1, N - 1), rng.randint(1, N - 1)
        else:
            I = rng.randint(1, N - 2)
            J = rng.randint(1, N - 1 - I)
        return surface.World(n, (surface.FACE, f, I, J), rho, top, k)

    for folder in arguments:
        for name in sorted(os.listdir(folder)):
            if name.startswith("shared_"):
                with open(os.path.join(folder, name), "rb") as f:
                    key, module, cls, data = pickle.load(f)
                background.share(getattr(importlib.import_module(f"{PACKAGE}.{module}"), cls).from_shared(data), key)
        names = [n for n in sorted(os.listdir(folder)) if "built_from_cells" in n]
        if not names:
            continue
        with open(os.path.join(folder, names[len(names) // 2]), "rb") as f:
            record = pickle.load(f)
        args = background.loads(record["call"])[1]
        world0, faces0, motifs, below0 = args[0], args[1], args[3], args[-1]
        top, rho = world0.topology, world0.rho
        for k, n in ((2, 30), (2, 300), (3, 40), (3, 200)):
            faces = copy.copy(faces0)
            faces.rule = cells.CellRule(k)
            motif_now[0] = motifs[0]
            motif = core_motif(motifs[0])
            st, giants = State(), native.CellGiants()
            world = make_world(top, k, n, rng.randrange(len(top._sides)))
            below = copy.copy(below0)
            below.world, below.n, below.face = world, world.n, world.face
            below.base, below.d = (world.U, world.V), np.zeros(2)
            foot = np.zeros(3)
            unit = rho * float(k) ** min(n, 300) * float(faces.sigma[world.face])
            for step in range(STEPS):
                if step and step % LOOP_EVERY == 0:
                    # A loop: another world, a level finer or coarser or the same, the foot carried over
                    old = world.text()
                    world = make_world(top, k, max(ss.FLOAT_N, world.n + rng.choice((-1, 0, 1))), below.face)
                    offset, scale = surface.transform(world, world.text(), types.SimpleNamespace(world_text=old,
                                                                                               transform=None))
                    foot = offset + scale * foot
                    unit *= scale
                    below = copy.copy(below)
                    below.world, below.n = world, world.n
                    total["loops"] += 1
                # The point below: a step across the face's cells of some level, or another face
                below = copy.copy(below)
                N = world.N
                if rng.random() < 0.1:
                    below.face = rng.randrange(len(top._sides))
                step_cells = world.k ** rng.randint(0, world.n)
                I = min(max(below.base[0] + rng.randint(-1, 1) * step_cells, 0), N)
                J = min(max(below.base[1] + rng.randint(-1, 1) * step_cells, 0), N)
                if top._sides[below.face] == 3 and I + J > N:
                    I, J = N // 3, N // 3
                below.base = (I, J)
                below.d = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)])
                sight = unit * float(k) ** -rng.uniform(0.0, min(world.n, 60))
                foot = foot + np.array([rng.gauss(0, 1) for _ in range(3)]) * sight * rng.choice((0.01, 0.3, 1.0, 3.0))
                drawable = rng.randint(0, world.n)
                drawn = {d for d in range(max(drawable - 3, 0), drawable + 1) if rng.random() < 0.5}
                want = edge_here(world, faces, below, st, drawable, foot, sight, drawn)
                got = ask(world, faces, below, foot, sight, motif, lambda here: giants.edge(here, drawable, sorted(drawn)))
                total["steps"] += 1
                total["edge_moved"] += want != drawable
                if want != got:
                    differ(f"edge k {k} n {world.n} step {step} from {drawable}: add-on {want}, core {got}")
                top_level = rng.randint(1, world.n)
                found = ss.giant_tint(None, world, faces, below, st, top_level, foot, sight)
                got = ask(world, faces, below, foot, sight, motif, lambda here: giants.tint(here, top_level))
                source = None if st.giant_walk is None else st.giant_walk[2]
                want = None if found is None else (source, (bool(found[0]), int(found[1])))
                total["tinted"] += found is not None
                if bits(want) != bits(got):
                    differ(f"tint k {k} n {world.n} step {step} top {top_level}: add-on {want}, core {got}")
                d = rng.randint(0, world.n)
                found, left = ss.giant_answer(None, world, faces, below, st, d, foot, sight, [None])
                want = (None if found is None else (bool(found[0]), int(found[1])), float(left))
                got = ask(world, faces, below, foot, sight, motif, lambda here: giants.answer(here, d))
                total["found"] += found is not None
                if bits(want) != bits(tuple(got)):
                    differ(f"answer k {k} n {world.n} step {step} level {d}: add-on {want}, core {got}")
    print("{steps} steps, {edge_moved} edges moved, {tinted} tints found, {found} answers found a piece, {loops} loops, "
          "{different} different".format(**total))
    for line in shown:
        print("  " + line)
    ok = total["steps"] and not total["different"]
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
