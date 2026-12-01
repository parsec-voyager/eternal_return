"""Flight harness probe (tools/flight_sim.py --probe): a cells map's giant levels kept by the core (CellGiants, Rust:
giants.rs; a core after 0.20.0) against the add-on's, every tick: fed the same calls (the giant levels' edge in
FloorTick._take(), giant_tint() in finish()), the same drawable level after the edge, and the same tint (the level its
piece is from, and its color as the add-on colors that piece). GIANTS lines at the end: ticks, edges that moved the
drawable level, tints asked and found, differences."""

import functools
import importlib
import math

import numpy as np

TOTAL = {"ticks": 0, "edge_moved": 0, "edge_different": 0, "tints": 0, "tinted": 0, "tint_different": 0}
SHOWN = []
KEPT = {}       # id(floor state) -> (state, CellGiants)
MOTIFS = {}     # id(motif) -> (motif, CellMotif)


def note(text):
    if len(SHOWN) < 8:
        SHOWN.append(text)


def setup(m):
    package = m.__name__.rpartition(".")[0]
    ss = importlib.import_module(package + ".surface_substitution")
    native = ss._native
    if getattr(native, "CellGiants", None) is None:
        print("GIANTS no core with CellGiants", flush=True)
        return

    def giants_of(st):
        kept = KEPT.get(id(st))
        if kept is None or kept[0] is not st:
            kept = KEPT[id(st)] = (st, native.CellGiants())
        return kept[1]

    def core_motif(motif):
        kept = MOTIFS.get(id(motif))
        if kept is None or kept[0] is not motif:
            kinds = []
            for kind, (polygons, counts) in motif.bars.items():
                polygons = np.ascontiguousarray(polygons, dtype=np.float64)
                kinds.append((int(kind), polygons.ravel(), int(polygons.shape[1]),
                              np.ascontiguousarray(counts, dtype=np.int64),
                              np.ascontiguousarray(motif.edges[kind], dtype=np.int64),
                              np.ascontiguousarray(motif.paints[kind], dtype=np.int64)))
            kept = MOTIFS[id(motif)] = (motif, native.CellMotif(kinds))
        return kept[1]

    def ask(obj, world, faces, below, foot, sight, call):
        """call(here) with the tick's here (CellGiants' docstring), the chart's needs met first"""
        top = world.topology
        f = below.face
        chart = top.chart
        core = None if chart.flat_cells else chart.core()
        here = (world.text(), world.core(), world.n, world.k, top.core_mesh(), core, f, int(top._sides[f]),
                float(faces.sigma[f]), below.base[0], below.base[1], (float(below.d[0]), float(below.d[1])),
                tuple(float(c) for c in foot), float(sight), core_motif(ss.motif_of(obj)))
        if core is None:
            return call(here)
        return chart._core_ask(core, lambda: call(here))

    def cells(faces):
        return faces.rule.name.startswith("cells")

    real_take = ss.FloorTick._take

    def _take(self, obj, world, camera, below, clip_end, start):
        out = real_take(self, obj, world, camera, below, clip_end, start)
        if not hasattr(self, "fade_steps") or not cells(self.faces):
            return out
        rule = self.faces.rule
        log_level = lambda x: math.log(max(x, 1e-300)) / rule.log_loop
        before = min(self.plain, max(0, self.r + math.ceil(log_level(self.tile0 / (ss.GIANT * self.sight)))))
        giants = giants_of(self.st)
        got = ask(obj, world, self.faces, below, self.foot, self.sight,
                  lambda here: giants.edge(here, before, list(self.st.drawn)))
        TOTAL["ticks"] += 1
        TOTAL["edge_moved"] += self.drawable != before
        if got != self.drawable:
            TOTAL["edge_different"] += 1
            note(f"edge: n {world.n} from {before}: add-on {self.drawable}, core {got}")
        return out
    ss.FloorTick._take = _take

    real_tint = ss.giant_tint

    @functools.wraps(real_tint)
    def giant_tint(obj, world, faces, below, st, top, foot, sight):
        color = real_tint(obj, world, faces, below, st, top, foot, sight)
        if not cells(faces):
            return color
        got = ask(obj, world, faces, below, foot, sight, lambda here: giants_of(st).tint(here, top))
        TOTAL["tints"] += 1
        TOTAL["tinted"] += color is not None
        if got is None:
            same = color is None
        else:
            source, (strip, paint) = got
            mine = ss.outline_color(obj) if strip else ss.paint_colors(obj, source, 1.0)[paint]
            walk = st.giant_walk
            same = (color is not None and np.array_equal(np.asarray(mine), np.asarray(color))
                    and walk is not None and walk[2] == source)
        if not same:
            TOTAL["tint_different"] += 1
            note(f"tint: n {world.n} top {top}: add-on {color} from {None if st.giant_walk is None else st.giant_walk[2]}"
                 f", core {got}")
        return color
    ss.giant_tint = giant_tint


def frame(t, number, m, scene):
    pass


def report(out):
    print("GIANTS {ticks} ticks, {edge_moved} edges moved, {edge_different} edges different, {tints} tints "
          "({tinted} found), {tint_different} tints different".format(**TOTAL), flush=True)
    for line in SHOWN:
        print("GIANTS " + line, flush=True)
