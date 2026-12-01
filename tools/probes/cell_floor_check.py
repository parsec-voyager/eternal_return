"""Flight harness probe (tools/flight_sim.py --probe): a cells map's floor kept by the core (CellFloor, Rust:
cell_floor.rs; a core after 0.20.0) against the add-on's FloorTick, every tick. After the add-on's tick, the core's
is made from the same inputs (the map, the point below, camera, settings, the time, the builds finished since and when
they were collected, as the add-on's collect() saw them) and held to the bit: the same way (a start, or in flight),
the same decisions (what carry_out() was handed), the same records afterwards (each level drawn: object or not, world,
shown; the builds to write), and the same finish (each level placed where place_pushed() put it, the tint's level
and color, the push order). Then the host's part told to the core: the builds the add-on asked for or rated again
(its jobs), and at a start what it built and wrote here and now. CELLFLOOR lines at the end.

Fly --realtime (the worker threads building: the in-flight way)."""

import functools
import importlib
import struct
import time

import numpy as np

TOTAL = {"ticks": 0, "starts": 0, "flights": 0, "way_different": 0, "decided_different": 0, "records_different": 0,
         "jobs_different": 0, "finish_different": 0, "tinted": 0}
SHOWN = []
KEPT = {}       # id(floor state) -> (state, CellFloor)
TWINS = {}      # id(the add-on's Motion) -> (it, the core's Motion its floor's CellFloor was made with)
COSTS = {}      # id(its Costs) -> the same
IN_FLOOR = [False]      # within the floor's FloorTick._take() (its motion asked by the core's own tick)
NOW = {}        # this tick's: finished builds by obj name, runs by key, collect's clock, the way, places, tint


def bits(x):
    if isinstance(x, float):
        return ("f", struct.unpack("<Q", struct.pack("<d", x))[0])
    if isinstance(x, (list, tuple)):
        return tuple(bits(y) for y in x)
    if isinstance(x, np.ndarray):
        return bits(x.tolist())
    return x


def note(text):
    if len(SHOWN) < 10:
        SHOWN.append(text[:600])


def built(record):
    camera = None if record.camera is None else tuple(float(c) for c in record.camera)
    return (tuple(float(c) for c in record.center), camera, float(record.window), float(record.shown),
            bool(record.coarse), record.cover is not None, bool(record.empty), record.split_height, record.holds,
            record.urgent, 0 if record.sizes is None else len(record.sizes))


def setup(m):
    package = m.__name__.rpartition(".")[0]
    ss = importlib.import_module(package + ".surface_substitution")
    substitution = importlib.import_module(package + ".substitution")
    schedule = importlib.import_module(package + ".schedule")
    bg = importlib.import_module(package + ".background")
    native = ss._native
    if getattr(native, "CellFloor", None) is None:
        print("CELLFLOOR no core with CellFloor", flush=True)
        return

    def floor_of(obj, st, top):
        kept = KEPT.get(id(st))
        if kept is None or kept[0] is not st:
            motif = ss.motif_of(obj)
            kinds = []
            for kind, (polygons, counts) in motif.bars.items():
                polygons = np.ascontiguousarray(polygons, dtype=np.float64)
                kinds.append((int(kind), polygons.ravel(), int(polygons.shape[1]),
                              np.ascontiguousarray(counts, dtype=np.int64),
                              np.ascontiguousarray(motif.edges[kind], dtype=np.int64),
                              np.ascontiguousarray(motif.paints[kind], dtype=np.int64)))
            twin = native.Motion()
            TWINS[id(st.motion)] = (st.motion, twin)
            COSTS[id(st.motion.costs)] = (st.motion.costs, twin)
            kept = KEPT[id(st)] = (st, native.CellFloor(ss.corner_edges(top).tolist(), native.CellMotif(kinds), twin))
            return kept[1], True
        return kept[1], False

    def seed(floor, st):
        """A floor met after its first ticks (made at the file's load): the core's taken as the add-on's stands after
        this tick (its motion, records, jobs), and the giant levels' answers forgotten on both sides (the core's are
        new; the add-on's only cost asking again)"""
        motion = st.motion
        last = None
        if motion.last is not None:
            at, when, relative, h = motion.last
            last = (at.world_text, tuple(float(c) for c in at.center), float(when), tuple(float(c) for c in relative),
                    float(h))
        TWINS[id(motion)][1].seed(last, {k: float(v) for k, v in motion.latency.items()}, float(motion.descent),
                                  {k: float(v) for k, v in motion.costs.per.items()})
        resync(floor, st)
        st.giant, st.giant_walk = None, None

    def ask(tick, call):
        world, below = tick.world, tick.below
        top = world.topology
        f = below.face
        chart = top.chart
        core = None if chart.flat_cells else chart.core()
        the_map = (tick.text, world.core(), world.n, world.k, top.core_mesh(), core, f, int(top._sides[f]),
                   float(tick.faces.sigma[f]), below.base[0], below.base[1], (float(below.d[0]), float(below.d[1])),
                   float(below.height), tuple(float(c) for c in below.foot))
        if core is None:
            return call(the_map)
        return chart._core_ask(core, lambda: call(the_map))

    # What the add-on's tick saw and did, caught as it happens
    real_finished, real_ran = bg.finished, bg.ran

    @functools.wraps(real_finished)
    def finished(name):
        out = real_finished(name)
        NOW.setdefault("finished", {}).setdefault(name, []).extend(out)
        return out
    bg.finished = finished

    @functools.wraps(real_ran)
    def ran(key):
        out = real_ran(key)
        NOW.setdefault("ran", {})[key] = out
        return out
    bg.ran = ran

    real_collect = ss.collect

    @functools.wraps(real_collect)
    def collect(obj, st):
        real_time = ss.time

        class Clock:
            @staticmethod
            def perf_counter():
                t = real_time.perf_counter()
                NOW.setdefault("collected_at", t)
                return t
        ss.time = Clock
        try:
            return real_collect(obj, st)
        finally:
            ss.time = real_time
    ss.collect = collect

    real_take = ss.FloorTick._take

    def _take(self, obj, world, camera, below, clip_end, start):
        NOW.clear()
        self._probe_start = start
        IN_FLOOR[0] = True
        try:
            return real_take(self, obj, world, camera, below, clip_end, start)
        finally:
            IN_FLOOR[0] = False
    ss.FloorTick._take = _take

    # The map's motion asked by others (its 3D frames): the same of the core's, which the core's floor shares
    real_velocity, real_took, real_costs_took = schedule.Motion.velocity, schedule.Motion.took, schedule.Costs.took

    def velocity(self, world, text, point, h, now, transform):
        twin = TWINS.get(id(self))
        if twin is not None and twin[0] is self and not IN_FLOOR[0]:
            placed = None
            if self.last is not None and self.last[0].world_text != text:
                offset, scale = transform(world, text, self.last[0])
                placed = (tuple(float(c) for c in offset), float(scale))
            twin[1].velocity(text, tuple(float(c) for c in point), float(h), float(now), bg.enabled, placed)
        return real_velocity(self, world, text, point, h, now, transform)
    schedule.Motion.velocity = velocity

    def took(self, engine, seconds):
        twin = TWINS.get(id(self))
        if twin is not None and twin[0] is self and not IN_FLOOR[0]:
            twin[1].took(engine, float(seconds))
        return real_took(self, engine, seconds)
    schedule.Motion.took = took

    def costs_took(self, kind, seconds, units=1.0):
        twin = COSTS.get(id(self))
        if twin is not None and twin[0] is self and not IN_FLOOR[0]:
            twin[1].costs_took(kind, None if seconds is None else float(seconds), float(units))
        return real_costs_took(self, kind, seconds, units)
    schedule.Costs.took = costs_took

    real_carry_out = ss.FloorTick.carry_out

    def carry_out(self, actions, wanted, covered):
        NOW["decided"] = (actions, wanted, covered)
        return real_carry_out(self, actions, wanted, covered)
    ss.FloorTick.carry_out = carry_out

    real_decide_here = ss.FloorTick.decide_here

    def decide_here(self):
        out = real_decide_here(self)
        NOW["here"] = out
        return out
    ss.FloorTick.decide_here = decide_here

    real_place = ss.place_pushed

    @functools.wraps(real_place)
    def place_pushed(level_obj, center, scale):
        NOW.setdefault("places", []).append((level_obj.name, tuple(float(c) for c in center), float(scale)))
        return real_place(level_obj, center, scale)
    ss.place_pushed = place_pushed

    real_tint = ss.giant_tint

    @functools.wraps(real_tint)
    def giant_tint(obj, world, faces, below, st, top, foot, sight):
        color = real_tint(obj, world, faces, below, st, top, foot, sight)
        NOW["tint"] = (color, None if st.giant_walk is None else st.giant_walk[2])
        return color
    ss.giant_tint = giant_tint

    def jobs_of(st):
        return {d: (float(j[0]), float(j[1]), tuple(float(c) for c in j[2]), j[3], bool(j[4]), bool(j[5]))
                for d, j in st.jobs.items()}

    def records_of(st):
        drawn = [(d, level_obj is not None, r.world_text, float(r.shown)) for d, (level_obj, r) in sorted(st.drawn.items())]
        return drawn, sorted(st.ready)

    def resync(floor, st):
        """The core's records and jobs made the add-on's (a start's builds here and now; or after a difference)"""
        drawn, ready, jobs = floor.summary()
        for d, *_rest in drawn:
            floor.forget_drawn(d)
        for d in ready:
            floor.forget_ready(d)
        for d, (level_obj, r) in st.drawn.items():
            floor.set_drawn(d, level_obj is not None, r.world_text, built(r))
        for d, entry in st.ready.items():
            floor.set_ready(d, entry[1].world_text, built(entry[1]))
        for d, *_rest in jobs:
            floor.forget_job(d)
        for d, j in jobs_of(st).items():
            floor.submitted(d, *j)

    real_act = ss.FloorTick.act

    def act(self):
        real_act(self)
        if not self.faces.rule.name.startswith("cells"):
            return
        obj, st, world = self.obj, self.st, self.world
        floor, fresh = floor_of(obj, st, world.topology)
        if fresh:
            seed(floor, st)
            return
        TOTAL["ticks"] += 1
        settings = (float(ss.setting(obj, "focal")), 2.0 * float(ss.setting(obj, "half_width")),
                    float(ss.setting(obj, "outline")), self.radius, self.min_bar_px, self.sight,
                    [float(b) for b in self.settings["fade"]], float(substitution.FADE_STEPS), float(ss.FADE_STEPS))
        tunables = (ss.FADE_STEPS, substitution.FADE_STEPS, ss.FADE_HOLD, ss.INK, ss.URGENT_SHARE, schedule.REFRESH,
                    schedule.VIEW_REACH, schedule.URGENCY_TIME, ss.BUILD_SLACK, schedule.OVERBUILT, ss.SPLIT_FOLLOW,
                    ss.WRITE_FACES)
        done = []
        for key, result in NOW.get("finished", {}).get(obj.name, []):
            if result is bg.FAILED:
                done.append((key[1], None, None, None))
            else:
                record = result[1]
                done.append((key[1], record.world_text, built(record), NOW.get("ran", {}).get(key)))
        collected_at = NOW.get("collected_at", self.now)
        jobs_before = floor.summary()[2]
        got = ask(self, lambda the_map: floor.tick(the_map, tuple(float(c) for c in self.camera), settings, tunables,
                                                   self.now, collected_at, self._probe_start, bg.enabled, done))
        start = "here" in NOW
        TOTAL["starts" if start else "flights"] += 1
        if (got == "start") != start:
            TOTAL["way_different"] += 1
            note(f"t{TOTAL['ticks']} way: add-on {'start' if start else 'flight'}, core {got if got == 'start' else 'flight'}")
            resync(floor, st)
            return
        if start:
            resync(floor, st)
            wanted, covered = NOW["here"]
        else:
            want = NOW.get("decided")
            if bits(want) != bits(got):
                TOTAL["decided_different"] += 1
                if want is None:
                    note(f"t{TOTAL['ticks']} decided: add-on nothing, core {got}")
                else:
                    first = next((k for k, (a, b) in enumerate(zip(want[0], got[0])) if bits(a) != bits(b)), None)
                    if first is not None:
                        note(f"t{TOTAL['ticks']} action {first}: add-on {want[0][first]}, core {got[0][first]}")
                    else:
                        note(f"t{TOTAL['ticks']} {len(want[0])} actions against {len(got[0])}; wanted add-on {want[1]} "
                             f"core {got[1]}; covered {want[2]} {got[2]}")
            wanted, covered = got[1], got[2]
            # The core's records after its own actions, and its jobs before the host's asks are told
            drawn, ready, jobs = floor.summary()
            if bits((drawn, ready)) != bits(records_of(st)):
                TOTAL["records_different"] += 1
                note(f"t{TOTAL['ticks']} records: add-on {records_of(st)}, core {(drawn, ready)}")
                resync(floor, st)
            asked = {a[1] for a in (want[0] if want else []) if a[0] == "ask"}
            mine = {d for d, *_r in jobs}
            theirs = jobs_of(st)
            if mine - set(theirs) or (set(theirs) - mine) - asked:
                TOTAL["jobs_different"] += 1
                note(f"t{TOTAL['ticks']} jobs: add-on {sorted(theirs)}, core {sorted(mine)} (asked {sorted(asked)})")
            # The host's part: what each ask became
            kept = {d: (asked_at, priority, center, text, coarse, urgent) for d, asked_at, priority, center, text, coarse, urgent in floor.summary()[2]}
            for d in mine - set(theirs):
                floor.forget_job(d)
            for d, j in theirs.items():
                was = kept.get(d)
                if was is None or was[0] != j[0]:
                    floor.submitted(d, *j)
                elif was[1] != j[1] or was[5] != j[5]:
                    floor.rerated(d, j[1], j[5])
        places, tint, pushed = ask(self, lambda the_map: floor.finish(the_map, list(wanted), bool(covered)))
        level_names = {d: entry[0].name for d, entry in st.drawn.items() if entry[0] is not None}
        mine_places = [(level_names.get(d), center, scale) for d, center, scale in places]
        theirs_places = NOW.get("places", [])
        their_tint = NOW.get("tint")
        if their_tint is not None and their_tint[0] is not None:
            TOTAL["tinted"] += 1
        if tint is None:
            tint_same = their_tint is None or their_tint[0] is None
        else:
            source, (strip, paint) = tint
            color = ss.outline_color(obj) if strip else ss.paint_colors(obj, source, 1.0)[paint]
            tint_same = (their_tint is not None and their_tint[0] is not None and their_tint[1] == source
                         and np.array_equal(np.asarray(color), np.asarray(their_tint[0])))
        their_pushed = [d for d in sorted(st.drawn, reverse=True) if st.drawn[d][0] is not None]
        if bits(mine_places) != bits(theirs_places) or not tint_same or list(pushed) != their_pushed:
            TOTAL["finish_different"] += 1
            note(f"t{TOTAL['ticks']} finish: places add-on {theirs_places} core {mine_places}; tint add-on "
                 f"{their_tint} core {tint}; pushed add-on {their_pushed} core {pushed}")
    ss.FloorTick.act = act


def frame(t, number, m, scene):
    pass


def report(out):
    print("CELLFLOOR {ticks} ticks ({starts} starts, {flights} in flight), {way_different} ways, {decided_different} "
          "decisions, {records_different} records, {jobs_different} jobs, {finish_different} finishes different; "
          "{tinted} tinted".format(**TOTAL), flush=True)
    for line in SHOWN:
        print("CELLFLOOR " + line, flush=True)
