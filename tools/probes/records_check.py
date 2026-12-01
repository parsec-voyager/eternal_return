"""Flight harness probe (tools/flight_sim.py --probe): the floor's records kept by the core (FloorRecords, Rust:
records.rs; a core after 0.20.0) against the add-on's, every tick in flight. Each record is sent once, in its own
world's map units with the world's text, and again only when it's another record, shows another share of its colors,
or has an object where it hadn't or none where it had; the core places them in today's map (FloorRecords.placed()),
held to the bit against given_record(), and decides the tick from them (FloorRecords.decide()), held to the bit
against floor_decide() on the records handed over afresh: the same actions, levels wanted and cover. RECORDS lines at
the end: ticks, records placed, records sent, ticks or records different, the first few differences.

Fly --realtime (the worker threads building: act()'s in-flight way)."""

import importlib
import struct

TOTAL = {"ticks": 0, "placed": 0, "sent": 0, "records_different": 0, "ticks_different": 0}
SHOWN = []
KEPT = {}       # id(floor state) -> (FloorRecords, {d: (record, shown, has_object)}, {d: record})


def bits(x):
    """x with every float as its 64 bits (NaN's too), for comparing to the bit"""
    if isinstance(x, float):
        return ("f", struct.unpack("<Q", struct.pack("<d", x))[0])
    if isinstance(x, (list, tuple)):
        return tuple(bits(y) for y in x)
    return x


def built(record):
    """A record as the core keeps it: given_record()'s tuple without the scale, its center and camera unplaced"""
    camera = None if record.camera is None else tuple(float(c) for c in record.camera)
    return (tuple(float(c) for c in record.center), camera, float(record.window), float(record.shown),
            bool(record.coarse), record.cover is not None, bool(record.empty), record.split_height, record.holds,
            record.urgent, 0 if record.sizes is None else len(record.sizes))


def note(text):
    if len(SHOWN) < 8:
        SHOWN.append(text)


def setup(m):
    package = m.__name__.rpartition(".")[0]
    ss = importlib.import_module(package + ".surface_substitution")
    bg = importlib.import_module(package + ".background")
    native = ss._native
    if getattr(native, "FloorRecords", None) is None:
        print("RECORDS no core with FloorRecords", flush=True)
        return
    real_act = ss.FloorTick.act

    def synced(tick):
        st = tick.st
        kept = KEPT.get(id(st))
        if kept is None or kept[3] is not st:
            kept = KEPT[id(st)] = (native.FloorRecords(), {}, {}, st)
        records, drawn, ready, _st = kept
        for d in [d for d in drawn if d not in st.drawn]:
            records.forget_drawn(d)
            del drawn[d]
        for d, (level_obj, r) in st.drawn.items():
            seen = (r, r.shown, level_obj is not None)
            was = drawn.get(d)
            if was is None or was[0] is not r or was[1:] != seen[1:]:
                records.set_drawn(d, seen[2], r.world_text, built(r))
                drawn[d] = seen
                TOTAL["sent"] += 1
        for d in [d for d in ready if d not in st.ready]:
            records.forget_ready(d)
            del ready[d]
        for d, entry in st.ready.items():
            r = entry[1]
            if ready.get(d) is not r:
                records.set_ready(d, r.world_text, built(r))
                ready[d] = r
                TOTAL["sent"] += 1
        return records

    def ask(tick, call):
        """call(here, mesh, chart) on today's world, the chart's needs met first (a smooth chart's)"""
        world = tick.world
        top = world.topology
        here, mesh, chart = world.core(), top.core_mesh(), top.chart
        if chart.flat_cells:
            return call(here, mesh, None)
        core = chart.core()
        return chart._core_ask(core, lambda: call(here, mesh, core))

    def act(self):
        if not self.first and bg.enabled:
            tick, tunables, drawn, ready, jobs = self.given()
            whole = native.floor_decide(tick, tunables, drawn, ready, jobs)
            records = synced(self)
            world, text = self.world, self.text
            got_drawn, got_ready = ask(self, lambda here, mesh, chart: records.placed(text, here, mesh, chart, world.k))
            want = [(d, has, r) for d, has, r in drawn] + [(d, None, r) for d, r in ready]
            got = ([(d, has, (*r[0], *r[1])) for d, has, r in got_drawn]
                   + [(d, None, (*r[0], *r[1])) for d, r in got_ready])
            want.sort(key=lambda x: (x[1] is None, x[0]))
            TOTAL["ticks"] += 1
            TOTAL["placed"] += len(got)
            if bits(want) != bits(got):
                TOTAL["records_different"] += 1
                for w, g in zip(want, got):
                    if bits(w) != bits(g):
                        note(f"t{TOTAL['ticks']} record {w[0]}: add-on {w[2]}, core {g[2]}")
                        break
                else:
                    note(f"t{TOTAL['ticks']} {len(want)} records against {len(got)}")
            kept = ask(self, lambda here, mesh, chart: records.decide(text, here, mesh, chart, world.k, tick,
                                                                      tunables, jobs))
            if bits(whole) != bits(kept):
                TOTAL["ticks_different"] += 1
                note(f"t{TOTAL['ticks']} decided: add-on {whole}, core {kept}"[:600])
        return real_act(self)
    ss.FloorTick.act = act


def frame(t, number, m, scene):
    pass


def report(out):
    print("RECORDS {ticks} ticks, {placed} records placed, {sent} sent, {records_different} ticks' records different,"
          " {ticks_different} ticks decided differently".format(**TOTAL), flush=True)
    for line in SHOWN:
        print("RECORDS " + line, flush=True)
