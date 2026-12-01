"""Flight harness probe (tools/flight_sim.py --probe): a floor's tick measured by the core (floor_measure(), Rust:
tick.rs; a core after 0.20.0) against the add-on's FloorTick._take(), every tick: from the same point below, camera,
velocity, wait and settings, the same level r, tile edge, bars' width, height, foot, speed, foot and camera ahead,
sight and sight ahead, finest, plain and drawable levels (drawable before the giant levels' edge moves it), and each
level's size, outline reach and fade steps from the drawable level to the finest, to the bit. MEASURE lines at the
end."""

import importlib
import math
import struct

TOTAL = {"ticks": 0, "different": 0, "skipped": 0}
FIELDS = {}     # name -> ticks it differed in
SHOWN = []


def bits(x):
    if isinstance(x, float):
        return ("f", struct.unpack("<Q", struct.pack("<d", x))[0])
    if isinstance(x, (list, tuple)):
        return tuple(bits(y) for y in x)
    return x


def setup(m):
    package = m.__name__.rpartition(".")[0]
    ss = importlib.import_module(package + ".surface_substitution")
    substitution = importlib.import_module(package + ".substitution")
    native = ss._native
    if getattr(native, "floor_measure", None) is None:
        print("MEASURE no core with floor_measure", flush=True)
        return
    real_take = ss.FloorTick._take

    def _take(self, obj, world, camera, below, clip_end, start):
        out = real_take(self, obj, world, camera, below, clip_end, start)
        if not hasattr(self, "fade_steps"):
            TOTAL["skipped"] += 1
            return out
        top = world.topology
        mesh = top.core_mesh()
        if mesh is None:
            TOTAL["skipped"] += 1
            return out
        rule = self.faces.rule
        shrink = rule.k if rule.name.startswith("cells") else rule.name
        under = (int(below.face), int(below.base[0]), int(below.base[1]), (float(below.d[0]), float(below.d[1])),
                 float(below.height), tuple(float(c) for c in below.foot))
        settings = (float(ss.setting(obj, "focal")), 2.0 * float(ss.setting(obj, "half_width")),
                    float(ss.setting(obj, "outline")), self.radius, self.min_bar_px, self.sight,
                    [float(b) for b in self.settings["fade"]], float(substitution.FADE_STEPS), float(ss.FADE_STEPS))
        got = native.floor_measure(mesh, ss.corner_edges(top).tolist(), world.N, world.n, world.rho, shrink, under,
                                   tuple(float(c) for c in camera), tuple(float(c) for c in self.velocity),
                                   float(self.flown), float(self.st.motion.descent), settings, self.drawable)
        (r, tile0, px0, height, foot, speed, foot_soon, camera_soon), (sight, sight_ahead, finest, plain, drawable), \
            (shrinks, outlines, fades) = got
        log_level = lambda x: math.log(max(x, 1e-300)) / rule.log_loop
        drawable_before = min(self.plain, max(0, self.r + math.ceil(log_level(self.tile0 / (ss.GIANT * self.sight)))))
        levels = range(self.drawable, self.finest + 1)
        want = {"r": self.r, "tile0": self.tile0, "px0": self.px0, "height": self.height, "foot": self.foot_now,
                "speed": self.speed, "foot_soon": self.foot_soon, "camera_soon": self.camera_soon, "sight": self.sight,
                "sight_ahead": self.sight_ahead, "finest": self.finest, "plain": self.plain,
                "drawable": drawable_before, "shrink": [self.shrink(d) for d in levels],
                "outline_within": [self.outline_within(d) for d in levels],
                "fade_steps": [self.fade_steps(d) for d in levels]}
        mine = {"r": r, "tile0": tile0, "px0": px0, "height": height, "foot": foot, "speed": speed,
                "foot_soon": foot_soon, "camera_soon": camera_soon, "sight": sight, "sight_ahead": sight_ahead,
                "finest": finest, "plain": plain, "drawable": drawable, "shrink": shrinks, "outline_within": outlines,
                "fade_steps": fades}
        TOTAL["ticks"] += 1
        wrong = [name for name in want if bits(want[name]) != bits(mine[name])]
        if wrong:
            TOTAL["different"] += 1
            for name in wrong:
                FIELDS[name] = FIELDS.get(name, 0) + 1
            if len(SHOWN) < 8:
                SHOWN.append("; ".join(f"{name}: add-on {want[name]!r}, core {mine[name]!r}" for name in wrong)[:500])
        return out
    ss.FloorTick._take = _take


def frame(t, number, m, scene):
    pass


def report(out):
    print(f"MEASURE {TOTAL['ticks']} ticks, {TOTAL['different']} different, {TOTAL['skipped']} skipped; by field "
          f"{FIELDS}", flush=True)
    for line in SHOWN:
        print("MEASURE " + line, flush=True)
