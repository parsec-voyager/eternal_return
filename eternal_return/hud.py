"""The drone's HUD: what it shows (DroneHUD, the scene's settings), and its shapes and text, worked out here once for
every way it's shown. hud_draw.py draws them in the viewport looking through the drone camera.

They're in the HUD's space: x right, y up, z ahead of the camera, in HUD units, 0.1 of which ahead is the camera's
clip start, whatever the drone's scale, so the HUD sits just past the lens clip and is as big on screen at any scale:
- the ring round the view's center, and the crosshairs in it (off unless asked for)
- the gimbals: a square under the ring for each stick, a dot in it where the stick is, with Gimbal Values, the
  sticks' positions in percent next to them (axes 0-3 as the controller reads them, read_gimbal_inputs(): a radio's
  AETR, a gamepad's mapped the same way, so the left square is throttle up and yaw across, the right pitch and roll),
  and with Deadzones, the stick positions the deadzone of the control on each axis takes in, shaded
  (deadzone_band())
- the readouts, bottom right: Altitude, Speed, Scale and Scale Speed, measured by the flight (odometer.py), written
  out by readouts.py, and Date and Time, this machine's clock
- and drawn by hud_draw.py from their own modules, the horizon (horizon.py) and velocity marker (velocity.py).

A recording keeps what the HUD showed on each frame (recorded(), physics.Recording.key_hud()), so its replay shows the
same HUD, played back or rendered (replay()).
"""
import math
import time

import bpy
import numpy as np

from . import physics
from . import readouts

# HUD units ahead of the camera of its clip start
CLIP_START_DEPTH = 0.1
# Where the ring, crosshairs and gimbals are: a little past the clip start, which right at it cut them off now and then
# (they flickered); in front of the velocity marker and horizon (velocity.DEPTH, horizon.DEPTH). The deadzones and the
# gimbals' lines and dots on their squares, a little nearer still.
SHAPE_DEPTH = 0.1008
BAND_DEPTH = 0.1007
MARK_DEPTH = 0.1006

RING_RADIUS = 0.01
# Lines' thicknesses are given by half, as the old HUD's tubes' radii were
RING_TUBE = 0.0008
RING_SEGMENTS = 96
# The crosshairs: four spikes from the center, as wide as this at their tips
CROSSHAIR_LENGTH = 0.0065
CROSSHAIR_TIP_WIDTH = 0.00172
# The gimbals' squares: their centers (the left one's; the right one mirrors it) and half their side
GIMBAL_CENTER = (-0.0227, -0.0385)
GIMBAL_HALF = 0.0108
# The square's middle lines, and the dot's outline
GIMBAL_LINE = 0.00019
GIMBAL_DOT_HALF = 0.00125
# The values' letters, and how far from their square
VALUE_SIZE = 0.0065
VALUE_GAP = 0.0014
# The readouts: right-aligned on x, the first one's baseline at y, each next one a line further down
READOUTS_RIGHT = 0.17
READOUTS_TOP = -0.0709
READOUTS_LINE = -0.0092
READOUTS_SIZE = 0.0070854
TEXT_DEPTH = 0.101

# The readouts, top to bottom, by their settings
LINES = (("Altitude", "altitude"), ("Speed", "speed"), ("Scale", "scale"), ("Scale Speed", "scale_speed"),
         ("Date and Time", "date_time"))
# The controls a stick axis can be mapped to (controls.py's control_axes), and those that go one way only,
# from 0 (controls.convert())
CONTROLS = ("throttle", "yaw", "pitch", "roll", "scale", "zoom", "orbit", "click", "camera", "lens_clip", "brake")
UNIDIRECTIONAL = ("throttle", "orbit", "click", "brake")
# How a recording keys a readout it didn't have (unread), and a length or speed of 0 (log10 None)
UNREAD = -1.0e30
ZERO = -1.0e20

# What the HUD shows: the sticks' positions (axes 0-3, -1 to 1), the readouts' numbers as the flight measured them
# (set_readings()), and their text by LINES name. Kept after a flight.
axes = (0.0, 0.0, 0.0, 0.0)
readings = {}
lines = {}
# The controller's axis each gimbal axis shows, and its sign there, as the last flight read them
# (gamepad.gimbal_axes()): a radio's own axes 0-3, a gamepad's sticks wherever SDL's mapping has them
gimbal_axes = ((0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0))


def tag_redraw(_settings=None, context=None):
    """Draw the HUD again in every 3D view: a setting or value changed with nothing else redrawing them"""
    for window in getattr(bpy.context.window_manager, "windows", ()):
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


# The HUD's strength with Translucent on (the Godot host's hud.gd's OPACITY)
OPACITY = 0.5


class DroneHUD(bpy.types.PropertyGroup):
    """The HUD's switches, the scene's"""
    crosshairs: bpy.props.BoolProperty(name="Crosshairs", description="Crosshairs in the ring", default=False,
                                       update=tag_redraw)
    ring: bpy.props.BoolProperty(name="Ring", description="A ring round the view's center", default=True,
                                 update=tag_redraw)
    gimbals: bpy.props.BoolProperty(name="Gimbals", description="Where the controller's sticks are", default=True,
                                    update=tag_redraw)
    gimbal_values: bpy.props.BoolProperty(name="Gimbal Values", description="The sticks' positions, in percent",
                                          default=True, update=tag_redraw)
    deadzones: bpy.props.BoolProperty(name="Deadzones", description="Shade each stick's deadzone on the gimbals",
                                      default=False, update=tag_redraw)
    altitude: bpy.props.BoolProperty(name="Altitude", description="The drone's height over its ground, in meters",
                                     default=True, update=tag_redraw)
    speed: bpy.props.BoolProperty(name="Speed", description="The drone's speed, in meters a second", default=True,
                                  update=tag_redraw)
    scale: bpy.props.BoolProperty(name="Scale", description="The drone's scale", default=True, update=tag_redraw)
    scale_speed: bpy.props.BoolProperty(name="Scale Speed", description="How fast the drone's scale changes",
                                        default=False, update=tag_redraw)
    date_time: bpy.props.BoolProperty(
        name="Date and Time", description="This machine's clock: the date, the day of the week and the time, as "
                                          "YYYY-MM-DD Wed HH:MM:SS, last among the readouts", default=False, update=tag_redraw)
    orbit_pivot: bpy.props.BoolProperty(
        name="Orbit Pivot", description="While orbit is on with something selected, a mark on the point the drone "
                                        "turns about: a bullseye, where the horizon's dots are plain",
        default=True, update=tag_redraw)
    translucent: bpy.props.BoolProperty(
        name="Translucent", description="Every part of the HUD see-through, half as strong, so the map shows through "
                                        "it", default=False, update=tag_redraw)     # (not In Renders' objects)
    in_renders: bpy.props.BoolProperty(
        name="In Renders", description="Show the HUD in renders through the drone camera too, as objects under it "
                                       "(a recorded flight's HUD frame by frame). Locks the interface while rendering",
        default=False, update=lambda settings, context: in_renders_changed(settings.id_data))


def in_renders_changed(scene):
    from . import hud_render
    hud_render.in_renders_changed(scene)


def clock():
    """This machine's date and time, local, as YYYY-MM-DD Www HH:MM:SS, the day of the week (Wed) between the date and
    the time (the Date and Time readout: not a reading of the flight, so it's read as the HUD is drawn, and not
    recorded with it). The day by name here, not strftime's %a, which follows the locale"""
    now = time.localtime()
    return time.strftime("%Y-%m-%d ", now) + ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[now.tm_wday] + \
        time.strftime(" %H:%M:%S", now)


def shown_lines(scene):
    """The readouts the scene's switches show, by LINES name"""
    settings = scene.drone_hud
    return [name for name, prop in LINES if getattr(settings, prop)]


def set_readings(values):
    """Show the flight's readouts, by LINES name: Altitude as (log10 meters, or None at 0, sign), Speed as log10
    meters a second (None at 0), Scale and Scale Speed as log10 of the scale and of its change a second"""
    global readings, lines
    if values == readings:
        return
    readings = dict(values)
    texts = {}
    if "Altitude" in values:
        altitude, sign = values["Altitude"]
        texts["Altitude"] = "Altitude: " + readouts.length(altitude, sign=sign)
    if "Speed" in values:
        texts["Speed"] = "Speed: " + readouts.length(values["Speed"], "m/s")
    if "Scale" in values:
        texts["Scale"] = "Scale: " + readouts.factor(values["Scale"])
    if "Scale Speed" in values:
        texts["Scale Speed"] = "Scale Speed: " + readouts.factor(values["Scale Speed"], "x/s")
    lines = texts
    tag_redraw()


def recorded():
    """What the HUD shows, as a recording keys it (physics.HUD_CHANNELS)"""
    def number(name):
        if name not in readings:
            return UNREAD
        return ZERO if readings[name] is None else readings[name]
    altitude, sign = readings.get("Altitude", (UNREAD, 1.0))
    return {"hud_axes": axes, "hud_altitude": (ZERO if altitude is None else altitude, sign),
            "hud_speed": (number("Speed"),), "hud_scale": (number("Scale"),),
            "hud_scale_speed": (number("Scale Speed"),)}


def show_recorded(values):
    """Show what a recording keyed (recorded())"""
    def number(value):
        return None if value <= ZERO / 10.0 else value
    shown = {}
    altitude, sign = values["hud_altitude"]
    if altitude > UNREAD / 10.0:
        shown["Altitude"] = (number(altitude), 1.0 if sign >= 0.0 else -1.0)
    for name, channel in (("Speed", "hud_speed"), ("Scale", "hud_scale"), ("Scale Speed", "hud_scale_speed")):
        if values[channel][0] > UNREAD / 10.0:
            shown[name] = number(values[channel][0])
    set_axes(values["hud_axes"])
    set_readings(shown)


def replay(scene):
    """Show what the HUD showed at the scene's current frame of the Drone's recording, while not flying (as
    physics.replay() shows the drone), held before its start and after its end"""
    if physics.is_flying():
        return
    drone_rig = getattr(scene, "drone_rig", None)
    drone_obj = drone_rig.drone if drone_rig else None
    take = physics.Recording.of(drone_obj) if drone_obj else None
    if take is None:
        return
    values = take.hud_at(min(max(scene.frame_current, take.start_frame + 1), take.end_frame()))
    if values is not None:
        show_recorded(values)


@bpy.app.handlers.persistent
def replay_handler(scene, depsgraph=None):
    replay(scene)


def set_axes(values):
    global axes
    values = tuple(float(value) for value in values)
    if values != axes:
        axes = values
        tag_redraw()


def gimbal_controls(scene):
    """The control mapped to the controller axis each gimbal axis (0-3) shows, with its sign there, as
    (control or None, sign)"""
    mapping = scene.control_axes
    return tuple((next((control for control in CONTROLS if getattr(mapping, control) == str(axis)), None), sign)
                 for axis, sign in gimbal_axes)


def deadzone_band(scene, control, sign=1.0):
    """The stick positions (-1 to 1, times sign) control's deadzone takes in, as (low, high), or None without one.
    As the controls apply it (controls.convert(), the core's sticks): about the center, but
    for a one-way control on the whole stick (not centered; a throttle not in 3D), which goes from 0 at one end, so its
    deadzone is there."""
    if control is None:
        return None
    controls = scene.control_settings
    deadzone = min(getattr(controls, f"{control}_deadzone") / 100.0, 1.0)
    if deadzone <= 0.0:
        return None
    whole_stick = (control in UNIDIRECTIONAL and not getattr(controls, f"{control}_centered")
                   and not (control == "throttle" and controls.flight_mode == "3D"))
    if whole_stick:
        edge = 2.0 * deadzone - 1.0
        low, high = (-edge, 1.0) if getattr(controls, f"{control}_invert") else (-1.0, edge)
    else:
        low, high = -deadzone, deadzone
    return (low, high) if sign > 0.0 else (-high, -low)


def square(center, half, z):
    """A square's corners, counterclockwise from bottom left"""
    x, y = center
    return np.array([(x - half, y - half, z), (x + half, y - half, z), (x + half, y + half, z), (x - half, y + half, z)])


def shapes(settings):
    """The HUD's shapes in its space, by what they're drawn in, in this order: "fills", triangles (n, 3, 3) in the
    HUD's color; "bands", triangles, the deadzones on the gimbals' squares, in a shade between it and the marks';
    "lines", polylines (points, half their thickness) in its color; "marks", polylines over the gimbals' fill, in a
    color that stands out on it; "texts", (text, anchor, size, align: LEFT/CENTER/RIGHT, on: BASELINE/MIDDLE)"""
    z = SHAPE_DEPTH
    fills, bands, drawn, marks, texts = [], [], [], [], []
    if settings.ring:
        angle = np.linspace(0.0, 2.0 * math.pi, RING_SEGMENTS + 1)
        drawn.append((np.stack([RING_RADIUS * np.cos(angle), RING_RADIUS * np.sin(angle), np.full_like(angle, z)],
                               axis=1), RING_TUBE))
    if settings.crosshairs:
        half = CROSSHAIR_TIP_WIDTH / 2.0
        for turn in range(4):
            c, s = math.cos(turn * math.pi / 2.0), math.sin(turn * math.pi / 2.0)
            spike = [(0.0, 0.0), (-half, CROSSHAIR_LENGTH), (half, CROSSHAIR_LENGTH)]
            fills.append([(c * x - s * y, s * x + c * y, z) for x, y in spike])
    # Gimbal Values and Deadzones are options of the gimbals (indented under Gimbals in the HUD subpanel): the values
    # sit beside the squares, so they go with them
    if settings.gimbals:
        travel = GIMBAL_HALF - GIMBAL_DOT_HALF
        controls = gimbal_controls(settings.id_data) if settings.deadzones else None
        # (side, the axis across, the axis up): the left square's sticks are axes 3 and 2, the right's 0 and 1
        for side, across, up in ((-1.0, 3, 2), (1.0, 0, 1)):
            cx, cy = side * -GIMBAL_CENTER[0], GIMBAL_CENTER[1]
            corners = square((cx, cy), GIMBAL_HALF, z)
            fills += [corners[[0, 1, 2]], corners[[0, 2, 3]]]
            if controls is not None:
                bands += deadzone_bands(settings.id_data, (cx, cy), controls[across], controls[up], travel)
            m = MARK_DEPTH
            marks.append((np.array([(cx, cy - GIMBAL_HALF, m), (cx, cy + GIMBAL_HALF, m)]), GIMBAL_LINE))
            marks.append((np.array([(cx - GIMBAL_HALF, cy, m), (cx + GIMBAL_HALF, cy, m)]), GIMBAL_LINE))
            dot = (cx + travel * clamp(axes[across]), cy + travel * clamp(axes[up]))
            marks.append((square(dot, GIMBAL_DOT_HALF, m)[[0, 1, 2, 3, 0]], GIMBAL_LINE))
            if settings.gimbal_values:
                texts.append((percent(axes[up]), (cx, cy + GIMBAL_HALF + VALUE_GAP, TEXT_DEPTH), VALUE_SIZE,
                              'CENTER', 'BASELINE'))
                texts.append((percent(axes[across]), (cx + side * (GIMBAL_HALF + VALUE_GAP), cy, TEXT_DEPTH),
                              VALUE_SIZE, 'LEFT' if side > 0 else 'RIGHT', 'MIDDLE'))
    for row, (name, prop) in enumerate(LINES):
        text = clock() if name == "Date and Time" else lines.get(name)
        if getattr(settings, prop) and text:
            texts.append((text, (READOUTS_RIGHT, READOUTS_TOP + row * READOUTS_LINE, TEXT_DEPTH),
                          READOUTS_SIZE, 'RIGHT', 'BASELINE'))
    return {"fills": np.array(fills, dtype=np.float64).reshape(-1, 3, 3),
            "bands": np.array(bands, dtype=np.float64).reshape(-1, 3, 3), "lines": drawn, "marks": marks,
            "texts": texts}


def deadzone_bands(scene, center, across, up, travel):
    """A gimbal square's deadzones as triangles: a band the square's height for the control across, its width for
    the control up, where the dot is while the stick is in it (a band reaching the stick's end goes to the square's
    edge)"""
    def place(position):
        return math.copysign(GIMBAL_HALF, position) if abs(position) >= 1.0 else travel * position
    cx, cy = center
    triangles = []
    for (control, sign), sideways in ((across, True), (up, False)):
        band = deadzone_band(scene, control, sign)
        if band is None:
            continue
        low, high = place(band[0]), place(band[1])
        if sideways:
            x0, x1, y0, y1 = cx + low, cx + high, cy - GIMBAL_HALF, cy + GIMBAL_HALF
        else:
            x0, x1, y0, y1 = cx - GIMBAL_HALF, cx + GIMBAL_HALF, cy + low, cy + high
        corners = np.array([(x0, y0, BAND_DEPTH), (x1, y0, BAND_DEPTH), (x1, y1, BAND_DEPTH), (x0, y1, BAND_DEPTH)])
        triangles += [corners[[0, 1, 2]], corners[[0, 2, 3]]]
    return triangles


def clamp(value):
    return max(-1.0, min(1.0, value))


def percent(value):
    return str(int(round(100.0 * clamp(value))))


def register():
    bpy.utils.register_class(DroneHUD)
    bpy.types.Scene.drone_hud = bpy.props.PointerProperty(type=DroneHUD)
    if replay_handler not in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.append(replay_handler)


def unregister():
    if replay_handler in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.remove(replay_handler)
    del bpy.types.Scene.drone_hud
    bpy.utils.unregister_class(DroneHUD)
