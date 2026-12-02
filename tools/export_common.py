"""What tools/export_map.py and tools/export_scene.py write alike: the scene's flight, as the core flies it, with the
selected object's scaling config applied first (as the add-on applies it when the drone clicks the object), and its
sky."""

import importlib
import math

import bpy
import mathutils


def apply_scaling_config(obj):
    """The object's scaling config (its "scaling_config") applied to the scene's settings as the add-on applies it on a
    click (FlightFeatures.set_scaling_config(): the keys it has, degrees and all), in memory only: the exporters never
    save the file. Problems are printed."""
    config = obj.get("scaling_config") if obj is not None else None
    if config is None:
        return

    class Printer:
        """set_scaling_config()'s operator: it only reports"""

        def report(self, _levels, message):
            print(f"EXPORT {message}")

    importlib.import_module("eternal_return.flight").FlightFeatures.set_scaling_config(Printer(), config, obj.name)


def split_axes(settings, prefix, frame):
    """Auto scale's or tidal lock's Split Axes (prefix): None when off, else which of X, Y and Z are on and the
    rotation of those axes, in the frame's axes (a quaternion w, x, y, z)"""
    if not getattr(settings, f"{prefix}_split_axes"):
        return None
    rotation = frame.to_3x3().normalized().transposed() @ mathutils.Euler(getattr(settings, f"{prefix}_rotation")).to_matrix()
    return {"axes": [bool(getattr(settings, f"{prefix}_{axis}")) for axis in "xyz"],
            "rotation": list(rotation.to_quaternion())}


def wrap(scene, frame):
    """Wrap's settings: None when off, else each axis's range (None: it doesn't wrap), the ranges' rotation (in the
    frame's axes) and the pivot (in the frame; None: the selected object's origin), the pivot in the scene's current
    coordinates (Keep Drone at Origin's moves taken off)"""
    settings = scene.control_settings
    if not settings.wrap:
        return None
    if settings.wrap_split_axes:
        ranges = [list(getattr(settings, f"wrap_range_{axis}")) if getattr(settings, f"wrap_split_axes_{axis}") else None
                  for axis in "xyz"]
    else:
        ranges = [list(settings.wrap_range)] * 3
    rotation = frame.to_3x3().normalized().transposed() @ mathutils.Euler(settings.wrap_rotation).to_matrix()
    pivot = None
    if settings.wrap_custom_pivot:
        world = mathutils.Vector(settings.wrap_pivot) - mathutils.Vector(scene.drone_rig.world_offset)
        pivot = list(frame.inverted() @ world)
    return {"ranges": ranges, "rotation": list(rotation.to_quaternion()), "pivot": pivot}


def sky(frame):
    """The scene's sky as the add-on's Solid mode draws it (solid_sky.py, tools/sky.py's default): the fog color
    everywhere (linear), and with the Solid sky the sun's disc and glow over it: its direction (the sun lamp's compass
    direction, solid_sky.SUN_HEIGHT degrees up, in the frame's axes), color, the cosines of the angle where its disc is
    whole and where it starts, its brightness over the sky, and its glow's (strength, width) terms. None for a scene
    with no fog color (the Earth's maps, an object scene)."""
    scene = bpy.context.scene
    if "fog_color" not in scene:
        return None
    solid_sky = importlib.import_module("eternal_return.solid_sky")
    out = {"color": [float(c) for c in tuple(scene["fog_color"])[:3]], "sun": None}
    sun = solid_sky.sun_object(scene)
    if sun is not None and bpy.data.collections.get(solid_sky.COLLECTION) is not None:
        toward = sun.matrix_world.to_3x3().col[2]
        azimuth, height = math.atan2(toward.y, toward.x), math.radians(solid_sky.SUN_HEIGHT)
        direction = mathutils.Vector((math.cos(height) * math.cos(azimuth), math.cos(height) * math.sin(azimuth),
                                      math.sin(height)))
        direction = frame.to_3x3().normalized().transposed() @ direction
        radius, edge = math.radians(solid_sky.SUN_RADIUS), math.radians(solid_sky.SUN_EDGE)
        out["sun"] = {"direction": list(direction.normalized()), "color": [float(c) for c in sun.data.color],
                      "whole": math.cos(radius - edge), "starts": math.cos(radius + edge),
                      "brightness": float(solid_sky.SUN_BRIGHTNESS), "glow": [list(g) for g in solid_sky.GLOW]}
    return out


def flight(frame):
    """The scene's flight as the core flies it (the add-on's physics.stick_settings() and frame_inputs()): the stick
    settings, which controller axis is each stick, the drone's physics (gravity: its pull's strength, toward the
    nearest geometry or surface), and how its camera sits: its rotation in the frame's axes now (frame: the map
    object's matrix, or the world's: the identity), and on the drone at rest (the physics turns the drone's mesh, not
    its object; quaternions w, x, y, z)"""
    scene = bpy.context.scene
    controls, rates, axes, physics = scene.control_settings, scene.stick_rates, scene.control_axes, scene.drone_physics
    sticks = ("throttle", "yaw", "pitch", "roll")
    turns = ("yaw", "pitch", "roll")
    rig = scene.drone_rig
    drone, camera = rig.drone, rig.camera
    rotation = lambda m: m.to_3x3().normalized()
    out = {
        "mode": str(controls.flight_mode),
        "invert": {a: bool(getattr(controls, f"{a}_invert")) for a in sticks},
        "deadzone": {a: min(float(getattr(controls, f"{a}_deadzone")) / 100.0, 0.999) for a in sticks},
        "throttle_centered": bool(controls.throttle_centered),
        "max_thrust": float(controls.max_thrust),
        "center_rate": {a: float(getattr(rates, f"{a}_center_sensitivity")) for a in turns},
        "max_rate": {a: float(getattr(rates, f"{a}_max_rate")) for a in turns},
        "expo": {a: float(getattr(rates, f"{a}_expo")) for a in turns},
        "level_strength": float(controls.level_strength) / 100.0,
        "angle_limit": float(controls.angle_limit),
        "axes": {a: (None if getattr(axes, a) == "none" else int(getattr(axes, a))) for a in sticks},
        "mass": float(physics.mass), "drag_coefficient": float(physics.drag_coefficient),
        "air_density": float(physics.air_density), "reference_area": float(physics.reference_area),
        "gravity": float(physics.gravity),
        # The click (the add-on's center click: select what the view points at), a one-way control
        "click": None if axes.click == "none" else int(axes.click),
        "click_invert": bool(controls.click_invert), "click_centered": bool(controls.click_centered),
        "click_deadzone": float(controls.click_deadzone) / 100.0,
        "auto_scale_mesh": bool(controls.auto_scale_mesh),
        "drone_scale": max(drone.matrix_world.to_scale()) if drone is not None else 1.0,
    }
    # The scaling features' controls (each its axis, how it's converted: the add-on's controls.convert_control()) and
    # settings; the camera's clip planes in drone meters (the drone's size at export can differ from the scene's)
    one_way = ("brake", "orbit")
    out["controls"] = {c: {"axis": None if getattr(axes, c) == "none" else int(getattr(axes, c)),
                           "invert": bool(getattr(controls, f"{c}_invert")), "one_way": c in one_way,
                           "centered": bool(getattr(controls, f"{c}_centered", False)),
                           "deadzone": float(getattr(controls, f"{c}_deadzone")) / 100.0,
                           "factor": float(getattr(controls, f"{c}_factor", 1.0))}
                       for c in ("scale", "zoom", "lens_clip", "brake", "camera", "orbit")}
    out["features"] = {"auto_scale": bool(controls.auto_scale), "bounded": bool(controls.bounded),
                       "default_clip_start": float(controls.default_clip_start),
                       "scale_lens_clip": bool(controls.scale_lens_clip),
                       "scale_lens_clip_zoom": bool(controls.scale_lens_clip_zoom),
                       "auto_brake": bool(controls.auto_brake), "brake_factor": float(controls.brake_factor),
                       "min_scale": float(controls.min_scale), "max_scale": float(controls.max_scale),
                       "loop": bool(controls.loop), "loop_factor": float(controls.loop_factor),
                       "auto_scale_axes": split_axes(controls, "auto_scale", frame),
                       "tidal_lock": bool(controls.tidal_lock), "tidal_lock_mesh": bool(controls.tidal_lock_mesh),
                       "tidal_lock_axes": split_axes(controls, "tidal_lock", frame),
                       "gravity_mesh": bool(controls.gravity_mesh), "orbit_axes": str(controls.orbit_axes),
                       "camera_tilt": float(physics.camera_tilt), "wrap": wrap(scene, frame),
                       "unit_scale": float(scene.unit_settings.scale_length),
                       "readouts": [name for name, prop in (("Altitude", "altitude"), ("Speed", "speed"),
                                                            ("Scale", "scale"), ("Scale Speed", "scale_speed"))
                                    if getattr(scene.drone_hud, prop)]}
    if camera is not None:
        scene_scale = out["drone_scale"]
        out["clip"] = [float(camera.data.clip_start) / scene_scale, float(camera.data.clip_end) / scene_scale]
    if camera is not None:
        lens = camera.data
        out["lens"] = {"lens": float(lens.lens), "sensor": float(lens.sensor_width), "fit": str(lens.sensor_fit),
                       "aspect": scene.render.resolution_x / max(scene.render.resolution_y, 1)}
    if camera is not None:
        out["camera_rotation"] = list((rotation(frame).transposed() @ rotation(camera.matrix_world)).to_quaternion())
    if drone is not None and camera is not None:
        out["camera"] = list((rotation(drone.matrix_world).transposed() @ rotation(camera.matrix_world)).to_quaternion())
    return out
