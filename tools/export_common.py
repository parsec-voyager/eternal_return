"""What tools/export_map.py and tools/export_scene.py both write: the scene's flight, as the core flies it, with the
selected object's scaling config applied first (as the add-on applies it when the drone clicks the object)."""

import importlib

import bpy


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
    one_way = ("brake",)
    out["controls"] = {c: {"axis": None if getattr(axes, c) == "none" else int(getattr(axes, c)),
                           "invert": bool(getattr(controls, f"{c}_invert")), "one_way": c in one_way,
                           "centered": bool(getattr(controls, f"{c}_centered", False)),
                           "deadzone": float(getattr(controls, f"{c}_deadzone")) / 100.0,
                           "factor": float(getattr(controls, f"{c}_factor"))}
                       for c in ("scale", "zoom", "lens_clip", "brake", "camera")}
    out["features"] = {"auto_scale": bool(controls.auto_scale), "bounded": bool(controls.bounded),
                       "default_clip_start": float(controls.default_clip_start),
                       "scale_lens_clip": bool(controls.scale_lens_clip),
                       "scale_lens_clip_zoom": bool(controls.scale_lens_clip_zoom),
                       "auto_brake": bool(controls.auto_brake), "brake_factor": float(controls.brake_factor),
                       "min_scale": float(controls.min_scale), "max_scale": float(controls.max_scale)}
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
