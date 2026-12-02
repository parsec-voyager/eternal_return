"""What tools/export_map.py and tools/export_scene.py write alike: the scene's settings groups (by the add-on's own
names, with the selected object's scaling config applied first, as the add-on applies it when the drone clicks the
object), its drone rig, its scaling configs and its sky. A host derives its flight from the settings (Godot's
map.rs flight_of())."""

import importlib
import json
import math
import os
import sys
import types

import bpy
import mathutils

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "eternal_return"


def addon(name):
    """One of the add-on's modules, this repo's copy: the package registered bare first (once), so its modules import
    without the add-on being registered (tools/export_map.py does the same)"""
    if PACKAGE not in sys.modules:
        package = types.ModuleType(PACKAGE)
        package.__path__ = [os.path.join(REPO, PACKAGE)]
        sys.modules[PACKAGE] = package
    return importlib.import_module(f"{PACKAGE}.{name}")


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

    addon("flight").FlightFeatures.set_scaling_config(Printer(), config, obj.name)


def config_json(value):
    """A scaling config (a Text of JSON, or JSON) as the dict it holds, None if there's none or it isn't one (the
    add-on reports and skips those)"""
    if value is None:
        return None
    flight = addon("flight")
    try:
        found = json.loads(flight.scaling_config_text(value) if isinstance(value, bpy.types.Text) else str(value))
    except (TypeError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def configs(frame):
    """What a host needs to apply scaling configs in flight as the add-on does: the scene's default_config (applied
    when the drone lets go), how configs' own places and turns go into the frame (its inverse matrix, row by row, and
    its rotation), and Keep Drone at Origin's offset (configs' pivots are in the scene's first coordinates)"""
    rotation = frame.to_3x3().normalized().to_quaternion()
    return {"default": config_json(bpy.data.texts.get("default_config")),
            "frame_inverse": [list(row) for row in frame.inverted()], "frame_rotation": list(rotation),
            "world_offset": list(bpy.context.scene.drone_rig.world_offset)}


def sky(frame):
    """The scene's sky as the add-on draws it (solid_sky.py, tools/sky.py's default), and its fog: the fog color
    everywhere (linear), with the Solid sky the sun's disc and glow over it: its direction (the sun lamp's compass
    direction, solid_sky.SUN_HEIGHT degrees up, in the frame's axes), color, the cosines of the angle where its disc is
    whole and where it starts, its brightness over the sky, and its glow's (strength, width) terms. None for a scene
    with no fog color (the Earth's maps, an object scene)."""
    scene = bpy.context.scene
    if "fog_color" not in scene:
        return None
    solid_sky = addon("solid_sky")
    out = {"color": [float(c) for c in tuple(scene["fog_color"])[:3]], "sun": None, "fog": None}
    # The Rendered viewport's fog (tools/fog_look.py: a surface's light fades per channel, the sky's builds up), as
    # the add-on's solid_sky.fog_look() reads it: the distance at scale 1 and each channel's extinction and airlight
    # distances in fog distances; none for a map without it
    look = solid_sky.fog_look(scene) if "fog_distance" in scene else None
    if look is not None:
        extinction, airlight = look
        out["fog"] = {"distance": float(scene["fog_distance"]), "extinction": [float(e) for e in extinction],
                      "airlight": [float(a) for a in airlight]}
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


# The scene's settings groups a host flies by (the add-on's PropertyGroups on the scene): the controls and every
# feature's settings, each control's controller axis, the stick rates, the drone's physics and the HUD's switches
SETTINGS_GROUPS = ("control_settings", "control_axes", "stick_rates", "drone_physics", "drone_hud")


def scene_settings():
    """The scene's settings as they are, each group's properties by their own names (JSON: numbers, true or false,
    text, an enum's identifier, a vector's numbers in a list), and the meters a unit is: what a host derives its flight
    from (Godot's map.rs flight()), edits live and saves, by the same names as Blender's"""
    scene = bpy.context.scene
    out = {}
    for group_name in SETTINGS_GROUPS:
        group = getattr(scene, group_name)
        values = {}
        for prop in group.bl_rna.properties:
            if prop.identifier in ("rna_type", "name") or prop.type in ('POINTER', 'COLLECTION'):
                continue
            value = getattr(group, prop.identifier)
            if prop.type in ('FLOAT', 'INT') and getattr(prop, "array_length", 0):
                value = [float(v) for v in value]
            elif prop.type == 'FLOAT':
                value = float(value)
            elif prop.type == 'INT':
                value = int(value)
            elif prop.type == 'BOOLEAN':
                value = bool(value)
            else:
                value = str(value)
            values[prop.identifier] = value
        out[group_name] = values
    out["unit_scale"] = float(scene.unit_settings.scale_length)
    return out


def rig(frame):
    """The drone rig as it stands (not settings): the drone's scale, its camera's clip planes in drone meters, its lens,
    its rotation in the frame's axes (frame: the map object's matrix, or the world's: the identity) and on the drone
    at rest (quaternions w, x, y, z)"""
    scene = bpy.context.scene
    drone, camera = scene.drone_rig.drone, scene.drone_rig.camera
    rotation = lambda m: m.to_3x3().normalized()
    out = {"drone_scale": max(drone.matrix_world.to_scale()) if drone is not None else 1.0}
    if camera is not None:
        out["clip"] = [float(camera.data.clip_start) / out["drone_scale"], float(camera.data.clip_end) / out["drone_scale"]]
        lens = camera.data
        out["lens"] = {"lens": float(lens.lens), "sensor": float(lens.sensor_width), "fit": str(lens.sensor_fit),
                       "aspect": scene.render.resolution_x / max(scene.render.resolution_y, 1)}
        out["camera_rotation"] = list((rotation(frame).transposed() @ rotation(camera.matrix_world)).to_quaternion())
        if drone is not None:
            out["camera"] = list((rotation(drone.matrix_world).transposed() @ rotation(camera.matrix_world)).to_quaternion())
    return out
