"""A Blender scene of objects (not a surface map) exported for a host without Python (the Rust engine's Godot host):
its meshes as glTF (modifiers applied, geometry nodes included: their geometry, frozen; no materials: the host colors
them), and beside it one JSON file: each object's place (world units, f64: the host draws every object about the
camera, so a tiny one stays steady beside one 10^15 times its size) and size, whether it's flat-shaded (every face; the
host then shades its faces flat itself, so the coarser levels of detail it makes keep the facets), the colors (each object's own Object
color, which the scene keeps; one without, Blender's default white, takes the palette's color for its size's power of
two, cycling as the drone flies through the scales: the strapwork maps' paints), each object's scaling config and
scaling target (a click applies the one and selects the other, as the add-on does), the background, where the camera starts and the scene's flight (tools/export_common.py), and a file of every
triangle in world units (f64: the nearest geometry, auto scale's and gravity's, is found among them), each object's in turn
(order, and each object's count of them).
    Blender -b <scene.blend> --python tools/export_scene.py -- <folder> [<name>] [--start x,y,z --look x,y,z]
        [--drone-scale s] [--auto-scale]
Writes <name>.scene.json, <name>.glb and <name>.triangles in the folder (the name: the file's, by default). The drone's
rig (its Drone and camera and what hangs on them) and hidden objects are left out. --start and --look (world units)
start the drone there looking at that point, in place of where the scene's camera is, the object whose origin is
nearest that point selected (auto scale measures to it); without them, what the add-on's flight would start with (the
scene's Selected Object, else the active object). --drone-scale: the drone's size at the start (world units a
drone meter) in place of the scene's: bigger flies faster (auto scale keeps it in step from there). --auto-scale:
auto scale on from the start (a scene saved with it off, turned on in flight).
"""

import json
import math
import os
import struct
import sys

import bpy
import mathutils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_common  # noqa: E402

# The strapwork maps' paints (gold, blue, violet, red, green): the color by its size's power of two of an object with
# no Object color of its own
PALETTE = [[1.0, 0.645, 0.033, 1.0], [0.02, 0.515, 1.0, 1.0], [0.656, 0.02, 1.0, 1.0], [1.0, 0.136, 0.02, 1.0],
           [0.084, 1.0, 0.02, 1.0]]
OUTLINE = [0.0, 0.0, 0.0, 1.0]
BACKGROUND = [0.0, 0.0, 0.0, 1.0]



def scene_look(scene):
    """How the scene's objects are lit as its file shows them, for a host to light them alike: the Rendered look's
    MatCap (tools/fog_look.py: basic_bright's diffuse layer, with the sun's term the host adds from the sky) for a
    scene with the fog; else the MatCap of the file's biggest Solid view that's lit by one, with its specular layer
    if the view has Specular Highlights; None for a scene whose view is lit another way (the host's own light)."""
    if "fog_color" in scene:
        return {"matcap": "basic_bright", "specular": False}
    views = [(area.width * area.height, space.shading) for screen in bpy.data.screens for area in screen.areas
             if area.type == 'VIEW_3D' for space in area.spaces if space.type == 'VIEW_3D']
    for _size, shading in sorted(views, key=lambda v: -v[0]):
        if shading.type == 'SOLID':
            if shading.light != 'MATCAP':
                return None
            return {"matcap": os.path.splitext(shading.studio_light)[0], "specular": bool(shading.show_specular_highlight)}
    return None

def object_color(obj, level):
    """The host's color for an object (sRGB, as Godot's materials take it): its Object color (linear in Blender), or
    for one left at Blender's default white, the palette's for its size's power of two"""
    color = list(obj.color)
    if color[:3] == [1.0, 1.0, 1.0]:
        return PALETTE[level % len(PALETTE)]
    srgb = lambda x: 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1.0 / 2.4) - 0.055
    return [srgb(max(0.0, min(1.0, x))) for x in color[:3]] + [color[3]]


def rig_objects(scene):
    """The drone's rig: its Drone and camera, and everything parented under them"""
    rig = scene.drone_rig
    out, todo = set(), [o for o in (rig.drone, rig.camera) if o is not None]
    while todo:
        o = todo.pop()
        if o.name not in out:
            out.add(o.name)
            todo.extend(o.children)
    return out


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    point = lambda flag: (mathutils.Vector([float(c) for c in arguments[arguments.index(flag) + 1].split(",")])
                          if flag in arguments else None)
    start, look = point("--start"), point("--look")
    drone_scale = float(arguments[arguments.index("--drone-scale") + 1]) if "--drone-scale" in arguments else None
    auto_scale = "--auto-scale" in arguments
    arguments = [a for i, a in enumerate(arguments) if not a.startswith("--") and (i == 0 or not arguments[i - 1].startswith("--"))]
    folder = arguments[0]
    name = arguments[1] if len(arguments) > 1 else os.path.splitext(os.path.basename(bpy.data.filepath))[0]
    scene = bpy.context.scene
    rig = rig_objects(scene)
    objects = [o for o in scene.objects if o.type == "MESH" and o.name not in rig and o.visible_get()]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    entries, triangles = {}, []
    for o in objects:
        evaluated = o.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        world = evaluated.matrix_world
        corners = [world @ v.co for v in mesh.vertices]
        mesh.calc_loop_triangles()
        before = len(triangles)
        for t in mesh.loop_triangles:
            triangles.append([tuple(corners[i]) for i in t.vertices])
        size = max(evaluated.dimensions)
        level = round(math.log2(size)) if size > 0.0 else 0
        # Its scaling config (applied when a click selects it), and the object a click on it selects instead (the
        # add-on's "scaling_target")
        target = o.get("scaling_target")
        entries[o.name] = {"location": list(world.translation), "rotation": list(world.to_quaternion()), "size": size,
                           "level": level, "color": object_color(o, level),
                           "triangles": len(triangles) - before,
                           "flat": bool(mesh.polygons) and not any(p.use_smooth for p in mesh.polygons),
                           "config": export_common.config_json(o.get("scaling_config")),
                           "target": target.name if isinstance(target, bpy.types.Object) else None}
        evaluated.to_mesh_clear()
    # The meshes as glTF, each object a node by its name
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    glb = os.path.join(folder, name + ".glb")
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_apply=True,
                              export_materials="NONE", export_yup=True, export_cameras=False, export_lights=False,
                              export_animations=False)
    # Kept as it is by Godot (the host reads the file itself, GltfDocument at run time): imported, an exported app (the
    # Quest's APK) carries only Godot's own scene made of it, not the file, and the map loads without its objects
    with open(glb + ".import", "w") as f:
        f.write('[remap]\n\nimporter="keep"\n')
    with open(os.path.join(folder, name + ".triangles"), "wb") as f:
        for t in triangles:
            f.write(struct.pack("<9d", *t[0], *t[1], *t[2]))
    camera = scene.drone_rig.camera
    # The object selected at the start, its scaling config applied first, as the add-on does on a click: with --look
    # the one nearest what the drone looks at, else what the add-on's flight would start with (the scene's Selected
    # Object setting, else the active object)
    chosen = None
    if start is not None and look is not None:
        near = lambda n: ((mathutils.Vector(entries[n]["location"]) - look).length, -entries[n]["size"])
        chosen = min(entries, key=near)
    else:
        active = bpy.context.view_layer.objects.active
        chosen = scene.control_settings.selected_obj or (active.name if active is not None else None)
        chosen = chosen if chosen in entries else None
    if chosen is not None:
        export_common.apply_scaling_config(bpy.data.objects[chosen])
    data = {
        "format": 1,
        "kind": "scene",
        "name": name,
        "glb": name + ".glb",
        "triangles": name + ".triangles",
        "objects": entries,
        # The objects in the order their triangles are in the triangles' file
        "order": list(entries),
        "colors": {"outline": OUTLINE, "background": BACKGROUND},
        "look": scene_look(scene),
        "camera": None if camera is None else list(camera.matrix_world.translation),
        "scene": export_common.scene_settings(),
        "rig": export_common.rig(mathutils.Matrix.Identity(4)),
        "configs": export_common.configs(mathutils.Matrix.Identity(4)),
        "sky": export_common.sky(mathutils.Matrix.Identity(4)),
        "selected": chosen,
    }
    if start is not None and look is not None:
        data["camera"] = list(start)
        data["rig"]["camera_rotation"] = list((look - start).to_track_quat("-Z", "Y"))
    if drone_scale is not None:
        data["rig"]["drone_scale"] = drone_scale
    if auto_scale:
        data["scene"]["control_settings"]["auto_scale"] = True
    with open(os.path.join(folder, name + ".scene.json"), "w") as f:
        json.dump(data, f)
    print(f"EXPORT {name}: {len(objects)} objects, {len(triangles)} triangles, {os.path.getsize(glb)} bytes of glTF")


main()
