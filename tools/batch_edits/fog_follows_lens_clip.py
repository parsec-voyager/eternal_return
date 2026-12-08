"""An edit for batch_update.py: Rendered's fog follows the lens clip. The Fog shader group's distance (fog_look.py)
was driven by the scene's fog_distance times the drone camera's scale; it is driven instead by fog_distance, the same
share of the way to where the view ends as with lens clip at rest (the scene's Clip Start times 100,000): the
add-on's solid_sky.fog_distance(), which Solid mode's fog and the Godot host draw by. With lens clip untouched the
fog is where it was; the clip end pulled in or pushed out takes the fog with it, so it always hides the view's end
(the user's, 7 December 2026: "have the fog follow the lens clip").

A map saved with its lens clip off its rest (the camera's clip end not its Clip Start times 100,000 at the camera's
scale) is noted: its fog moves by that much with this edit. Run on maps already edited, it changes nothing."""
import bpy

OLD = "max(0.000001, f * s)"
NEW = "max(0.000001, f * e / (c * 100000))"


def edit(addon):
    changes = []
    camera = bpy.data.objects.get("Drone_Camera")
    for group in bpy.data.node_groups:
        drivers = group.animation_data.drivers if group.animation_data else []
        for fcurve in drivers:
            driver = fcurve.driver
            names = {v.name: v for v in driver.variables}
            fog = names.get("f")
            if driver.expression != OLD or fog is None or fog.targets[0].data_path != '["fog_distance"]':
                continue
            scene = fog.targets[0].id
            if camera is None or camera.type != 'CAMERA' or scene is None:
                changes.append(f"note: {group.name}'s fog distance driver left: no Drone_Camera or scene to read")
                continue
            driver.variables.remove(names["s"])
            for name, id_type, target, path in (("e", 'CAMERA', camera.data, "clip_end"),
                                                ("c", 'SCENE', scene, "control_settings.default_clip_start")):
                variable = driver.variables.new()
                variable.name, variable.type = name, 'SINGLE_PROP'
                variable.targets[0].id_type, variable.targets[0].id = id_type, target
                variable.targets[0].data_path = path
            driver.expression = NEW
            changes.append(f"{group.name}'s fog distance driven by the clip end (scene {scene.name})")
            rest = scene.control_settings.default_clip_start * 100000 * camera.matrix_world.to_scale().x
            if rest > 0.0 and abs(camera.data.clip_end / rest - 1.0) > 0.01:
                changes.append(f"note: saved with lens clip {camera.data.clip_end / rest:.3g} times its rest "
                               f"(clip end {camera.data.clip_end:g}): the fog moves by that much")
    return changes
