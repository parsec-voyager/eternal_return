"""The add-on, installed and enabled (CI: .github/workflows/addon.yml), registered as it should be, then off and on again
without an error: its operators (er.fly among them) and the scene's settings groups there when it's on and gone when
it's off. Run in Blender with --python-exit-code 1:

    Blender -b --python-exit-code 1 --python tools/ci_register.py

Prints REGISTER ok or raises."""

import addon_utils
import bpy

GROUPS = ("drone_rig", "control_settings", "control_axes", "stick_rates", "flight_options", "drone_physics", "drone_hud")
OPERATORS = ("fly", "add_to_scene")


def check(on):
    for group in GROUPS:
        assert hasattr(bpy.types.Scene, group) == on, f"scene.{group} {'missing' if on else 'left behind'}"
    for name in OPERATORS:
        assert (name in dir(bpy.ops.er)) == on, f"er.{name} {'missing' if on else 'left behind'}"


names = [name for name in bpy.context.preferences.addons.keys() if name.endswith("eternal_return")]
assert names, f"the add-on isn't enabled: {list(bpy.context.preferences.addons.keys())}"
name = names[0]
check(True)
addon_utils.disable(name, default_set=True)
check(False)
addon_utils.enable(name, default_set=True)
check(True)
print(f"REGISTER ok: {name}, {len(GROUPS)} settings groups and {len(OPERATORS)} operators, off and on again")
