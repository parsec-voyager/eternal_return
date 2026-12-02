"""The add-on's flight settings as a schema for a host's settings panel (Godot's: godot/settings_schema.json in
eternal_return_core): every property of the settings groups a host flies by (export_common.SETTINGS_GROUPS), read from
this repo's own definitions (the PropertyGroups' annotations, the bases' included: nothing is registered), with what a
panel needs to show and edit it: its kind, name, description (the tooltip), default, limits (hard and soft), step,
precision, subtype (PERCENTAGE, ANGLE, ...) and unit, a vector's size, an enum's items. The panel's layout is the
host's own; the names are Blender's, so a scene's exported settings, saved changes and scaling configs all match.

    Blender -b --factory-startup --python tools/export_settings_schema.py -- <out.json>
"""

import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_common  # noqa: E402

# Each settings group's PropertyGroup: (module, class)
GROUPS = {
    "control_settings": ("controls", "ControlSettings"),
    "control_axes": ("controls", "ControlAxes"),
    "stick_rates": ("controls", "StickRates"),
    "drone_physics": ("physics", "DronePhysics"),
    "drone_hud": ("hud", "DroneHUD"),
}
KINDS = {"BoolProperty": "bool", "FloatProperty": "float", "IntProperty": "int", "EnumProperty": "enum",
         "StringProperty": "string", "FloatVectorProperty": "vector", "IntVectorProperty": "vector",
         "BoolVectorProperty": "bools"}
# The keywords a panel uses, as they are (the rest, update callbacks and such, aren't data)
KEYWORDS = ("name", "description", "default", "min", "max", "soft_min", "soft_max", "step", "precision", "subtype",
            "unit", "size")


def annotations(cls):
    """A PropertyGroup's properties by name, its bases' first, in the order they're declared"""
    found = {}
    for klass in reversed(cls.__mro__):
        found.update(getattr(klass, "__annotations__", {}) or {})
    return found


def plain(value):
    """A keyword's value as JSON: numbers, text, true or false, lists of them"""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, (tuple, list, set)) or hasattr(value, "__len__"):
        return [plain(v) for v in value]
    return str(value)


def main():
    out = sys.argv[sys.argv.index("--") + 1]
    schema = {"source": "the Eternal Return add-on's PropertyGroups, written by tools/export_settings_schema.py",
              "groups": {}}
    assert set(GROUPS) == set(export_common.SETTINGS_GROUPS), "a settings group without its class here"
    for group, (module, name) in GROUPS.items():
        cls = getattr(export_common.addon(module), name)
        properties = []
        for identifier, deferred in annotations(cls).items():
            function = getattr(getattr(deferred, "function", None), "__name__", "")
            if function not in KINDS:
                continue
            keywords = getattr(deferred, "keywords", {})
            entry = {"id": identifier, "kind": KINDS[function]}
            entry.update({k: plain(keywords[k]) for k in KEYWORDS if k in keywords})
            items = keywords.get("items")
            if isinstance(items, (list, tuple)):
                entry["items"] = [[str(item[0]), str(item[1]), str(item[2]) if len(item) > 2 else ""] for item in items]
            properties.append(entry)
        schema["groups"][group] = properties
        print(f"SCHEMA {group}: {len(properties)} properties")
    with open(out, "w") as f:
        json.dump(schema, f, indent=1)
    print(f"SCHEMA written to {out}")


main()
