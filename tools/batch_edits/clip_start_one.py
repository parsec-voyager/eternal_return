"""An edit for batch_update.py: Default Clip Start 1 where it was the old default, 0.5 (the user's, 7 December 2026:
"change the default lens start length from 0.5 to 1, for bounded and etc.", then "change blender maps to 1 too").
In every scene whose Default Clip Start is 0.5: the setting becomes 1, and the scene's drone camera's clip start and
clip end are doubled with it, so the camera's lens clip stays what it was against its rest (at rest: 0.5 to 50,000
drone m becomes 1 to 100,000, as Reset Lens Clip would give) and the fog, which goes by that, stays where it was.

A scene with a Default Clip Start of its own (not 0.5) is noted and left. Run on maps already edited, it changes
nothing."""
import bpy

OLD, NEW = 0.5, 1.0


def edit(addon):
    changes = []
    done = set()
    for scene in bpy.data.scenes:
        settings = getattr(scene, "control_settings", None)
        if settings is None:
            continue
        rig = getattr(scene, "drone_rig", None)
        camera = (rig.camera if rig is not None else None) or scene.objects.get("Drone_Camera")
        if camera is None or camera.type != 'CAMERA':
            continue
        start = float(settings.default_clip_start)
        if abs(start - NEW) < 1e-9:
            continue
        if abs(start - OLD) > 1e-6:
            changes.append(f"note: {scene.name}: Default Clip Start {start:g}, its own: left")
            continue
        settings.default_clip_start = NEW
        change = f"{scene.name}: Default Clip Start {OLD:g} -> {NEW:g}"
        if camera.data.name not in done:
            done.add(camera.data.name)
            before = (camera.data.clip_start, camera.data.clip_end)
            camera.data.clip_start *= NEW / OLD
            camera.data.clip_end *= NEW / OLD
            change += (f", the drone camera's clip {before[0]:g}..{before[1]:g} -> "
                       f"{camera.data.clip_start:g}..{camera.data.clip_end:g}")
        changes.append(change)
    return changes
