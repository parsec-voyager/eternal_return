"""tiling.write_mesh() with the core's face_topology() (the faces' corners, the fan and the edges given) against
without it (the add-on's own fan, and Blender working the edges out in Mesh.update()): the same mesh, face for face
and corner for corner, as many edges, and nothing for Mesh.validate() to fix. Random convex-sized polygons of 3 to 12
corners, fanned and not, and with normals given; and what a write takes each way.

    <Blender> -b --factory-startup --python tools/checks/write_mesh.py -- --core <folder>

--core: where an eternal_return_core wheel with face_topology is unpacked. PASS or FAIL at the end."""

import importlib
import os
import sys
import time
import types

import bpy
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"


def read(mesh):
    """What a mesh holds, as arrays"""
    def get(collection, name, count, dtype, width=1):
        out = np.empty(count * width, dtype=dtype)
        collection.foreach_get(name, out)
        return out
    attributes = mesh.attributes
    return {
        "position": get(attributes["position"].data, "vector", len(mesh.vertices), np.float32, 3),
        "corner_vert": get(attributes[".corner_vert"].data, "value", len(mesh.loops), np.int32),
        "loop_start": get(mesh.polygons, "loop_start", len(mesh.polygons), np.int32),
        "color": get(mesh.color_attributes["Col"].data, "color", len(mesh.vertices), np.float32, 4),
        "edges": len(mesh.edges),
    }


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if arguments[:1] == ["--core"]:
        sys.path.insert(0, arguments[1])
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    tiling = importlib.import_module(PACKAGE + ".tiling")
    native = tiling._native
    if getattr(native, "face_topology", None) is None:
        print("no core with face_topology\nFAIL")
        return
    rng = np.random.default_rng(7)
    sizes = rng.integers(3, 13, 30000)
    corners = rng.random((int(sizes.sum()), 3))
    colors = rng.random((len(sizes), 4))
    normals = rng.random((int(sizes.sum()), 3))
    ok = True
    for label, convex, given_normals in (("fanned", True, None), ("as they are", False, None),
                                         ("with normals", True, normals)):
        found, took = {}, {}
        for way in ("core", "own"):
            if way == "own":
                saved, tiling._native = tiling._native, None
            mesh = bpy.data.meshes.new(f"{label} {way}")
            obj = bpy.data.objects.new(mesh.name, mesh)
            start = time.perf_counter()
            for _ in range(3):
                tiling.write_mesh(obj, corners, sizes, colors, normals=given_normals, convex=convex)
            took[way] = (time.perf_counter() - start) / 3 * 1000
            if way == "own":
                tiling._native = saved
            found[way] = read(mesh)
            found[way]["fixed"] = mesh.validate(verbose=False)
        core, own = found["core"], found["own"]
        same = all(np.array_equal(core[k], own[k]) for k in ("position", "corner_vert", "loop_start", "color"))
        good = same and core["edges"] == own["edges"] and not core["fixed"] and not own["fixed"]
        ok &= good
        print(f"{label}: {'same' if same else 'DIFFERENT'} faces and corners, edges {core['edges']} and "
              f"{own['edges']}, validate fixed {core['fixed']} and {own['fixed']}; a write {took['core']:.1f} ms "
              f"with the core's topology, {took['own']:.1f} ms without")
    print("PASS" if ok else "FAIL")


main()
