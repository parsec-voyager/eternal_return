"""A build process (background.py's _Process, build_process.py) is sent an object shared by key whose own data names
another shared object (a floor's Faces names its surface's Topology), and a build's arguments name only the first:
the process must have both. (Sent only what a build's arguments named, a Faces whose Topology the process didn't have
failed to be read there, and the process died with it: every build it had been asked for failed, and was built on
the main thread.)

    <Blender's python> -I tools/checks/shared_objects.py

Run outside Blender, as a build process is: the add-on's modules under their package's name, without its __init__.
PASS or FAIL at the end."""

import importlib
import operator
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE = "eternal_return"


def main():
    package = types.ModuleType(PACKAGE)
    package.__path__ = [os.path.join(REPO, PACKAGE)]
    sys.modules[PACKAGE] = package
    background = importlib.import_module(PACKAGE + ".background")
    surface = importlib.import_module(PACKAGE + ".surface")
    floor = importlib.import_module(PACKAGE + ".surface_substitution")
    # A cube's surface, and a floor's faces on it (only what the process needs to make it again)
    positions = [((v & 1), ((v >> 1) & 1), ((v >> 2) & 1)) for v in range(8)]
    cube = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    top = surface.Topology(None, positions=positions, faces=cube)
    faces = floor.Faces.__new__(floor.Faces)
    faces.__dict__.update({"top": top, "note": "a floor's faces"})
    process = background._Process()
    try:
        # The build names the faces only; asking for their topology's chart, the process must have made both
        found = process.call(operator.attrgetter("top.chart_name", "note"), (faces,))
        ok = found == (top.chart_name, "a floor's faces")
        print(f"the process made the faces and their topology: {found}")
    except Exception as error:
        ok = False
        print(f"the build failed: {type(error).__name__}: {error}")
    finally:
        process.close()
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
