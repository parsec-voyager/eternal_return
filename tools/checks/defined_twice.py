"""Names a module of the add-on (or any given .py file) defines twice at its top level: the later def, class or
assignment silently takes the earlier's place, and everything calling the earlier calls the later (a new helper named
like an old one broke every floor build, which py_compile can't see). Run with any Python:

    python3 tools/checks/defined_twice.py [files...]     (no files: every module of the add-on)

Prints each name defined twice and exits 1, or prints nothing and exits 0. Names bound on purpose more than once
(a fallback assigned under try/except, or under if/else) aren't looked at: only top-level def, class and plain
assignment statements."""

import ast
import collections
import pathlib
import sys


def defined(tree):
    """The top-level names a module's own statements bind with def, class or a plain assignment"""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id


def main(paths):
    twice = 0
    for path in paths:
        counts = collections.Counter(defined(ast.parse(path.read_text(), str(path))))
        for name, count in sorted(counts.items()):
            if count > 1:
                print(f"{path}: {name} defined {count} times")
                twice += 1
    return 1 if twice else 0


if __name__ == "__main__":
    given = [pathlib.Path(p) for p in sys.argv[1:]]
    addon = pathlib.Path(__file__).resolve().parents[2] / "eternal_return"
    sys.exit(main(given or sorted(addon.glob("*.py"))))
