"""Which of the add-on's Python fallbacks for the core flights reached: each `if` whose test asks for the core (a name
from getattr(_native, ...), `native`, `_native`, `core is None`, or a function's own name for its Rust path), with how
often its body and its else ran over the flights given (tools/probes/lines_run.py's lines_run.json files).

    python3 tools/checks/fallbacks_run.py <lines_run.json> ... [--modules a.py,b.py]

A branch no flight ran over every kind of map (the keeping-up maps, sphere maps, plain cells maps) is code to delete;
one that ran is still needed (the core doesn't take those inputs, or that chart has no core). Prints one line a site:
module:line, the test, "body" and "else" each as runs/flights."""

import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ADDON = os.path.join(os.path.dirname(os.path.dirname(HERE)), "eternal_return")
MODULES = ["surface.py", "surface_substitution.py", "subdivision.py", "tiling.py", "parts.py", "surface_cells.py",
           "physics.py", "parts_substitution.py"]


def native_names(function):
    """The names a function binds to getattr(_native, ...) (its Rust paths)"""
    names = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id == "getattr" and call.args and \
                    isinstance(call.args[0], ast.Name) and call.args[0].id == "_native":
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def sites(path):
    tree = ast.parse(open(path).read())
    source = open(path).read().splitlines()
    found = []
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names = native_names(function) | {"native", "_native"}
        for node in ast.walk(function):
            if not isinstance(node, ast.If):
                continue
            used = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            test = ast.get_source_segment(open(path).read(), node.test) or source[node.lineno - 1].strip()
            if used & names or "core is None" in test or "getattr(_native" in test:
                body = {n.lineno for stmt in node.body for n in ast.walk(stmt) if hasattr(n, "lineno")}
                orelse = {n.lineno for stmt in node.orelse for n in ast.walk(stmt) if hasattr(n, "lineno")}
                found.append((node.lineno, function.name, " ".join(test.split()), body, orelse))
    return found


def main():
    args = sys.argv[1:]
    modules = MODULES
    if "--modules" in args:
        i = args.index("--modules")
        modules = args[i + 1].split(",")
        del args[i:i + 2]
    runs = [json.load(open(p)) for p in args]
    print(f"FALLBACKS over {len(runs)} flights")
    for module in modules:
        for line, function, test, body, orelse in sites(os.path.join(ADDON, module)):
            ran = lambda lines: sum(1 for r in runs if lines & set(r.get(module, []))) if lines else None
            b, e = ran(body), ran(orelse)
            shown = lambda n: "-" if n is None else f"{n}/{len(runs)}"
            print(f"{module}:{line} {function}(): if {test[:80]}  body {shown(b)}  else {shown(e)}")


if __name__ == "__main__":
    main()
