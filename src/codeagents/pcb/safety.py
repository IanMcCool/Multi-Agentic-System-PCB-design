"""Static checks on the SKiDL script an agent wrote, before it is executed.

Running model-written code is the deal this app makes to get real KiCad files
out, so the script has to earn it first. A SKiDL circuit needs nothing but the
`skidl` API and arithmetic, which makes a strict allowlist practical: anything
touching the filesystem, the network, the OS or Python's introspection
machinery is rejected without running.

This is a guard against a small model's mistakes and stray copy-paste, not a
security sandbox for hostile code. It is paired with running the script in a
separate process, in its own directory, under a timeout.
"""

from __future__ import annotations

import ast

ALLOWED_IMPORTS = {"skidl", "math"}
FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "open", "input", "__import__", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "memoryview",
}

# The SKiDL names the script gets from its star import, plus the builtins a
# circuit might reasonably use. Anything else called by name is a mistake -
# models like to invent constructors named after the part they want.
SKIDL_API = {
    "Part", "PartTmplt", "Net", "Bus", "Pin", "Circuit", "Interface", "Group", "Alias",
    "subcircuit", "package", "ERC", "erc_assert", "set_default_tool", "no_files", "search",
    "generate_netlist", "generate_xml", "generate_schematic", "generate_svg", "generate_pcb",
    "TEMPLATE", "NETLIST", "POWER",
    "len", "range", "enumerate", "zip", "list", "dict", "tuple", "set", "str", "int", "float",
    "bool", "sum", "min", "max", "abs", "round", "sorted", "reversed", "print", "isinstance",
}


def _module_root(name: str | None) -> str:
    return (name or "").split(".", 1)[0]


def _target_names(target: ast.expr) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for element in target.elts:
            names |= _target_names(element)
        return names
    return set()


def _defined_names(tree: ast.AST) -> set[str]:
    """Every name the script itself binds, so calls to them aren't flagged."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                names |= _target_names(target)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            names |= _target_names(node.target)
        elif isinstance(node, ast.For):
            names |= _target_names(node.target)
        elif isinstance(node, ast.comprehension):
            names |= _target_names(node.target)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
            names |= {arg.arg for arg in [*node.args.args, *node.args.kwonlyargs]}
        elif isinstance(node, ast.Lambda):
            names |= {arg.arg for arg in [*node.args.args, *node.args.kwonlyargs]}
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            names |= _target_names(node.optional_vars)
        elif isinstance(node, ast.Import):
            names |= {_module_root(alias.asname or alias.name) for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {alias.asname or alias.name for alias in node.names}
    return names


def check_script(code: str) -> list[str]:
    """Problems that must be fixed before the script may run. Empty means OK."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _module_root(alias.name) not in ALLOWED_IMPORTS:
                    problems.append(
                        f"line {node.lineno}: importing `{alias.name}` isn't allowed. "
                        f"Only {sorted(ALLOWED_IMPORTS)} are available."
                    )
        elif isinstance(node, ast.ImportFrom):
            if _module_root(node.module) not in ALLOWED_IMPORTS:
                problems.append(
                    f"line {node.lineno}: importing from `{node.module}` isn't allowed. "
                    f"Only {sorted(ALLOWED_IMPORTS)} are available."
                )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                problems.append(f"line {node.lineno}: calling `{node.func.id}()` isn't allowed.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"line {node.lineno}: accessing `{node.attr}` isn't allowed.")

    known = SKIDL_API | ALLOWED_IMPORTS | _defined_names(tree)
    reported: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        name = node.func.id
        if name in known or name in FORBIDDEN_CALLS or name in reported:
            continue
        reported.add(name)
        problems.append(
            f"line {node.lineno}: `{name}(...)` doesn't exist. Every component is created with "
            'Part("Library", "Symbol", ...) - there is no constructor named after a part or a library.'
        )

    return problems
