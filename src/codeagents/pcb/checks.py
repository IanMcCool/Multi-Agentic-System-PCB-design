"""Checking a script's pin references against the real symbols.

Asking a four-pin header for pin 5 is the mistake that survives everything
else: SKiDL only says "No pins found using Conn_01x04:J2[(5,)]", which a small
model reads several times without understanding, burning every attempt. Since
the catalog knows exactly which pins a symbol has, the script can be stopped
before it runs and told precisely what's available.
"""

from __future__ import annotations

import ast

from codeagents.kicad.catalog import Catalog, Symbol
from codeagents.pcb.runner import part_ref_from_call


def _parts_by_variable(tree: ast.AST, catalog: Catalog) -> dict[str, Symbol]:
    """Variables holding a single known Part, from `x = Part(...)` and
    `a, b = Part(...), Part(...)`.
    """
    found: dict[str, Symbol] = {}

    def remember(target: ast.expr, value: ast.expr) -> None:
        if not (isinstance(target, ast.Name) and isinstance(value, ast.Call)):
            return
        ref = part_ref_from_call(value)
        if ref is None:
            return
        symbol = catalog.get(*ref)
        if symbol is not None:
            found[target.id] = symbol

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List)):
                for element, value in zip(target.elts, node.value.elts):
                    remember(element, value)
            else:
                remember(target, node.value)
    return found


def check_pin_references(code: str, catalog: Catalog) -> list[str]:
    """Problems with `part[...]` accesses. Empty means nothing provably wrong.

    Only literal indices on variables whose symbol is known get checked, so
    loops and computed pin numbers are left alone rather than guessed at.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    parts = _parts_by_variable(tree, catalog)
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
            continue
        symbol = parts.get(node.value.id)
        if symbol is None or not symbol.pins:
            continue
        key = node.slice
        if not (isinstance(key, ast.Constant) and isinstance(key.value, (int, str))):
            continue
        wanted = str(key.value)
        numbers = {pin.number for pin in symbol.pins}
        names = {pin.name for pin in symbol.pins if pin.name not in ("", "~")}
        if wanted in numbers or wanted in names:
            continue
        if (symbol.ref, wanted) in seen:
            continue
        seen.add((symbol.ref, wanted))
        problems.append(
            f"line {node.lineno}: {node.value.id} is {symbol.ref}, which has no pin {wanted!r}. "
            f"Its pins are: {symbol.pin_summary(40)}."
        )
    return problems
