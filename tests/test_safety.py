"""Tests for the static screen applied to agent-written SKiDL scripts."""

from __future__ import annotations

from codeagents.pcb.safety import check_script

CIRCUIT = '''
r1 = Part("Device", "R", value="330", footprint="Resistor_SMD:R_0805_2012Metric")
d1 = Part("Device", "LED", footprint="LED_SMD:LED_0805_2012Metric")
vcc, gnd = Net("VCC"), Net("GND")
vcc & r1 & d1 & gnd
resistors = 3 * Part("Device", "R", value="10k")
'''


def test_a_plain_circuit_passes():
    assert check_script(CIRCUIT) == []


def test_math_is_allowed():
    assert check_script("import math\nr = math.sqrt(4)\n") == []


def test_syntax_errors_are_reported_first():
    problems = check_script("r1 = Part(\n")
    assert len(problems) == 1
    assert problems[0].startswith("SyntaxError")


def test_os_import_is_rejected():
    problems = check_script("import os\n")
    assert any("importing `os` isn't allowed" in p for p in problems)


def test_submodule_and_from_imports_are_rejected():
    assert any("os.path" in p for p in check_script("import os.path\n"))
    assert any("subprocess" in p for p in check_script("from subprocess import run\n"))


def test_from_skidl_import_is_allowed():
    assert check_script("from skidl import Part\n") == []


def test_file_and_eval_calls_are_rejected():
    problems = check_script("f = open('x', 'w')\neval('2+2')\nexec('x=1')\n")
    assert len(problems) == 3
    assert all("isn't allowed" in p for p in problems)


def test_dunder_access_is_rejected():
    problems = check_script("cls = ().__class__.__bases__[0]\n")
    assert any("__class__" in p for p in problems)
    assert any("__bases__" in p for p in problems)


def test_several_problems_are_all_reported():
    problems = check_script("import socket\nimport os\nf = open('x')\n")
    assert len(problems) == 3


def test_an_invented_constructor_is_caught_before_the_script_runs():
    """Models like to call a part name as if it were a function."""
    problems = check_script('j = Connector_Screw_Terminal_01x02("IN", footprint="x")\n')
    assert len(problems) == 1
    assert "Connector_Screw_Terminal_01x02(...)` doesn't exist" in problems[0]
    assert 'Part("Library", "Symbol"' in problems[0]


def test_the_same_invented_name_is_only_reported_once():
    code = 'a = Foo("x")\nb = Foo("y")\nc = Foo("z")\n'
    assert len(check_script(code)) == 1


def test_names_the_script_defines_itself_are_fine():
    code = (
        "def decouple(net, gnd):\n"
        '    c = Part("Device", "C", value="100nF")\n'
        "    net += c[1]\n"
        "    gnd += c[2]\n"
        "    return c\n"
        'decouple(Net("VCC"), Net("GND"))\n'
        "caps = [decouple(Net(f'V{i}'), Net('GND')) for i in range(3)]\n"
    )
    assert check_script(code) == []


def test_skidl_api_and_builtins_are_fine():
    code = (
        'r = Part("Device", "R", dest=TEMPLATE)\n'
        'bank = 3 * r\n'
        'n = Net("VCC")\n'
        "print(len(bank), sorted([2, 1]), round(1.5))\n"
    )
    assert check_script(code) == []
