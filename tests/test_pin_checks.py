"""Tests for checking pin references against the real symbols."""

from __future__ import annotations

from codeagents.kicad.catalog import Catalog, Pin, Symbol
from codeagents.pcb.checks import check_pin_references


def _catalog() -> Catalog:
    return Catalog(
        "dir",
        [
            Symbol("Connector_Generic", "Conn_01x04", pins=tuple(
                Pin(str(n), f"Pin_{n}", "passive") for n in range(1, 5)
            )),
            Symbol("Regulator_Linear", "AMS1117-3.3", pins=(
                Pin("3", "VI", "power_in"), Pin("1", "GND", "power_in"), Pin("2", "VO", "power_out"),
            )),
            Symbol("Device", "R", pins=(Pin("1", "~", "passive"), Pin("2", "~", "passive"))),
            Symbol("power", "PWR_FLAG", pins=(Pin("1", "pwr", "power_out"),)),
        ],
    )


def test_a_pin_that_does_not_exist_is_reported_with_the_real_ones():
    """The mistake that defeated the fixer: pin 5 of a 4-pin header."""
    code = 'j = Part("Connector_Generic", "Conn_01x04")\ngnd = Net("GND")\ngnd += j[5]\n'
    problems = check_pin_references(code, _catalog())
    assert len(problems) == 1
    assert "has no pin '5'" in problems[0]
    assert "1:Pin_1" in problems[0]  # tells it what is available
    assert "line 3" in problems[0]


def test_valid_numbers_and_names_pass():
    code = (
        'u = Part("Regulator_Linear", "AMS1117-3.3")\n'
        'j = Part("Connector_Generic", "Conn_01x04")\n'
        'n = Net("X")\n'
        'n += u["VI"], u["VO"], u[1], j[4], j["Pin_2"]\n'
    )
    assert check_pin_references(code, _catalog()) == []


def test_a_wrong_pin_name_is_reported():
    code = 'u = Part("Regulator_Linear", "AMS1117-3.3")\nn = Net("X")\nn += u["VIN"]\n'
    problems = check_pin_references(code, _catalog())
    assert len(problems) == 1
    assert "no pin 'VIN'" in problems[0]
    assert "3:VI" in problems[0]


def test_parts_assigned_as_a_tuple_are_tracked():
    code = (
        'a, b = Part("power", "PWR_FLAG"), Part("power", "PWR_FLAG")\n'
        'n = Net("X")\n'
        'n += a[1], b[2]\n'
    )
    problems = check_pin_references(code, _catalog())
    assert len(problems) == 1
    assert "no pin '2'" in problems[0]


def test_the_same_mistake_is_reported_once():
    code = 'j = Part("Connector_Generic", "Conn_01x04")\nn = Net("X")\nn += j[5]\nn += j[5]\n'
    assert len(check_pin_references(code, _catalog())) == 1


def test_unknown_variables_computed_indices_and_nets_are_left_alone():
    code = (
        'mystery = something_else()\n'
        'j = Part("Connector_Generic", "Conn_01x04")\n'
        'n = Net("X")\n'
        "for i in range(4):\n"
        "    n += j[i + 1]\n"
        "n += mystery[99]\n"
    )
    assert check_pin_references(code, _catalog()) == []


def test_unparseable_code_is_not_this_checks_problem():
    assert check_pin_references("j = Part(", _catalog()) == []


def test_a_footprint_on_a_power_symbol_is_not_a_blocking_problem():
    """The output stage strips those, so they mustn't cost a retry."""
    code = 'f = Part("power", "PWR_FLAG", footprint="Power_Symbol:Power_Symbol")\n'
    assert check_pin_references(code, _catalog()) == []
