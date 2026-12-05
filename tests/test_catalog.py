"""Tests for the KiCad symbol catalog: parsing, search and caching."""

from __future__ import annotations

from codeagents.kicad.catalog import Catalog, Pin, Symbol, build_catalog, load_catalog, parse_library, save_catalog

LIBRARY = """\
(kicad_symbol_lib
	(version 20231120)
	(generator "kicad_symbol_editor")
	(symbol "R"
		(property "Reference" "R" (at 2.032 0 90))
		(property "Description" "Resistor" (at 0 0 0))
		(property "ki_keywords" "R res resistor" (at 0 0 0))
		(property "ki_fp_filters" "R_*" (at 0 0 0))
		(symbol "R_0_1"
			(rectangle (start -1.016 -2.54) (end 1.016 2.54))
		)
		(symbol "R_1_1"
			(pin passive line (at 0 3.81 270) (length 1.27)
				(name "~" (effects (font (size 1.27 1.27))))
				(number "1" (effects (font (size 1.27 1.27))))
			)
			(pin passive line (at 0 -3.81 90) (length 1.27)
				(name "~" (effects (font (size 1.27 1.27))))
				(number "2" (effects (font (size 1.27 1.27))))
			)
		)
	)
	(symbol "R_Small"
		(extends "R")
		(property "Description" "Resistor, small symbol" (at 0 0 0))
	)
	(symbol "USB_C_Receptacle"
		(property "Description" "USB Type-C receptacle" (at 0 0 0))
		(property "ki_keywords" "usb universal serial bus type-C" (at 0 0 0))
		(symbol "USB_C_Receptacle_1_1"
			(pin power_in line (at -20 0 0) (length 2.54)
				(name "VBUS" (effects (font (size 1.27 1.27))))
				(number "A4" (effects (font (size 1.27 1.27))))
			)
			(pin passive line (at -20 -2.54 0) (length 2.54)
				(name "GND" (effects (font (size 1.27 1.27))))
				(number "A1" (effects (font (size 1.27 1.27))))
			)
		)
	)
)
"""


def _library(tmp_path, name: str = "Device"):
    path = tmp_path / f"{name}.kicad_sym"
    path.write_text(LIBRARY, encoding="utf-8")
    return path


def test_parses_top_level_symbols_only(tmp_path):
    symbols = parse_library(_library(tmp_path))
    assert [s.name for s in symbols] == ["R", "R_Small", "USB_C_Receptacle"]


def test_parses_pins_names_and_numbers(tmp_path):
    resistor = next(s for s in parse_library(_library(tmp_path)) if s.name == "R")
    assert [(p.number, p.name, p.type) for p in resistor.pins] == [("1", "~", "passive"), ("2", "~", "passive")]
    assert resistor.description == "Resistor"
    assert resistor.fp_filters == "R_*"
    assert resistor.pin_summary() == "1, 2"


def test_named_pins_show_in_the_summary(tmp_path):
    usb = next(s for s in parse_library(_library(tmp_path)) if s.name == "USB_C_Receptacle")
    assert usb.pin_summary() == "A4:VBUS, A1:GND"


def test_derived_symbol_inherits_pins_from_its_base(tmp_path):
    small = next(s for s in parse_library(_library(tmp_path)) if s.name == "R_Small")
    assert [p.number for p in small.pins] == ["1", "2"]
    assert small.description == "Resistor, small symbol"  # its own description wins
    assert small.keywords == "R res resistor"  # inherited


def test_build_catalog_covers_every_library(tmp_path):
    _library(tmp_path, "Device")
    _library(tmp_path, "Connector")
    catalog = build_catalog(tmp_path)
    assert len(catalog) == 6
    assert catalog.libraries == ["Connector", "Device"]
    assert catalog.get("Device", "R") is not None
    assert catalog.get("Device", "r") is not None  # case-insensitive lookup
    assert catalog.get("Device", "NotHere") is None


def test_save_and_load_round_trip(tmp_path):
    _library(tmp_path)
    catalog = build_catalog(tmp_path)
    path = tmp_path / "catalog.json"
    save_catalog(catalog, path)
    loaded = load_catalog(path, tmp_path)
    assert loaded is not None
    assert len(loaded) == len(catalog)
    assert loaded.get("Device", "R").pins == catalog.get("Device", "R").pins


def test_load_rejects_a_catalog_for_another_symbol_folder(tmp_path):
    _library(tmp_path)
    path = tmp_path / "catalog.json"
    save_catalog(build_catalog(tmp_path), path)
    assert load_catalog(path, tmp_path / "elsewhere") is None


def test_load_missing_or_corrupt_returns_none(tmp_path):
    assert load_catalog(tmp_path / "nope.json") is None
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert load_catalog(corrupt) is None


# --- search ---------------------------------------------------------------


def _catalog() -> Catalog:
    return Catalog(
        "dir",
        [
            Symbol("Device", "R", "Resistor", "R res resistor", pins=(Pin("1", "~", "passive"),)),
            Symbol("Device", "Crystal", "Two pin crystal", "quartz resonator"),
            Symbol("Oscillator", "ASCO", "Oscillator", "crystal oscillator clock"),
            Symbol("Connector", "USB_C_Receptacle", "USB Type-C receptacle", "usb type-c"),
            Symbol("power", "PWR_FLAG", "Power flag", "flag power"),
        ],
    )


def test_search_normalises_separators():
    # "USB-C" must find "USB_C_Receptacle".
    assert [s.ref for s in _catalog().search("usb-c receptacle")] == ["Connector:USB_C_Receptacle"]


def test_search_matches_on_some_words_not_all():
    hits = [s.ref for s in _catalog().search("power flag symbol")]
    assert hits[0] == "power:PWR_FLAG"


def test_search_prefers_a_hit_in_the_name_over_one_in_keywords():
    # Device:Crystal names it; Oscillator:ASCO only lists it as a keyword.
    assert [s.ref for s in _catalog().search("16MHz crystal")][0] == "Device:Crystal"


def test_search_empty_query_and_no_match():
    catalog = _catalog()
    assert catalog.search("   ") == []
    assert catalog.search("zzzz-nonexistent") == []


def _noisy_catalog() -> Catalog:
    """Includes the near-spellings that made earlier suggestions useless."""
    return Catalog(
        "dir",
        [
            Symbol("Device", "R", "Resistor", "res resistor"),
            Symbol("Device", "C", "Unpolarized capacitor", "cap capacitor"),
            Symbol("Device", "Resonator", "Ceramic resonator", "resonator"),
            Symbol("Device", "Memristor", "Memristor", "memristor"),
            Symbol("Device", "Thermistor", "Thermistor", "thermistor"),
            Symbol("Device", "Varistor", "Varistor", "varistor"),
        ],
    )


def test_suggest_finds_the_real_name_for_an_invented_one():
    # Device:R must survive the near-spellings of "Resistor".
    assert "Device:R" in _noisy_catalog().suggest("Device", "Resistor", 4)


def test_suggest_maps_a_footprint_style_name_to_the_real_symbol():
    """The model's favourite mistake: Part("Capacitor_SMD", "C_0805_2012Metric")."""
    suggestions = _noisy_catalog().suggest("Capacitor_SMD", "C_0805_2012Metric", 4)
    assert suggestions[0] == "Device:C"


def test_suggest_from_an_unknown_library_still_returns_something():
    assert _noisy_catalog().suggest("NoSuchLib", "Whatever", 3)
