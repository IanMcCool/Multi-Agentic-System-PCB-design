"""A searchable index of the local KiCad symbol libraries.

This is the grounding layer for the design agents. A small model asked for "a
3.3 V regulator" will happily invent a symbol name and pin numbers that don't
exist, so instead the pipeline searches this catalog and puts *real*
`Library:Symbol` names and their actual pin names into the prompt, then
refuses to run any script that references a symbol which isn't here.

The libraries are ~200 MB of s-expressions, so the catalog is parsed once and
cached as JSON under ~/.codeagents/.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from codeagents.paths import CATALOG_PATH

CATALOG_FORMAT = 1
# Called with (fraction done, message).
ProgressFn = Callable[[float, str], None]


@dataclass(frozen=True)
class Pin:
    number: str
    name: str
    type: str

    def describe(self) -> str:
        return f"{self.number}:{self.name}" if self.name not in ("", "~") else self.number


@dataclass(frozen=True)
class Symbol:
    lib: str
    name: str
    description: str = ""
    keywords: str = ""
    fp_filters: str = ""
    pins: tuple[Pin, ...] = ()

    @property
    def ref(self) -> str:
        return f"{self.lib}:{self.name}"

    def pin_summary(self, limit: int = 40) -> str:
        shown = [p.describe() for p in self.pins[:limit]]
        if len(self.pins) > limit:
            shown.append(f"... (+{len(self.pins) - limit} more)")
        return ", ".join(shown) if shown else "(no pins)"


# --- parsing ----------------------------------------------------------------

_SYMBOL_START = re.compile(r'\(symbol\s+"([^"]+)"')
_PROPERTY = re.compile(r'\(property\s+"([^"]+)"\s+"((?:[^"\\]|\\.)*)"')
_EXTENDS = re.compile(r'\(extends\s+"([^"]+)"')
_PIN_START = re.compile(r"\(pin\s+(\S+)\s+(\S+)")
_NAME = re.compile(r'\(name\s+"((?:[^"\\]|\\.)*)"')
_NUMBER = re.compile(r'\(number\s+"([^"]*)"')
_NON_WORD = re.compile(r"[^a-z0-9.+]+")


def _normalise(text: str) -> str:
    """Lowercase, with separators flattened, so USB-C == USB_C == "usb c"."""
    return _NON_WORD.sub(" ", text.lower()).strip()


def _unescape(text: str) -> str:
    return text.replace('\\"', '"').replace("\\n", " ").replace("\\\\", "\\")


def _top_level_symbol_blocks(text: str) -> Iterator[tuple[str, str]]:
    """Yield (symbol name, block text) for each symbol at the top level of a
    `.kicad_sym` file, skipping the nested per-unit sub-symbols.

    KiCad writes one indent level per nesting level, so the shallowest
    `(symbol "..."` lines are the real symbols and anything indented further
    belongs to the one above it. Scanning lines keeps this quick: the stock
    libraries are a couple of hundred megabytes of text.
    """
    top_indent: int | None = None
    name: str | None = None
    buffer: list[str] = []
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith('(symbol "'):
            indent = len(line) - len(stripped)
            if top_indent is None:
                top_indent = indent
            if indent == top_indent:
                if name is not None:
                    yield name, "".join(buffer)
                match = _SYMBOL_START.match(stripped)
                name = match.group(1) if match else None
                buffer = [line]
                continue
        if name is not None:
            buffer.append(line)
    if name is not None:
        yield name, "".join(buffer)


def _parse_pins(block: str) -> list[Pin]:
    pins: list[Pin] = []
    for match in _PIN_START.finditer(block):
        window = block[match.end() : match.end() + 400]
        name = _NAME.search(window)
        number = _NUMBER.search(window)
        if number is None:
            continue
        pins.append(Pin(number=number.group(1), name=_unescape(name.group(1)) if name else "~", type=match.group(1)))
    return pins


def parse_library(path: Path) -> list[Symbol]:
    """Every symbol in one `.kicad_sym` file, with inherited pins resolved."""
    lib = path.stem
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    raw: dict[str, dict] = {}
    order: list[str] = []
    for name, block in _top_level_symbol_blocks(text):
        properties = {key: _unescape(value) for key, value in _PROPERTY.findall(block)}
        extends = _EXTENDS.search(block)
        raw[name] = {
            "description": properties.get("Description", ""),
            "keywords": properties.get("ki_keywords", ""),
            "fp_filters": properties.get("ki_fp_filters", ""),
            "extends": extends.group(1) if extends else "",
            "pins": _parse_pins(block),
        }
        order.append(name)

    symbols: list[Symbol] = []
    for name in order:
        entry = raw[name]
        base = raw.get(entry["extends"]) if entry["extends"] else None
        pins = entry["pins"] or (base["pins"] if base else [])
        symbols.append(
            Symbol(
                lib=lib,
                name=name,
                description=entry["description"] or (base["description"] if base else ""),
                keywords=entry["keywords"] or (base["keywords"] if base else ""),
                fp_filters=entry["fp_filters"] or (base["fp_filters"] if base else ""),
                pins=tuple(pins),
            )
        )
    return symbols


# --- catalog ----------------------------------------------------------------


class Catalog:
    def __init__(self, symbol_dir: str, symbols: list[Symbol]) -> None:
        self.symbol_dir = symbol_dir
        self.symbols = symbols
        self._by_ref = {s.ref.lower(): s for s in symbols}
        self._by_lib: dict[str, list[Symbol]] = {}
        for symbol in symbols:
            self._by_lib.setdefault(symbol.lib, []).append(symbol)

    def __len__(self) -> int:
        return len(self.symbols)

    @property
    def libraries(self) -> list[str]:
        return sorted(self._by_lib)

    def get(self, lib: str, name: str) -> Symbol | None:
        return self._by_ref.get(f"{lib}:{name}".lower())

    def search(self, query: str, limit: int = 12) -> list[Symbol]:
        """Keyword search over symbol names, keywords and descriptions.

        Names and queries are both normalised (`USB-C` and `USB_C` are the same
        thing here), and symbols matching only some of the words still count:
        "pin header 2" should find a 2-pin header even though no symbol says
        "header". More words matched wins, then a name match beats a keyword
        or description match.
        """
        tokens = [t for t in _normalise(query).split() if t]
        if not tokens:
            return []
        phrase = " ".join(tokens)
        scored: list[tuple[int, int, int, str, Symbol]] = []
        for symbol in self.symbols:
            name = _normalise(symbol.name)
            haystack = f"{name} {_normalise(symbol.keywords)} {_normalise(symbol.description)}"
            words = set(haystack.split())
            # One- and two-letter tokens have to match a whole word: the "C" of
            # "USB-C" shouldn't hit every symbol with a c in its description.
            matched = sum(1 for token in tokens if (token in words if len(token) <= 2 else token in haystack))
            if not matched:
                continue
            if name == phrase:
                tier = 0
            elif name.startswith(phrase):
                tier = 1
            elif phrase in name:
                tier = 2
            elif all(token in name for token in tokens):
                tier = 3
            elif any(token in name for token in tokens):
                # A word in the symbol's own name beats one buried in keywords:
                # "16MHz crystal" should reach Device:Crystal, not an oscillator
                # that merely lists "crystal" among its keywords.
                tier = 4
            elif all(token in haystack for token in tokens):
                tier = 5
            else:
                tier = 6
            scored.append((-matched, tier, len(symbol.name), symbol.ref, symbol))
        scored.sort(key=lambda item: item[:4])
        return [item[4] for item in scored[:limit]]

    def suggest(self, lib: str, name: str, limit: int = 5) -> list[str]:
        """Closest real symbols to a name that doesn't exist, for error messages.

        An invented name is usually descriptive ("Resistor") or borrowed from a
        footprint ("C_0805_2012Metric") rather than a typo of the real one, so
        spelling distance alone is no good: the words of the name are searched
        too, and its first word on its own, which is what turns
        `Capacitor_SMD:C_0805_2012Metric` into `Device:C`.
        """
        candidates: list[str] = []
        in_lib = self._by_lib.get(lib)
        if in_lib:
            names = [s.name for s in in_lib]
            # Only half the slots: "Resistor" is spelled like Resonator,
            # Memristor and Thermistor, which would otherwise crowd out the
            # Device:R that the search below actually finds.
            close = difflib.get_close_matches(name, names, n=max(1, limit // 2), cutoff=0.4)
            candidates += [f"{lib}:{n}" for n in close]
        words = _normalise(name).split()
        if words:
            candidates += [s.ref for s in self.search(" ".join(words), limit)]
            candidates += [s.ref for s in self.search(words[0], 3)]
        ordered = list(dict.fromkeys(candidates))[:limit]
        return ordered or [s.ref for s in self.symbols[:limit]]


def build_catalog(symbol_dir: Path, progress: ProgressFn | None = None) -> Catalog:
    files = sorted(symbol_dir.glob("*.kicad_sym"))
    symbols: list[Symbol] = []
    for index, path in enumerate(files, 1):
        symbols.extend(parse_library(path))
        if progress is not None:
            progress(index / max(len(files), 1), f"Indexed {index}/{len(files)} libraries ({len(symbols)} symbols)")
    return Catalog(str(symbol_dir), symbols)


def save_catalog(catalog: Catalog, path: Path = CATALOG_PATH) -> None:
    payload = {
        "format": CATALOG_FORMAT,
        "symbol_dir": catalog.symbol_dir,
        "symbols": [
            {
                "l": s.lib,
                "n": s.name,
                "d": s.description,
                "k": s.keywords,
                "f": s.fp_filters,
                "p": [[p.number, p.name, p.type] for p in s.pins],
            }
            for s in catalog.symbols
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".catalog-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def load_catalog(path: Path = CATALOG_PATH, symbol_dir: Path | None = None) -> Catalog | None:
    """Load the cached catalog, or None if it's missing, stale or unreadable."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["format"] != CATALOG_FORMAT:
            return None
        if symbol_dir is not None and payload["symbol_dir"] != str(symbol_dir):
            return None
        symbols = [
            Symbol(
                lib=item["l"],
                name=item["n"],
                description=item.get("d", ""),
                keywords=item.get("k", ""),
                fp_filters=item.get("f", ""),
                pins=tuple(Pin(number=p[0], name=p[1], type=p[2]) for p in item.get("p", [])),
            )
            for item in payload["symbols"]
        ]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    return Catalog(payload["symbol_dir"], symbols)
