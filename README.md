# codeagents

A local, multi-agent PCB design assistant. Describe a board in plain English
and it produces a **KiCad 9 schematic, netlist and BOM**, checked by KiCad's
own Electrical Rules Check. Small [Ollama](https://ollama.com) models do the
thinking, [LangGraph](https://github.com/langchain-ai/langgraph) orchestrates
them, [SKiDL](https://github.com/devbisme/skidl) turns their work into real
KiCad files, and you choose which model plays each role from a Streamlit UI.

It designs schematics, not board layouts. You place and route in KiCad.

## The agents

| Agent | What it does |
|---|---|
| Design planner | Turns your description into a parts list and a net-by-net plan. |
| Circuit builder | Writes a SKiDL script for the circuit, using only symbols that exist in your libraries. |
| Fixer | Repairs the script when a check, the SKiDL run, or KiCad's ERC complains. |
| Librarian | Answers part and library questions on the Library and Chat pages. |
| Design reviewer | Optional pass before building: missing decoupling, unlimited LEDs, floating inputs. |

Pick the model for each on the **Settings** page, from the models installed in
your Ollama.

## Why it can be trusted with small models

Three stages of every design involve no model at all, and a 7B model's
mistakes have to survive all of them:

1. **Static checks** — the script is parsed, screened against a strict
   allowlist (only `skidl` and `math`; no filesystem, network or OS access),
   and every `Part("Lib","Symbol")` is looked up in your real symbol
   libraries. An invented part never even runs.
2. **The run** — SKiDL executes in an isolated process, in its own folder,
   under a timeout, and must actually produce a schematic.
3. **KiCad's ERC** — `kicad-cli sch erc` passes judgement on the result.

Whatever they report goes back to the fixer, up to the attempt limit. A design
that still has violations is delivered anyway, with a warning — a schematic you
can open and finish beats nothing.

Just as important is what is *not* sent back, because a 7B model asked to fix
something it can't will happily rewrite a working circuit into a broken one:

- `lib_symbol_mismatch` — SKiDL embeds its own symbol copies, which never
  byte-match KiCad's library. KiCad offers to update them when you open the file.
- `footprint_link_issues` — a footprint string that doesn't resolve to a
  configured library. This pipeline validates symbols, never footprints, so
  footprints are yours to confirm in KiCad.
- Drawing artifacts (an unrouted pin, two labels on one wire). SKiDL places and
  routes the schematic with a randomised algorithm, and when its own
  circuit-level ERC is clean, these describe the drawing rather than the
  circuit. The netlist is authoritative.

That placer is worth knowing about generally, because it is the least reliable
part of this pipeline. The same script fails to draw roughly one run in five,
so the output stage retries a few times — but the difficulty is also
circuit-dependent: some circuits it draws every time, and others it fails to
draw on every attempt, even though the netlist is perfectly good.

When it can't draw, you get the netlist and BOM with an explanation instead of
a schematic. KiCad imports a netlist straight into a board, so the design isn't
lost; rewording the board or designing again often produces a circuit it can
draw.

## Requirements

- Python >= 3.10
- **KiCad 7 or newer** (tested against KiCad 9). Found automatically on
  Windows, or set the path to `kicad-cli` in Settings.
- A running Ollama server (`ollama serve`)
- Models pulled for the defaults, or pick others in Settings:
  `qwen2.5:7b`, `qwen2.5-coder:7b`

On a 6 GB GPU only one 7B model fits at a time, so Ollama swaps them between
stages and a design takes a couple of minutes.

## Install and run

```bash
pip install -e ".[dev]"
codeagents-ui
```

Then open http://localhost:8501 and start on the **Design** page.

The first run indexes your symbol libraries (~22,000 symbols, about 10
seconds) and caches the result.

## Pages

- **Design** — describe a board, watch the agents work, get a schematic
  preview, the files, the SKiDL script and the ERC result.
- **Review** — run ERC on any `.kicad_sch`, including ones you drew yourself,
  and have the violations explained.
- **Library** — search your symbol libraries. Shows real pin names, which is
  what keeps the agents honest.
- **Chat** — an electronics assistant, grounded with matching symbols.
- **Settings** — models per agent, KiCad paths, output folder, Ollama Cloud.

## What gets written where

Generated projects go to the output folder from Settings (by default
`~/Documents/kicad-designs/<name>-<timestamp>/`), one folder per design,
containing the schematic, netlist, BOM, PDF, SVG preview, the SKiDL script and
your original description.

The app's own state lives under `~/.codeagents/`: `settings.json`,
`kicad_catalog.json` (the symbol index), and `cloud_state.json` if a cloud
call ever fails.

**It runs model-written Python.** That's the deal that produces real KiCad
files. The allowlist plus the isolated process is a guard against a small
model's mistakes, not a security sandbox for hostile code — so read the script
(it's saved beside the output, and shown in the UI) before reusing it
elsewhere.

## Ollama Cloud, with automatic fallback (optional)

Ollama hosts models far larger than a 6 GB GPU can run, with a limited free
tier. Set it up once:

```bash
ollama signin
ollama pull gpt-oss:120b-cloud
```

Then in **Settings**, tick "Use a cloud model", pick the `-cloud` model, and
choose which agents use it. Each agent's local model stays configured as its
fallback.

- A cloud call that fails before producing any text falls back to the local
  model, and the page says it did.
- The cloud model then goes on a cooldown so later requests skip it: 5h for a
  session limit, 24h for the weekly cap, 15m if you aren't signed in, 2m for a
  network blip. Cooldowns always expire, and Settings can clear one early.
- Cloud prompts leave your machine. Local models keep everything on it.

## Also in the package

The earlier Python code-suggestion assistant is still here: the `codeagents`
CLI (`codeagents "write a function that reverses a string"`) and the
document-search helpers under `knowledge/`. They aren't part of the PCB pages.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

The tests inject fake models, fake SKiDL runs and fake ERC results, so the
suite needs neither Ollama nor KiCad.
