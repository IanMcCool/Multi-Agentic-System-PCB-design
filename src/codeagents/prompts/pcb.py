"""Prompts for the PCB design agents.

The hard-won domain knowledge lives here: the SKiDL subset the builder agent
should use, the KiCad conventions that keep ERC quiet (PWR_FLAG above all),
and a crib of the handful of symbols almost every board needs. Small local
models can't be trusted to remember any of it, and they can't be trusted to
invent symbol names either — hence the grounded list of real symbols that
`graph.design` searches out of the local libraries and pastes in.
"""

from __future__ import annotations

from codeagents.kicad.catalog import Symbol

Message = tuple[str, str]

# Staples that belong in every builder prompt with their real pins, whatever
# the board is. Keyword search is good at specialised parts ("AMS1117",
# "USB-C receptacle") but poor at generic ones: nothing in "10uF 35V ceramic
# capacitor" leads to `Device:C`, and a model left to guess reaches for the
# footprint library instead.
STAPLE_SYMBOLS: list[tuple[str, str]] = [
    ("Device", "R"),
    ("Device", "C"),
    ("Device", "C_Polarized"),
    ("Device", "LED"),
    ("Device", "D"),
    ("Device", "Crystal"),
    ("power", "PWR_FLAG"),
    ("power", "GND"),
    ("power", "+3V3"),
    ("power", "+5V"),
    ("Connector_Generic", "Conn_01x02"),
    ("Connector_Generic", "Conn_01x03"),
    ("Connector_Generic", "Conn_01x04"),
    ("Connector_Generic", "Conn_01x06"),
    ("Connector_Generic", "Conn_01x08"),
    ("Switch", "SW_Push"),
]

FOOTPRINT_HINTS = """\
- Resistor_SMD:R_0805_2012Metric, Capacitor_SMD:C_0805_2012Metric
- LED_SMD:LED_0805_2012Metric, Diode_SMD:D_SOD-123
- Package_TO_SOT_SMD:SOT-223-3_TabPin2 (AMS1117), Package_TO_SOT_SMD:SOT-23
- Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical (change 1x02 to match the pin count)
- Button_Switch_SMD:SW_SPST_TL3342, Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm

Those are FOOTPRINT libraries, and they are not symbol libraries. A capacitor
is `Part("Device", "C", footprint="Capacitor_SMD:C_0805_2012Metric")` - there
is no `Part("Capacitor_SMD", ...)`.\
"""

SKIDL_CRIB = """\
SKiDL essentials (skidl is already imported for you):

    r1 = Part("Device", "R", value="330", footprint="Resistor_SMD:R_0805_2012Metric")
    u1 = Part("Regulator_Linear", "AMS1117-3.3", footprint="Package_TO_SOT_SMD:SOT-223-3_TabPin2")
    vin, v33, gnd = Net("VIN"), Net("+3V3"), Net("GND")

    vin += u1["VI"]          # connect by pin name
    v33 += u1["VO"]
    gnd += u1[1]             # or by pin number
    v33 += c1[1], c2[1]      # several pins onto one net at once
    vin & r1 & led1 & gnd    # series chain through two-pin parts

    r_array = 3 * Part("Device", "R", value="10k", footprint="Resistor_SMD:R_0805_2012Metric")

Rules that matter:
- Give every part a footprint= and, where it means anything, a value=.
- A net fed from outside the board (a connector pin, a battery, a regulator
  input) must also carry a PWR_FLAG, or KiCad ERC fails with
  "Input Power pin not driven by any Output Power pins":
      flag = Part("power", "PWR_FLAG")
      vin += flag[1]
  Add one per externally-fed rail, GND included. A `power:GND` or `power:+3V3`
  symbol is only a label and does NOT count as a driver.
- Power symbols (anything from the `power` library) never take a footprint=.
- Decouple every IC: a 100nF from each supply pin to GND, plus bulk (1uF-10uF)
  at a regulator's input and output.
- Current-limit every LED with a series resistor.
- Tie unused logic inputs somewhere; don't leave inputs floating.
- Name nets after what they carry (VIN, +3V3, GND, SDA, SCL).\
"""

WORKED_EXAMPLE = """\
A complete example of what your answer should look like - a 5V to 3.3V board:

```python
vin, v33, gnd = Net("VIN"), Net("+3V3"), Net("GND")

j_in = Part("Connector_Generic", "Conn_01x02", value="5V in",
            footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical")
u1 = Part("Regulator_Linear", "AMS1117-3.3", footprint="Package_TO_SOT_SMD:SOT-223-3_TabPin2")
c_in = Part("Device", "C", value="10uF", footprint="Capacitor_SMD:C_0805_2012Metric")
c_out = Part("Device", "C", value="10uF", footprint="Capacitor_SMD:C_0805_2012Metric")
c_bypass = Part("Device", "C", value="100nF", footprint="Capacitor_SMD:C_0805_2012Metric")
r_led = Part("Device", "R", value="1k", footprint="Resistor_SMD:R_0805_2012Metric")
d_led = Part("Device", "LED", value="green", footprint="LED_SMD:LED_0805_2012Metric")
j_out = Part("Connector_Generic", "Conn_01x04",
             footprint="Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical")
flag_vin = Part("power", "PWR_FLAG")
flag_gnd = Part("power", "PWR_FLAG")

vin += j_in[1], u1["VI"], c_in[1], flag_vin[1]
v33 += u1["VO"], c_out[1], c_bypass[1], j_out[1], j_out[2]
gnd += j_in[2], u1["GND"], c_in[2], c_out[2], c_bypass[2], j_out[3], j_out[4], flag_gnd[1]

v33 & r_led & d_led & gnd
```

Note every part comes from Part(...), every value is a quoted string, and both
externally-fed rails carry a PWR_FLAG.\
"""

SYSTEM_PLANNER = (
    "You are a pragmatic electronics design engineer. Turn the user's board description into a short, "
    "buildable plan for a SCHEMATIC only - no board layout, no routing.\n\n"
    "Answer in exactly these three sections and nothing else:\n"
    "PARTS:\n"
    "- one line per part, each a short generic description with its value, e.g. "
    "'- 3.3V LDO regulator', '- 100nF ceramic capacitor', '- 2-pin screw terminal'\n"
    "NETS:\n"
    "- one line per net, naming what connects to it\n"
    "NOTES:\n"
    "- assumptions, the supply voltage and current, anything the user should confirm\n\n"
    "Prefer simple, conventional circuits built from common parts. Include decoupling capacitors for every "
    "IC and a series resistor for every LED. Keep the whole plan under 25 lines. Don't quote datasheet "
    "figures (voltage or current ratings) unless you are certain of them."
)

SYSTEM_BUILDER = (
    "You are an expert at SKiDL, the Python library that generates KiCad netlists and schematics.\n"
    "You write ONLY the body of the circuit script. Reply with a single fenced python code block and at "
    "most one sentence outside it.\n\n"
    "Hard constraints:\n"
    "1. Do NOT write any import statements. `skidl` is already imported and the KiCad version is set.\n"
    "2. Do NOT call ERC(), generate_netlist(), generate_xml() or generate_schematic(). Those run "
    "automatically after your code.\n"
    "3. Use ONLY symbols listed under AVAILABLE SYMBOLS or COMMON PARTS, spelled exactly as shown. Never "
    "invent a symbol, a library name or a pin.\n"
    "4. Every component is created with `Part(\"Library\", \"Symbol\", ...)`. There is NO constructor named "
    "after a part or a library: `Conn_01x02(...)` or `Regulator_Linear_AMS1117(...)` are not real.\n"
    "5. Every value is a quoted string: `value=\"10uF\"`, `value=\"330\"`. Never write a bare number with a "
    "unit suffix like 10uF or 330R - that isn't valid Python.\n"
    "6. No file, OS or network access of any kind.\n"
    "7. Keep it under 70 lines."
)

SYSTEM_FIXER = (
    "You are an expert at SKiDL and KiCad. A circuit script failed its automatic checks. Return a corrected "
    "version of the WHOLE script body in a single fenced python code block, changing as little as possible. "
    "Do not redesign the board.\n\n"
    "The same hard constraints apply: no imports, no ERC()/generate_*() calls, every component made with "
    "`Part(\"Library\", \"Symbol\", ...)` using only symbols from the AVAILABLE SYMBOLS list spelled exactly, "
    "quoted string values, and no file or network access. Remember that `Capacitor_SMD`, `Resistor_SMD` and "
    "`LED_SMD` are footprint libraries: the symbols are `Device:C`, `Device:R` and `Device:LED`."
)

SYSTEM_REVIEWER = (
    "You are a senior hardware engineer reviewing a colleague's circuit before it is built. Judge whether it "
    "matches the requested design and is electrically sound: missing decoupling, missing pull-ups, an LED "
    "without a current limit, a regulator without its capacitors, floating inputs, swapped pins, a wrong "
    "resistor value.\n\n"
    "Reply with a first line of exactly 'VERDICT: accept' or 'VERDICT: revise', then a few short bullet "
    "points. Only ask for changes that matter electrically - this is a schematic, not a layout, so don't "
    "comment on placement or routing."
)

SYSTEM_LIBRARIAN = (
    "You are a knowledgeable electronics assistant helping with KiCad and circuit design. Answer clearly and "
    "concisely. When the question is about a specific part, prefer the symbols listed in the context, and say "
    "so plainly if the right part isn't among them. You can't run KiCad or open files yourself."
)


def describe_symbols(symbols: list[Symbol], pin_limit: int = 30) -> str:
    """The grounded symbol list pasted into builder prompts."""
    lines = []
    for symbol in symbols:
        description = f" - {symbol.description}" if symbol.description else ""
        lines.append(f"- {symbol.ref} [pins: {symbol.pin_summary(pin_limit)}]{description}")
    return "\n".join(lines)


def build_planner_messages(request: str) -> list[Message]:
    return [("system", SYSTEM_PLANNER), ("human", f"Board to design:\n{request}")]


def build_builder_messages(
    request: str,
    plan: str,
    symbols_context: str,
    problems: list[str] | None = None,
    previous_code: str | None = None,
    review_feedback: str | None = None,
) -> list[Message]:
    """Prompt for writing (or repairing) the SKiDL circuit."""
    # When repairing, keep the prompt short: the previous script plus the exact
    # complaints. A 7B model handed the full crib, example and plan again tends
    # to wander off and rewrite the board instead of fixing the two lines named.
    fixing = bool(problems or review_feedback)
    parts = [f"Board to design:\n{request}"]
    if plan and not fixing:
        parts.append(f"Design plan:\n{plan}")
    parts.append(f"AVAILABLE SYMBOLS (use only these, exactly as written):\n{symbols_context}")
    if not fixing:
        parts.append(f"Footprints you can use:\n{FOOTPRINT_HINTS}")
        parts.append(SKIDL_CRIB)
        parts.append(WORKED_EXAMPLE)
    if previous_code:
        parts.append(f"Your previous script:\n```python\n{previous_code}\n```")
    if problems:
        listed = "\n".join(f"- {p}" for p in problems)
        parts.append(
            f"It failed these automatic checks:\n{listed}\n"
            "Fix exactly these problems and return the whole script. Change nothing else."
        )
    elif review_feedback:
        parts.append(f"A reviewer asked for changes:\n{review_feedback}\nApply them and return the whole script.")

    system = SYSTEM_FIXER if fixing else SYSTEM_BUILDER
    return [("system", system), ("human", "\n\n".join(p for p in parts if p))]


def build_reviewer_messages(request: str, plan: str, code: str) -> list[Message]:
    content = (
        f"Requested board:\n{request}\n\nPlan:\n{plan}\n\nCircuit script:\n```python\n{code}\n```"
    )
    return [("system", SYSTEM_REVIEWER), ("human", content)]


def build_erc_help_messages(schematic_name: str, violations: list[str]) -> list[Message]:
    """Ask for a plain-English explanation of a schematic's ERC violations."""
    listed = "\n".join(f"- {item}" for item in violations) or "- (none)"
    content = (
        f"KiCad's ERC reported these violations for `{schematic_name}`:\n{listed}\n\n"
        "For each one, explain in a sentence what it means and what to change in the schematic to clear it. "
        "Be concrete about the fix (add a PWR_FLAG, connect the pin, set a net class). Don't invent violations "
        "that aren't listed."
    )
    return [("system", SYSTEM_LIBRARIAN), ("human", content)]


def build_librarian_messages(
    question: str, symbols_context: str, history: list[dict[str, str]] | None = None
) -> list[Message]:
    roles = {"user": "human", "assistant": "ai"}
    turns = [(roles[m["role"]], m["content"]) for m in (history or [])[-12:] if m["role"] in roles]
    context = (
        f"Symbols found in the local KiCad libraries for this question:\n{symbols_context}"
        if symbols_context
        else ""
    )
    human = f"{context}\n\nQuestion: {question}" if context else question
    return [("system", SYSTEM_LIBRARIAN), *turns, ("human", human)]
