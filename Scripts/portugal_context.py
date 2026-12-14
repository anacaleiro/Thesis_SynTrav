# Portugal context injection blocks for the SynTrav Oeiras transferability experiment.
#
# Injection points:
#   FULL  -> DAILY_PLAN_PROMPT_PT,       after </MOBILITY PATTERNS>
#   SHORT -> RECURSIVE_REASONING_PROMPT_PT, after </MOBILITY PATTERNS>
#
# build_portugal_context(condition) assembles both strings for one of six
# ablation conditions, isolating which elements of the Oeiras-specific context
# drive behavioural shift away from the Dutch baseline:
#
#   condition             commuting stats   cycling treatment   ground truth
#   full (A)                    yes         soft   ("not a viable mode")   yes
#   no_commuting (B)             no         soft                          yes
#   no_cycling (C)               yes        omitted (no mention at all)   yes
#   minimal (D)                   no        omitted                      yes
#   strict_no_cycling (E)        yes        strict (explicit directive:  yes
#                                             "Do not generate any
#                                              cycling trips")
#   no_ground_truth (F)          yes         soft (same as A)             no
#
# E isolates a third dimension the original 2x2 doesn't cover: instruction
# strength. A merely describes cycling as impractical; E adds an outright
# command on top of the same descriptive line, with everything else (commuting
# stats, distance tables, walking-threshold wording) held identical to A — so
# any behavioural difference between A and E is attributable only to the
# directive, not to also dropping/changing other content (unlike the old
# portugal_context_no_cycle.py / _strict.py, which changed the cycling wording
# and the walking-distance threshold at the same time).
#
# F isolates a fourth dimension: the IMOB modal ground truth block (Car
# 58.9% / Walking 23.0% / PT 15.8% / Cycling 0.5%) states the target mode
# split outright, which every other condition (including E) can simply echo
# rather than arrive at through the persona/commuting/cycling reasoning the
# rest of the prompt is meant to test. F drops only that block, holding
# commuting stats and cycling treatment identical to A — so any drop in
# realism from A to F is attributable to losing the explicit answer key, not
# to any of the other toggles.
#
# G ("bare_location") is the true floor: every block off (no ground truth, no
# distance tables, no commuting stats, no mobility narrative, no
# location-specific constraints). All the model is told is the one sentence
# "This person lives in Oeiras, AML, Portugal." — note this is NOT what
# "minimal" (D) is: D still carries the modal ground truth, distance tables,
# mobility narrative, and walking-threshold constraints; it only drops
# commuting stats and the cycling mention. G is the actual no-information
# baseline; D sits somewhere in between G and A.
#
# The IMOB distance tables by purpose/mode, the Taguspark / Linha de Cascais /
# A5 narrative, and the walking-threshold wording are identical across
# conditions A-F; only G drops them too.

_CONDITION_SPECS = {
    "full":              dict(include_commuting=True,  cycling_mode="soft",   include_ground_truth=True),
    "no_commuting":      dict(include_commuting=False, cycling_mode="soft",   include_ground_truth=True),
    "no_cycling":        dict(include_commuting=True,  cycling_mode="omit",   include_ground_truth=True),
    "minimal":           dict(include_commuting=False, cycling_mode="omit",   include_ground_truth=True),
    "strict_no_cycling": dict(include_commuting=True,  cycling_mode="strict", include_ground_truth=True),
    "no_ground_truth":   dict(include_commuting=True,  cycling_mode="soft",   include_ground_truth=False),
    "bare_location":     dict(include_commuting=False, cycling_mode="omit",   include_ground_truth=False,
                               include_distance_tables=False, include_mobility_narrative=False,
                               include_constraints=False),
    # C1: same prompt text as bare_location, AND the
    # Portugal code overrides are switched off (pt_overrides=False): Dutch verb
    # list with "Cycle to", no forced Train/Bus, no "public transport -> Train"
    # rule. C1 = Dutch persona + Dutch patterns + "lives in Oeiras", nothing else.
    "c1":                dict(include_commuting=False, cycling_mode="omit",   include_ground_truth=False,
                               include_distance_tables=False, include_mobility_narrative=False,
                               include_constraints=False, pt_overrides=False),
    
    # context_only_free: describes the SETTING only
    # (transport supply + geography), never an OUTCOME (no shares, distances, trip rates, commuting %, car ownership, cycling infrastructure) and no
    # behavioural directive. Same code path as c1 (pt_overrides=False), so context_only vs c1 differs ONLY in the _CONTEXT_ONLY_* text below.
    # the instruction asks for modes/distances that fit both the person (car access, household, income) and the location, instead of treating
    # mode as purely location-dependent. Run it with use_pattern=True ("FreeV2")and use_pattern=False ("FreeV2NoPat").
    "context_only_free":   dict(include_commuting=False, cycling_mode="omit",   include_ground_truth=False,
                               include_distance_tables=False, include_mobility_narrative=False,
                               include_constraints=False, pt_overrides=False, context_only=True,
                               free_reasoning=True, free_version=2),
}
CONDITIONS = tuple(_CONDITION_SPECS.keys())


def uses_pt_overrides(condition: str) -> bool:
    """True if the Portugal code overrides apply for this condition.
    Every condition except c1 keeps them on (unchanged behaviour)."""
    if condition not in _CONDITION_SPECS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    return _CONDITION_SPECS[condition].get("pt_overrides", True)


def uses_free_reasoning(condition: str) -> bool:
    """True only for context_free: Dutch anchors on mode and distance are removed.
    Every other condition is unchanged (False)."""
    if condition not in _CONDITION_SPECS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    return _CONDITION_SPECS[condition].get("free_reasoning", False)


def free_version(condition: str) -> int:
    """1 for context_free, 2 for context_free_v2 (0 for non-free conditions)."""
    if not uses_free_reasoning(condition):
        return 0
    return _CONDITION_SPECS[condition].get("free_version", 1)

_MODAL_GROUND_TRUTH = """\
Observed modal ground truth for AML (IMOB 2017 national travel survey):
- Car (driver + passenger): 58.9% of trips
- Walking (pedonal): ~23.0% of trips
- Public transport: 15.8% of trips
- Cycling: 0.5% of trips
- Average trips per day per mobile person: 2.60
- Dominant trip purposes: Work (30.8%), Shopping (19.8%)"""

_DISTANCE_TABLES = """\
AML mean one-way trip distances by purpose (IMOB 2017):
- Work: 29.5 min, 14.8 km
- Study: 23.6 min, 6.9 km
- Shopping: 16.7 min, 5.7 km
- Leisure: 28.0 min, 14.2 km
- Family accompaniment: 16.7 min, 7.1 km
- Personal matters: 16.9 km
- Intra-municipal trips (same municipality): mean 2.9 km in Oeiras
- Inter-municipal trips (crossing municipality): AML mean 16.4 km, 35 min

AML mean one-way trip distances by mode (IMOB 2017):
- Walking: 17 min, 1.5 km
- Bus (public): 45.8 min, 12.1 km
- Car (driver): 21.7 min, 12.8 km
- Car (passenger): 20.8 min, 13.4 km
- Train: 53.4 min, 19.1 km
- Metro: 39.7 min, 8.6 km"""

_COMMUTING_STATS = """\
Oeiras commuting structure (Census 2021):
- 51.1% of employed Oeiras residents work in another municipality (mainly Lisbon), vs. 44.1% AML average and 34.1% national average
- Only 42.7% work within Oeiras itself; intra-municipal work trips are the minority
- Consequence: most work trips are cross-municipal and long (~14–16 km); intra-municipal trips average 2.9 km and are typically local errands or short leisure
- Oeiras is both a residential suburb and a major employment hub, drawing 94 inbound commuters per 100 residents (AML mean: 65)"""

_MOBILITY_NARRATIVE_HEAD = [
    "- Taguspark is the dominant employment hub in the municipality; it is not walkable from most residential areas and requires either a car or the Linha de Cascais suburban rail",
    "- Linha de Cascais is the main public transport corridor, running along the coast through Oeiras to Lisbon",
    "- The A5 motorway is the dominant car-commuting route to Lisbon",
]
_CYCLING_NARRATIVE_LINE = (
    "- Dedicated cycling infrastructure is minimal (fewer than 20 km of lanes across "
    "the municipality); cycling is not a viable mode for most trips"
)
_MOBILITY_NARRATIVE_TAIL = [
    "- Car ownership in Oeiras is high relative to the Portuguese national average",
    "- Coastal leisure destinations (Estoril, Oeiras waterfront) are the primary recreation draw, reachable on foot from coastal residential areas or by Linha de Cascais",
]

_CYCLING_CONSTRAINT_LINE = "- usable cycling infrastructure is effectively absent"
_CYCLING_CONSTRAINT_LINE_STRICT = (
    "- Do not generate any cycling trips; usable cycling infrastructure is effectively absent"
)
_OTHER_CONSTRAINT_LINES = [
    "- For work, education, and service trips, prioritise car or public transport (Linha de Cascais) over walking",
    "- Walking is appropriate only for short local trips (e.g. reaching a nearby shop, park, or rail station)",
    "- For longer trips to Lisbon or along the coast, Linha de Cascais is a realistic alternative to car",
]

# context_only: transport supply and geography only (see _CONDITION_SPECS).
_CONTEXT_ONLY_FULL_BLOCK = """Transport supply and geography:
- Linha de Cascais suburban rail runs along the coast through Oeiras to Lisbon
- The A5 motorway connects Oeiras to Lisbon
- Taguspark is a major employment hub within the municipality
- Coastal leisure destinations (Estoril, Oeiras waterfront) lie along the coast"""
_CONTEXT_ONLY_SHORT_LINE = "Transport: Linha de Cascais rail to Lisbon, A5 motorway."

_SHORT_LOCATION = "Location: Oeiras, AML, Portugal."
_SHORT_MODAL_STATS = (
    "Modal ground truth (IMOB 2017): "
    "Car 58.9% | Walking ~23.0% | Public transport 15.8% | Cycling 0.5%. Average 2.60 trips/day."
)
_SHORT_DISTANCES = (
    "AML one-way trip distances by purpose (IMOB 2017): Work 14.8 km | Study 6.9 km | "
    "Shopping 5.7 km | Leisure 14.2 km | Family accompaniment 7.1 km | Personal 16.9 km\n"
    "AML one-way trip distances by mode (IMOB 2017): Walking 1.5 km | Bus 12.1 km | Car 12.8 km | Train 19.1 km"
)
_SHORT_COMMUTING = "Oeiras: 51% of workers commute to another municipality (mainly Lisbon); intra-municipal trips average 2.9 km."
_SHORT_CYCLING = "usable cycling infrastructure is effectively absent."
_SHORT_CYCLING_STRICT = "Do not select cycling. usable cycling infrastructure is effectively absent."
_SHORT_WALKING = (
    "Walking is only appropriate for short local trips. For longer trips to Lisbon or "
    "along the coast, public transport (Linha de Cascais) is a realistic alternative to car."
)


def build_portugal_context(condition: str):
    """Build (FULL, SHORT) context strings for one of the five ablation conditions.

    condition: one of CONDITIONS (see _CONDITION_SPECS). Everything except the
    commuting-stats block and the cycling treatment is held fixed across conditions.
    cycling_mode is one of "soft" (descriptive line only), "omit" (no mention),
    or "strict" (explicit "do not generate" directive added to the same line).
    """
    if condition not in _CONDITION_SPECS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    spec = _CONDITION_SPECS[condition]
    if spec.get("context_only"):
        full = (
            "\n<LOCATION CONTEXT>\n"
            "This person lives in Oeiras, Área Metropolitana de Lisboa (AML), Portugal.\n\n"
            + _CONTEXT_ONLY_FULL_BLOCK
            + "\n</LOCATION CONTEXT>\n"
        )
        short = ("\n<LOCATION CONTEXT>\n" + _SHORT_LOCATION + "\n"
                 + _CONTEXT_ONLY_SHORT_LINE + "\n</LOCATION CONTEXT>\n")
        return full, short
    include_commuting = spec["include_commuting"]
    cycling_mode = spec["cycling_mode"]
    include_ground_truth      = spec.get("include_ground_truth", True)
    include_distance_tables   = spec.get("include_distance_tables", True)
    include_mobility_narrative = spec.get("include_mobility_narrative", True)
    include_constraints       = spec.get("include_constraints", True)

    mobility_lines = list(_MOBILITY_NARRATIVE_HEAD)
    if cycling_mode in ("soft", "strict"):
        mobility_lines.append(_CYCLING_NARRATIVE_LINE)
    mobility_lines.extend(_MOBILITY_NARRATIVE_TAIL)
    mobility_block = "Oeiras mobility context:\n" + "\n".join(mobility_lines)

    if cycling_mode == "strict":
        constraint_lines = [_CYCLING_CONSTRAINT_LINE_STRICT] + _OTHER_CONSTRAINT_LINES
    elif cycling_mode == "soft":
        constraint_lines = [_CYCLING_CONSTRAINT_LINE] + _OTHER_CONSTRAINT_LINES
    else:  # "omit"
        constraint_lines = list(_OTHER_CONSTRAINT_LINES)
    constraints_block = "Location-specific constraints:\n" + "\n".join(constraint_lines)

    blocks = []
    if include_ground_truth:
        blocks.append(_MODAL_GROUND_TRUTH)
    if include_distance_tables:
        blocks.append(_DISTANCE_TABLES)
    if include_commuting:
        blocks.append(_COMMUTING_STATS)
    if include_mobility_narrative:
        blocks.append(mobility_block)
    if include_constraints:
        blocks.append(constraints_block)

    location_header = "This person lives in Oeiras, Área Metropolitana de Lisboa (AML), Portugal."
    if blocks:
        full = (
            "\n<LOCATION CONTEXT>\n"
            + location_header + "\n\n"
            + "\n\n".join(blocks)
            + "\n</LOCATION CONTEXT>\n"
        )
    else:
        full = "\n<LOCATION CONTEXT>\n" + location_header + "\n</LOCATION CONTEXT>\n"

    location_line = _SHORT_LOCATION
    if include_ground_truth:
        location_line = location_line + " " + _SHORT_MODAL_STATS
    short_lines = [location_line]
    if include_distance_tables:
        short_lines += ["", _SHORT_DISTANCES]
    if include_commuting:
        short_lines.append(_SHORT_COMMUTING)
    if include_constraints:
        if cycling_mode == "strict":
            tail_parts = [_SHORT_CYCLING_STRICT, _SHORT_WALKING]
        elif cycling_mode == "soft":
            tail_parts = [_SHORT_CYCLING, _SHORT_WALKING]
        else:  # "omit"
            tail_parts = [_SHORT_WALKING]
        short_lines.append("")
        short_lines.append(" ".join(tail_parts))

    short = "\n<LOCATION CONTEXT>\n" + "\n".join(short_lines) + "\n</LOCATION CONTEXT>\n"

    return full, short


# Backward-compatible defaults — condition "full" reproduces the original
# hand-written PORTUGAL_CONTEXT_FULL / PORTUGAL_CONTEXT_SHORT byte-for-byte,
# so existing imports and already-generated results are unaffected.
PORTUGAL_CONTEXT_FULL, PORTUGAL_CONTEXT_SHORT = build_portugal_context("full")
