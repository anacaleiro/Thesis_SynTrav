# Injection ledger and the circularity split for §4.6 (Oeiras external transferability)

Source of truth for every row: `Scripts/portugal_context.py` (what's injected) and
`Helpers/visualizations/fig_transferability.py` (what's evaluated). Verified by direct
grep against the prompt text, not by memory.

## Table 1 — Injection ledger

| # | Quantity | Source | Aggregation level | Injected in | Used in evaluation | Status |
|---|---|---|---|---|---|---|
| 1 | Modal split: Car 58.9% / Walk 23.0% / PT 15.8% / Cycling 0.5% | IMOB 2017 | Population marginal | `full`, `no_commuting`, `no_cycling`, `minimal`, `strict_no_cycling` | `IMOB_2017`, `compute_mode_shift_data`, `rank_ablation_realism`, `build_pt_target_table` (mode-share rows) | **Circular** |
| 2 | Trip rate: 2.60/day per mobile person | IMOB 2017 | Population marginal | same as #1 | `IMOB_TRIP_RATE`, `compute_trip_rate` | **Circular** |
| 3 | Purpose share: Work 30.8%, Shopping 19.8% | IMOB 2017 | Population marginal | same as #1 | `IMOB_PURPOSE_SHARE` (Work, Shopping rows) | **Circular** |
| 4 | Purpose share: Education 10.5% | IMOB 2017 | Population marginal | never injected | `IMOB_PURPOSE_SHARE` (Education row) | **Free** — held-out |
| 5 | Distance by purpose: Work 14.8 km, Study 6.9 km, Shopping 5.7 km | IMOB 2017 | Purpose-conditional (single-variable) | same as #1 | `IMOB_DISTANCE_BY_PURPOSE_KM` | **Circular** |
| 6 | Distance by mode: Walk 1.5 km, Bus 12.1 km, Car 12.8/13.4 km, Train 19.1 km, Metro 8.6 km | IMOB 2017 | Mode-conditional (single-variable) | same as #1 | not currently used as an eval target | Circular-if-used; currently dormant |
| 7 | Intra-municipal 2.9 km / inter-municipal 16.4 km, 35 min | IMOB 2017 | Structural/geographic | same as #1, restated 3×  (distance table, commuting-stats block, short-context block) | not a named table row, but **is** the bimodal peak reported in the distance-KDE figure | **Circular** |
| 8 | Commute share: 51.1% work outside municipality / 42.7% inside / 94 inbound per 100 residents | Census 2021 | Municipality marginal | `full`, `no_cycling`, `strict_no_cycling`, `no_ground_truth` — **absent** from `no_commuting`, `minimal` | not currently in any eval function | Circular where injected; genuinely testable as **free** evidence in the `no_commuting`/`minimal` runs specifically, since it's the one quantity that's ablated out of those two |
| 9 | Mobility narrative: Taguspark hub/not walkable, Linha de Cascais corridor, A5 motorway, high car ownership, coastal leisure draw | Researcher-written, no cited numbers | Structural/qualitative | all except `bare_location` | no numeric target; feeds the spatial/POI figure | **Free** |
| 10 | Cycling treatment: soft note vs. strict "do not generate cycling trips" | Researcher-written | Qualitative directive (strict = explicit command) | all except `bare_location`, `no_cycling`, `minimal` | cycling % is scored against row #1's 0.5% target | Narrative itself is **free**; under `strict`, any residual cycling above ~0 is strong *non*-compliance evidence, since that condition is a direct instruction, not just context |
| 11 | Walking-threshold guidance ("walking only for short local trips…") | Researcher-written | Qualitative directive | all except `bare_location` | no numeric target | **Free** |
| 12 | Forced mode set — Train + Bus always available regardless of persona's Dutch distribution | Researcher-imposed override ("documented PT override") | Structural (support, not a %) | all PT conditions | not a numeric target, but can mechanically inflate PT selection frequency independent of reasoning | **Confound to disclose**, not circularity |
| 13 | `<MOBILITY PATTERNS>` block, incl. "anchor to the group's most common first departure time" | **Dutch ODiN** survey (same object the NL pipeline uses) | Persona-group conditional — Dutch, not Portuguese | all PT conditions | departure-time distribution, inter-trip gaps | Free of *IMOB* circularity, but anchored to Dutch timing data — a distinct limitation to disclose, not clean independent evidence |
| 14 | Mobile share: 85.1% | IMOB 2017 | Population marginal | never injected | `IMOB_MOBILE_SHARE`, `compute_mobile_share` | **Free**, held-out — currently dead code, never called in the notebook |
| 15 | Mode share **by** purpose (e.g. work → 80.6% car; education → 35.7% PT) | — | Joint (purpose × mode) | **never injected** — no such joint table exists anywhere in the prompt | `plot_mode_share_by_purpose` | **Free** — strongest evidence channel |
| 16 | Persona-conditional (non-uniform) variation in mode share | — | Per-group | injection is population-level only, never group-specific | any per-group breakdown | **Free** |
| 17 | Census 2021 commute-duration bands, inter-municipal flow volumes | Census 2021 | Sub-municipality detail | never injected | not yet computed anywhere | **Free**, but not yet built — Step 4/5 territory |
| 18 | Carnaxide–Linda-a-Velha neighborhood clustering | Emergent, from the POI-based geo-allocator run *after* generation | Sub-municipality, spatial | **confirmed absent** — repo-wide grep for both place names, zero hits | `plot_activity_intention_pt` | **Free** |

---

## §4.6.1 — Compliance with injected targets *(manipulation check)*

The aggregate modal split (row 1), the injected trip rate (row 2), two of three injected
purpose shares (row 3), purpose-conditional mean distances (row 5), and the
intra-/inter-municipal distance bimodality (row 7) all reproduce values that were stated
outright in the prompt. This is expected and is reported here as a manipulation check,
not as evidence of geographic reasoning: it confirms the model reliably follows explicit
numeric instructions when given them (Car 33.4%→50.6%, cycling 24.7%→4.3% moving toward
the stated 58.9%/0.5% targets; the add-context sensitivity staircase approaching target as
more of rows 1–8 are added). None of this section is used to support the transferability
claim in 4.6.2.

One instructive exception belongs here rather than 4.6.2: residual cycling remains at
4.3% under the `full` condition and does not collapse to ~0% even under `strict_no_cycling`,
where row 10 is an explicit command ("do not generate cycling trips"), not just context.
Non-compliance cannot be manufactured by circularity — if the model were purely
echoing instructions, strict-mode cycling should be at floor. It isn't, which is itself a
(negative) compliance-check finding worth stating plainly: instruction-following in this
pipeline is strong but not absolute.

## §4.6.2 — Behaviour not specified by the injection *(the transferability claim)*

Four independent pieces of evidence, none of them reconstructable from what rows 1–13
actually say:

**1. Purpose-conditional mode structure (row 15).** No joint purpose×mode table was ever
injected — only a mode marginal and a purpose marginal, separately. Yet the model
consistently produces a purpose-specific split with the right shape: work trips lean
heavily car/transit (≈80.6% car), education trips lean heavily public transport (≈35.7%),
shopping/leisure lean toward walking — well above or below what the population marginal
alone would predict. This has to be assembled from the distance-by-purpose table plus the
qualitative narrative (Taguspark not walkable, cycling infra minimal), since no purpose→mode
answer exists anywhere in the prompt.

**2. Persona-conditional (non-uniform) variation (row 16).** Every injected quantity is a
single population-wide number. A model doing pure lookup would apply it uniformly across
personas. It doesn't — shifts vary by group, which is not something the injection could
mechanically produce.

**3. The held-out structural-context run.** Dropping row 1 (and only row 1 — commuting
geography, Taguspark, cycling treatment all stay in) barely moves the aggregate modal
split, and on public transport share specifically it lands *closer* to the real IMOB value
without the explicit target than with it (16.7% vs. 15.8% target, vs. 10.3% when the target
is stated outright). If the aggregate fit were pure instruction-following, removing the
instruction should have broken it. The purpose-conditional ordering from point 1 also
survives this ablation (work stays car-dominant, education stays transit-dominant),
though individual magnitudes swing more without the population anchor — i.e. the injected
marginal regularizes *scale*, it does not manufacture the conditional *shape*.

**4. Spatial clustering (row 18).** The Carnaxide–Linda-a-Velha employment clustering
pattern involves place names that never appear anywhere in the prompt — confirmed by a
repo-wide search, not inference. It emerges entirely from a downstream POI-based
geo-allocation step applied to the model's destination-*type* choices, several steps removed
from any injected text.

**Limitations to disclose alongside this section**, so they're pre-empted rather than
found by a reader: departure-time and inter-trip-gap results (row 13) are free of *IMOB*
circularity, but are anchored to *Dutch* ODiN pattern timing rather than genuinely
independent of any injected statistic — a different caveat, not resolved by this ledger.
The forced Train/Bus availability override (row 12) is a structural intervention that could
inflate PT selection independent of reasoning and should be named as a confound on the PT-share
results specifically, distinct from the circularity question.
