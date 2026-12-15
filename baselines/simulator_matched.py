"""
simulator_matched.py — Information-matched SMP baseline (reviewer response).

The original simulator.py differs from SynTrav in ways that affect DailyLoc and SI
directly, independent of any LLM reasoning:

  1. No trip budget: it generates activities until the 24 h day is exhausted,
     whereas SynTrav receives a per-person Poisson budget calibrated on the
     persona's mean trip count.
  2. Unit mismatch: it outputs activity episodes, not trips. Return-home trips
     (~40% of ODiN trips) are never emitted, and activity→activity chaining is
     ignored (every activity is followed by HOME).
  3. No zero-trip persons, whereas SynTrav and the real reference include them.

This module removes those differences while keeping the same fitted SMP
components (router, hazard, distance) from estimator.py:

  - Tour structure: HOME → ACT (→ ACT …) → HOME. The router is consulted from
    the current state, so chained activities are possible. Every movement is a
    trip, including the return home. Following the ODiN convention (and SynTrav),
    a return-home trip carries the purpose of the activity it leaves, and its
    distance is the outbound distance.
  - Optional trip budget drawn with exactly the same rule as SynTrav
    (Helpers/trajectory_generation.py::_sample_individual_budget):
        B = clip(Poisson(max(0.5, n_trips / n_persons)), 1, 10)
    When B is reached the day stops; with one trip left away from home, the
    person returns home.
  - The population (persona group per person, zero-trip persons) is passed in
    by the caller, so it can mirror the SynTrav sample exactly.

First departure is NOT a difference: both models use the persona's empirical
first-departure distribution (SMP: FIRST_HOME hazard).

Output is in the syn_records format consumed by Helpers/evaluation.evaluate().

Public interface
----------------
sample_budget(persona_obj, rng) -> int
simulate_matched(model, persons, persona_lookup, seed, use_budget, use_tours)
    persons: [{"person_id": str, "group_key": str, "zero_trip": bool}, ...]
"""

import numpy as np

from smp.simulator import _sample_next_state, _sample_duration, _sample_distance
from smp.evaluator import _min_to_hhmm, _min_to_dep_class


MAX_TRIPS     = 20   # safety ceiling, same as simulator.py
MAX_ITER      = 60   # guard against long HOME→HOME loops


def sample_budget(persona_obj: dict, rng: np.random.Generator) -> int:
    """SynTrav's budget rule, with an explicit RNG."""
    avg = persona_obj["n_trips"] / persona_obj["n_persons"]
    return max(1, min(10, int(rng.poisson(max(0.5, avg)))))


def _trip(dep_min: float, purpose: str, dist_km: float, destination: str) -> dict:
    return {
        "time":                 _min_to_hhmm(dep_min),
        "departure_time_class": _min_to_dep_class(dep_min),
        "purpose":              purpose,
        "distance_km":          dist_km,
        "destination":          destination,
    }


def _simulate_tour_day(model: dict, persona: str, budget: int,
                       rng: np.random.Generator) -> list[dict]:
    """
    One person-day as a sequence of trips (outbound, chained and return-home).
    budget = MAX_TRIPS means "no budget": the day ends when the clock runs out.
    """
    cfg       = model["cfg"]
    day_len   = cfg.get("day_length_min", 1440)
    label_map = cfg.get("state_to_odin_label", {})

    trips    = []
    state    = "HOME"
    last_km  = None
    t        = min(_sample_duration(model, "HOME", persona, "FIRST_HOME", rng), day_len - 1)

    for _ in range(MAX_ITER):
        if len(trips) >= budget or t >= day_len:
            break
        remaining = budget - len(trips)

        if state == "HOME":
            nxt = _sample_next_state(model, persona, "HOME", t, rng)
            if nxt == "HOME":
                t += _sample_duration(model, "HOME", persona, "MIDDAY_HOME", rng)
                continue
        elif remaining == 1:
            nxt = "HOME"
        else:
            nxt = _sample_next_state(model, persona, state, t, rng)

        if nxt == "HOME":
            # Return trip: purpose of the activity being left (ODiN convention)
            trips.append(_trip(t, label_map.get(state, state), last_km, "home"))
            state = "HOME"
            t    += _sample_duration(model, "HOME", persona, "MIDDAY_HOME", rng)
        else:
            last_km = _sample_distance(model, nxt, persona, rng)
            trips.append(_trip(t, label_map.get(nxt, nxt), last_km, "activity"))
            state = nxt
            t    += _sample_duration(model, nxt, persona, "ACTIVITY", rng)

    # Without a budget the day is cut by the clock: close it at home if possible
    if budget >= MAX_TRIPS and state != "HOME" and len(trips) < MAX_TRIPS:
        trips.append(_trip(min(t, day_len - 1), label_map.get(state, state), last_km, "home"))

    return trips


def _simulate_episode_day(model: dict, persona: str,
                          rng: np.random.Generator) -> list[dict]:
    """Original simulator.py behaviour (activities only), in syn_records format."""
    from smp.simulator import _simulate_one_day
    raw = _simulate_one_day(model, persona, "weekday", "tmp", rng)
    return [_trip(r["departure_min"], r["purpose_state"], r["distance_km"], "activity")
            for r in raw]


def simulate_matched(
    model:          dict,
    persons:        list[dict],
    persona_lookup: dict,
    seed:           int = 42,
    use_budget:     bool = True,
    use_tours:      bool = True,
) -> list[dict]:
    """
    Simulate one person-day per entry in `persons`.

    use_tours=False reproduces the original episode-based simulator (no return
    trips, no chaining, no budget) on the given population.
    use_budget requires use_tours.
    """
    rng     = np.random.default_rng(seed)
    records = []

    for p in persons:
        gk = p["group_key"]
        if p.get("zero_trip"):
            trips = []
        elif not use_tours:
            trips = _simulate_episode_day(model, gk, rng)
        else:
            budget = sample_budget(persona_lookup[gk], rng) if use_budget else MAX_TRIPS
            trips  = _simulate_tour_day(model, gk, budget, rng)
        records.append({"person_id": p["person_id"], "group_key": gk, "trips": trips})

    return records
