"""
Give every synthetic LLM agent an individual sex and age (step 6, Option A).

Why: the LLM generates agents per persona GROUP (e.g. "employed | 51-66 | weekday").
The prompt only shows the group's gender distribution and an ODiN age class, so
an agent has no individual sex, and some age classes cross the IMOB bands
(18-25, 41-45, 51-66, 65+). The IMOB tables are broken down by sex x age band,
so each agent needs both.

Rule: each synthetic agent BORROWS the sex and exact age of one random real
Dutch ODiN respondent from the same persona group (weekday, odin_train.csv —
the same people the persona and patterns were built from). Only Dutch data is
used. The draw is fixed by (seed, person_id), so the same agent always gets the
same donor, regardless of file order or how many agents are in the file.

Limitation (state in the paper): the LLM never saw the individual sex/age, so
within a group men and women behave identically; sex/age differences in the
results come only from group composition.

The IMOB age band and employment labels come from Scripts/build_baselines.py,
so LLM agents and the B1/B2 baselines are labelled by exactly the same code.

Usage:
    from Helpers.agent_demographics import assign_agent_demographics
    agents = assign_agent_demographics("Json_files/trajectories_portugal_weekday_c1.json", seed=42)
"""

import json
import os
import sys
import zlib

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baselines.Pt_baselines.build_baselines import (   # single source of truth for the mappings
    ODIN_TRAIN, EMPLOYMENT_IMOB, _imob_age_band,
    person_id_from_move_id, load_respondent_ages,
)

_DONOR_CACHE = None


def load_donor_pool():
    """One row per real Dutch weekday respondent: group_key, sex, exact age, activity status."""
    global _DONOR_CACHE
    if _DONOR_CACHE is not None:
        return _DONOR_CACHE
    # Exact person ID from the trip ID; "Unique ID for each OP" is rounded and lumps
    # several people together (see build_baselines.person_id_from_move_id).
    t = pd.read_csv(ODIN_TRAIN, low_memory=False,
                    usecols=["Unique ID for every move", "group_key", "DayType", "Gender OP", "Activity_status"])
    t = t[t["DayType"] == "weekday"].copy()
    t["donor_id"] = person_id_from_move_id(t["Unique ID for every move"])
    t = t.drop_duplicates("donor_id")
    r = load_respondent_ages().rename(columns={"person_id": "donor_id"})
    pool = t.merge(r, on="donor_id", how="inner")
    pool = pd.DataFrame({
        "group_key": pool["group_key"],
        "donor_id": pool["donor_id"],
        "sex": pool["Gender OP"].str.lower().map({"man": "male", "woman": "female"}),
        "age": pool["Leeftijd"].astype(int),
        "activity_status_odin": pool["Activity_status"],
    }).sort_values(["group_key", "donor_id"]).reset_index(drop=True)   # fixed order -> reproducible draws
    _DONOR_CACHE = pool
    return pool


def _agent_rng(seed, person_id):
    """Random generator fixed by (seed, person_id) only."""
    return np.random.default_rng([int(seed), zlib.crc32(str(person_id).encode("utf-8"))])


def assign_agent_demographics(results, seed=42):
    """
    results: path to a synthetic output JSON, or the loaded dict {group_key: [agent records]}.
    Returns one row per agent with: person_id, group_key, donor_id, sex, age,
    age_band_imob, activity_status_odin, employment_imob.
    """
    if isinstance(results, (str, os.PathLike)):
        with open(results, encoding="utf-8") as f:
            results = json.load(f)

    pool = load_donor_pool()
    by_group = {g: df.reset_index(drop=True) for g, df in pool.groupby("group_key")}

    rows, missing = [], set()
    for group_key, agents in results.items():
        if not isinstance(agents, list):
            continue
        donors = by_group.get(group_key)
        for agent in agents:
            pid = agent["person_id"]
            if donors is None or donors.empty:
                missing.add(group_key)
                continue
            d = donors.iloc[_agent_rng(seed, pid).integers(len(donors))]
            rows.append({
                "person_id": pid,
                "group_key": group_key,
                "donor_id": int(d["donor_id"]),
                "sex": d["sex"],
                "age": int(d["age"]),
                "age_band_imob": _imob_age_band(int(d["age"])),
                "activity_status_odin": d["activity_status_odin"],
                "employment_imob": EMPLOYMENT_IMOB.get(d["activity_status_odin"]),
            })
    if missing:
        raise ValueError(f"No Dutch donors for persona groups: {sorted(missing)}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Quick look: python Helpers/agent_demographics.py <synthetic_output.json> [seed]
    path = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    a = assign_agent_demographics(path, seed=seed)
    print(f"{len(a)} agents from {a['group_key'].nunique()} persona groups (seed {seed})\n")
    print(pd.crosstab(a["age_band_imob"], a["sex"], margins=True), "\n")
    print(a["employment_imob"].value_counts().to_string())
