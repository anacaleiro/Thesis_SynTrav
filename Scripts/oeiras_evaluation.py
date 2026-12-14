"""
Oeiras transferability evaluation: the held-out error table.

Every condition is compared with the WITHHELD Portuguese numbers only
(Json_files/withheld_targets_2026-11-18.json).

Conditions
  B1           Dutch ODiN diaries, IPF-reweighted to the Oeiras census (no LLM)
  B2p          B1 + person-level calibration to the IMOB mode share injected in Full
               (both built by baselines/Pt_baselines/build_baselines.py)
  C1           LLM, Dutch pipeline + "lives in Oeiras"                  -> vs B1
  Free         LLM, context_free_v2 with Dutch patterns (post hoc)      -> vs B1
  Free no pat. LLM, context_free_v2 without Dutch patterns (post hoc)   -> vs B1
  Full         LLM, Portugal prompt context + overrides                 -> vs B2p

Weighting
  weighted (main text): each LLM agent gets its group's Oeiras population weight
      agent weight = (sum of B1 IPF weights of the real Dutch people in that persona group)
                     / (number of LLM agents generated for that group in the file)
  unweighted (supplement): every LLM agent counts 1. Baselines keep their own weights.
  Individual sex / age of LLM agents come from Helpers/agent_demographics.py
  (one real Dutch donor from the same group; fixed by seed + person_id).

Scoring rules
  - Only cells from the withheld file's W_all block are scored. Cells that are also
    margins in the Full prompt are not scored (AML totals of IV.3/IV.4, the 'total'
    column and 'AML' row of IV.17).
  - Invalid trips are excluded: mode missing or purpose outside the category list.
  - Purpose share (IV.13) uses OUTBOUND trips only (IV.13 has no return-home class).
  - Error per metric = mean absolute difference over the scored cells that B1, B2p,
    C1 and Full ALL have (pp, or km for distances). The post-hoc Free conditions are
    scored on those same cells but do not choose them; if a Free run leaves one of
    them empty, it gets no verdict.
  - A condition beats its baseline only if ALL seeds have a lower error
    (dagger = only the seed mean is lower).
  - Oeiras mean trip distance (IV.15) is stated in the Full prompt: not scored for Full.

Usage
  python Scripts/oeiras_evaluation.py           # writes both table files

  from Scripts.oeiras_evaluation import oeiras_table, TABLE_CAPTION
  table_w = oeiras_table("weighted")            # main text
  table_u = oeiras_table("unweighted")          # supplement

Output: figures/tables/oeiras_heldout_{weighted,unweighted}.csv
"""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baselines.Pt_baselines.build_baselines import MODE_IMOB, MODE_DETAIL, PURPOSE_IMOB, DIST_MIDPOINT_KM   # same mappings as B1/B2p
from Helpers.agent_demographics import assign_agent_demographics

# ── Inputs ─────────────────────────────────────────────────────────────────────
JSON_DIR = os.path.join(ROOT, "Json_files")
B1_FILE = os.path.join(JSON_DIR, "baseline_B1_trips.csv")
B2P_FILE = os.path.join(JSON_DIR, "baseline_B2p_trips.csv")
WITHHELD_FILE = os.path.join(JSON_DIR, "withheld_targets_2026-11-18.json")
TABLE_DIR = os.path.join(ROOT, "figures", "tables")

# condition -> (run-file tag, seeds, baseline it is compared with)
# FreeV2NoPat's third run was generated with seed=3 instead of 13 (typo at run time, not
# chosen from results; verified 2026-11-28). freev2nopat_seed3 was resumed mid-run, so its
# last ~70 agents do not follow seed 3's random sequence exactly.
CONDITIONS = {
    "C1":          ("c1",          [42, 7, 13], "B1"),
    "FreeV2":      ("freev2",      [42, 7, 13], "B1"),
    "FreeV2NoPat": ("freev2nopat", [42, 7, 3],  "B1"),
    "Full":        ("full",        [42, 7, 13], "B2p"),
}
POST_HOC = {"FreeV2", "FreeV2NoPat"}          # scored on the common cells, do not choose them
RUN_FILE = os.path.join(JSON_DIR, "oeiras_{tag}_seed{seed}.json")

MIN_TRIPS_DISTANCE_CELL = 10   # distance means from fewer trips than this are not scored

# Synthetic purpose labels come from persona_objects and differ slightly from odin_train.
PURPOSE_SYN = {**PURPOSE_IMOB, "To and from work": "work", "Different motive": "other"}

IMOB_SEX = {"Masculino": "male", "Feminino": "female"}
IMOB_AGE = {"6 a 24 anos": "6-24", "25 a 44 anos": "25-44", "45 a 64 anos": "45-64", "65 a 84 anos": "65-84"}
IV17_PURPOSE = {"Trabalho": "work", "Estudo": "study", "Acompanhar familiares/amigos": "accompany",
                "Lazer": "leisure", "Compras": "shopping", "Assuntos pessoais": "personal_business",
                "Regresso a casa": "return_home"}
IV17_MODES = ["walk", "bicycle", "bus_public", "train", "metro"]   # car is split by role in IMOB;
                                                                   # LLM agents have no driver/passenger role
MODES5 = ["car", "walk", "bicycle", "public_transport_TC", "other"]
PURPOSES7 = ["work", "study", "accompany", "leisure", "shopping", "personal_business", "other"]


# ── Loading ────────────────────────────────────────────────────────────────────

def load_baseline(path):
    b = pd.read_csv(path)
    return pd.DataFrame({
        "person_id": b["person_id"],
        "w": b["weight"],
        "sex": b["sex"],
        "age_band_imob": b["age_band_imob"],
        "employment_imob": b["employment_imob"],
        "mode_imob": b["mode_imob"],
        "mode_detail": b["mode_detail"],
        "purpose_imob": b["purpose_imob"],
        "is_return": b["purpose_imob"] == "return_home",
        "distance_km": b["distance_km"],
        "first_work_trip": b["first_work_trip"].astype(bool),
        "first_study_trip": b["first_study_trip"].astype(bool),
    })


def _minutes(hhmm):
    try:
        h, m = str(hhmm).split(":")
        return int(h) * 60 + int(m)
    except ValueError:
        return np.nan


def load_llm_run(path, seed, group_weights, weighted):
    """One row per synthetic trip, with the agent's weight and borrowed sex/age."""
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    agents = assign_agent_demographics(results, seed=seed).set_index("person_id")

    n_per_group = agents.groupby("group_key").size()
    missing = sorted(set(n_per_group.index) - set(group_weights.index))
    if missing:
        raise ValueError(f"No B1 weight for persona groups: {missing}")
    if weighted:
        agents["w"] = agents["group_key"].map(group_weights / n_per_group)
        agents["w"] = agents["w"] / agents["w"].mean()
    else:
        agents["w"] = 1.0

    rows = []
    for persons in results.values():
        if not isinstance(persons, list):
            continue
        for p in persons:
            for t in p.get("trips", []):
                is_return = (str(t.get("plan_step", "")).strip().lower().startswith("return home")
                             or str(t.get("destination") or "").strip().lower() == "home")
                mode = t.get("mode")
                if not mode:
                    mode_imob = mode_detail = "invalid"
                else:
                    mode_imob = MODE_IMOB.get(mode, "other")
                    mode_detail = "car" if mode == "Passenger car" else MODE_DETAIL.get(mode, "other")
                purpose = "return_home" if is_return else PURPOSE_SYN.get(t.get("purpose"), "invalid")
                rows.append({
                    "person_id": p["person_id"],
                    "mode_imob": mode_imob,
                    "mode_detail": mode_detail,
                    "purpose_imob": purpose,
                    "is_return": is_return,
                    "distance_km": DIST_MIDPOINT_KM.get(t.get("distance_class"), np.nan),
                    "dep_minutes": _minutes(t.get("time")),
                })
    trips = pd.DataFrame(rows)
    trips = trips.join(agents[["w", "sex", "age_band_imob", "employment_imob"]], on="person_id")

    # First work / study trip of each agent (outbound, earliest departure)
    trips = trips.sort_values(["person_id", "dep_minutes"]).reset_index(drop=True)
    for purpose, flag in [("work", "first_work_trip"), ("study", "first_study_trip")]:
        idx = trips[(trips["purpose_imob"] == purpose) & ~trips["is_return"]].groupby("person_id").head(1).index
        trips[flag] = False
        trips.loc[idx, flag] = True
    return trips


def load_datasets(weighted):
    """{label: trips}: B1, B2p and one entry per LLM run ('C1_s42', ...)."""
    b1_raw = pd.read_csv(B1_FILE, usecols=["person_id", "group_key", "weight"])
    group_weights = b1_raw.drop_duplicates("person_id").groupby("group_key")["weight"].sum()
    datasets = {"B1": load_baseline(B1_FILE), "B2p": load_baseline(B2P_FILE)}
    for cond, (tag, seeds, _) in CONDITIONS.items():
        for seed in seeds:
            datasets[f"{cond}_s{seed}"] = load_llm_run(RUN_FILE.format(tag=tag, seed=seed),
                                                       seed, group_weights, weighted)
    return datasets


# ── Metrics: each returns {cell: (value, n_trips_unweighted)} ──────────────────

def _pct(sub, mask):
    total = sub["w"].sum()
    return (sub.loc[mask, "w"].sum() / total * 100, len(sub)) if total > 0 else (np.nan, 0)


def _valid_mode(t):
    return t[t["mode_imob"] != "invalid"]


def m_tc_by_sex_age(t, cells):
    d = _valid_mode(t)
    d = d[d["age_band_imob"].isin(IMOB_AGE.values())]
    out = {}
    for cell in cells:
        sub = d
        if cell != "AML":
            sex_lab, _, age_lab = cell.partition(" ")
            sub = sub[sub["sex"] == IMOB_SEX[sex_lab]]
            if age_lab:
                sub = sub[sub["age_band_imob"] == IMOB_AGE[age_lab]]
        out[cell] = _pct(sub, sub["mode_imob"] == "public_transport_TC")
    return out


def m_tc_by_employment(t, cells):
    d = _valid_mode(t)
    out = {}
    for cell in cells:
        sub = d if cell == "AML" else d[d["employment_imob"] == cell]
        out[cell] = _pct(sub, sub["mode_imob"] == "public_transport_TC")
    return out


def m_mode_share(t, cells):
    d = _valid_mode(t)
    return {m: _pct(d, d["mode_imob"] == m) for m in cells}


def m_purpose_share(t, cells):
    d = t[~t["is_return"] & (t["purpose_imob"] != "invalid")]
    return {p: _pct(d, d["purpose_imob"] == p) for p in cells}


def m_commute_mode(t, cells):
    """cells like 'female|employed:car' -> share of first work (or study) trips by that mode."""
    d = _valid_mode(t)
    out = {}
    for cell in cells:
        group, mode = cell.split(":")
        sex, status = group.split("|")
        work = d["first_work_trip"] & (d["employment_imob"] == "Trabalha")
        study = d["first_study_trip"] & (d["employment_imob"] == "Estuda")
        sub = d[work if status == "employed" else study if status == "student" else (work | study)]
        if sex != "all":
            sub = sub[sub["sex"] == sex]
        out[cell] = _pct(sub, sub["mode_imob"] == mode)
    return out


def m_distance_purpose_mode(t, cells):
    """cells like 'Trabalho:walk' -> weighted mean km. Small cells -> NaN."""
    d = t[t["distance_km"].notna() & (t["mode_imob"] != "invalid")]
    out = {}
    for cell in cells:
        purpose_lab, mode = cell.split(":")
        sub = d[d["purpose_imob"] == IV17_PURPOSE[purpose_lab]] if purpose_lab != "AML" else d
        if mode != "total":
            sub = sub[sub["mode_detail"] == mode]
        n = len(sub)
        val = np.average(sub["distance_km"], weights=sub["w"]) if n >= MIN_TRIPS_DISTANCE_CELL else np.nan
        out[cell] = (val, n)
    return out


def m_mean_distance(t, cells):
    d = t[t["distance_km"].notna()]
    return {"all trips": (np.average(d["distance_km"], weights=d["w"]) if len(d) else np.nan, len(d))}


def build_metrics(withheld):
    """Table rows, in table order. scored = {cell: True/False}."""
    W = withheld["W_all"]
    metrics = []

    def add(name, source, unit, func, targets, scored, in_full_prompt=False):
        metrics.append(dict(name=name, source=source, unit=unit, func=func, targets=targets,
                            scored=scored, in_full_prompt=in_full_prompt))

    v = W["oeiras_mode_share"]["values"]
    add("Oeiras mode share", "IMOB IV.1 (Oeiras)", "pp", m_mode_share,
        {m: v[m] for m in MODES5}, {m: True for m in MODES5})

    v = W["TC_share_by_sex_age"]["values"]                  # AML total = injected overall PT share
    add("PT share by sex x age", "IMOB IV.3 (AML)", "pp", m_tc_by_sex_age,
        {c: x["TC_pct"] for c, x in v.items()}, {c: c != "AML" for c in v})

    v = W["TC_share_by_employment"]["values"]               # 'Outras situações': no ODiN equivalent
    add("PT share by employment", "IMOB IV.4 (AML)", "pp", m_tc_by_employment,
        {c: x["TC_pct"] for c, x in v.items()},
        {c: c not in ("AML", "Outras situações") for c in v})

    v = W["oeiras_purpose_share"]["values"]
    add("Oeiras purpose share (outbound)", "IMOB IV.13 (Oeiras)", "pp", m_purpose_share,
        {p: v[p] for p in PURPOSES7}, {p: True for p in PURPOSES7})

    v = W["census_commute_mode"]["values"]                  # usual commute mode vs first work/study trip
    targets = {f"{g}:{m}": x[m] for g, x in v.items() for m in MODES5}
    add("Census commute mode (first work/study trip)", "Census 2021 (Oeiras)", "pp", m_commute_mode,
        targets, {c: True for c in targets})

    add("Oeiras mean trip distance", "IMOB IV.15 (Oeiras)", "km", m_mean_distance,
        {"all trips": withheld["W_C1"]["oeiras_mean_distance_km"]["value"]}, {"all trips": True},
        in_full_prompt=True)

    v = W["mean_distance_by_purpose_x_mode"]["values"]
    targets, scored = {}, {}
    for p_lab, row in v.items():
        for m in ["total"] + IV17_MODES:
            if row.get(m) is None:
                continue
            c = f"{p_lab}:{m}"
            targets[c] = row[m]
            scored[c] = p_lab != "AML" and m != "total"   # margins are in the Full prompt
    add("Mean distance by purpose x mode", "IMOB IV.17 (AML)", "km", m_distance_purpose_mode,
        targets, scored)
    return metrics


# ── Scoring ────────────────────────────────────────────────────────────────────

def score_cells(datasets, metrics):
    """Long DataFrame: one row per (metric, scored cell, dataset) with its absolute error."""
    rows = []
    for m in metrics:
        cells = [c for c, s in m["scored"].items() if s]
        for label, trips in datasets.items():
            for cell, (val, _) in m["func"](trips, cells).items():
                rows.append(dict(metric=m["name"], cell=cell, dataset=label,
                                 value=val, abs_error=abs(val - m["targets"][cell])))
    df = pd.DataFrame(rows)

    # Keep only cells that every non-post-hoc dataset (B1, B2p, C1, Full) has, so all
    # conditions are averaged over the same cells.
    chooses = ~df["dataset"].str.split("_s").str[0].isin(POST_HOC)
    complete = df[chooses].groupby(["metric", "cell"])["value"].apply(lambda v: v.notna().all())
    keep = set(complete[complete].index)
    return df[[k in keep for k in zip(df["metric"], df["cell"])]]


def _verdict(llm_errors, baseline_error):
    if all(e < baseline_error for e in llm_errors):
        return "all"
    if np.mean(llm_errors) < baseline_error:
        return "mean"
    return "none"


TABLE_COLUMNS = [   # (column label, condition)
    ("C1", "C1"),
    ("Free (post hoc)", "FreeV2"),
    ("Free, no patterns (post hoc)", "FreeV2NoPat"),
    ("Full", "Full"),
]
TABLE_CAPTION = (
    "**Table X. Error against withheld Portuguese statistics (census-weighted).** "
    "Mean absolute difference, lower is better. LLM: mean ± sd over seeds 42, 7, 13 "
    "(Free, no patterns: 42, 7, 3). **Bold** = closer than the matched baseline in all seeds; "
    "† = mean closer, not all seeds. C1 and Free are compared with B1; Full with B2p.")


def oeiras_table(weighting="weighted", save=True):
    """Held-out error table: one row per withheld target, one column per condition.

    weighting: "weighted" (main text) or "unweighted" (supplement).
    save:      also write figures/tables/oeiras_heldout_<weighting>.csv.
    """
    if weighting not in ("weighted", "unweighted"):
        raise ValueError("weighting must be 'weighted' or 'unweighted'")
    with open(WITHHELD_FILE, encoding="utf-8") as f:
        metrics = build_metrics(json.load(f))
    cells = score_cells(load_datasets(weighting == "weighted"), metrics)
    err = cells.groupby(["metric", "dataset"])["abs_error"].mean()      # NaN cells skipped
    n_used = cells.groupby("metric")["cell"].nunique()
    empty = cells[cells["value"].isna()].groupby(["metric", "dataset"]).size()

    rows, wins = [], {label: 0 for label, _ in TABLE_COLUMNS}
    n_scored = {label: 0 for label, _ in TABLE_COLUMNS}
    for m in metrics:
        name = m["name"]
        row = {"Withheld target": f'{name} ({m["source"]})', "Unit": m["unit"],
               "Cells": f'{n_used.get(name, 0)} / {sum(m["scored"].values())}',
               "B1": f'{err[name, "B1"]:.2f}', "B2p": f'{err[name, "B2p"]:.2f}'}
        for label, cond in TABLE_COLUMNS:
            _, seeds, baseline = CONDITIONS[cond]
            e = [err[name, f"{cond}_s{s}"] for s in seeds]
            txt = f"{np.mean(e):.2f} ± {np.std(e, ddof=1):.2f}"
            if cond == "Full" and m["in_full_prompt"]:
                row[label] = txt                                   # not scored for Full
                continue
            n_scored[label] += 1
            if any(empty.get((name, f"{cond}_s{s}"), 0) for s in seeds):
                row[label] = txt                                   # empty cells: no verdict
                continue
            v = _verdict(e, err[name, baseline])
            wins[label] += v == "all"
            row[label] = f"**{txt}**" if v == "all" else f"{txt} †" if v == "mean" else txt
        rows.append(row)

    rows.append({"Withheld target": "Closer than matched baseline (all seeds)", "Unit": "", "Cells": "",
                 "B1": "—", "B2p": "—",
                 **{label: f"{wins[label]}/{n_scored[label]}" for label, _ in TABLE_COLUMNS}})
    table = pd.DataFrame(rows)[["Withheld target", "Unit", "Cells", "B1", "C1", "Free (post hoc)",
                                "Free, no patterns (post hoc)", "B2p", "Full"]]
    if save:
        os.makedirs(TABLE_DIR, exist_ok=True)
        table.to_csv(os.path.join(TABLE_DIR, f"oeiras_heldout_{weighting}.csv"), index=False)
    return table


if __name__ == "__main__":
    for w in ("weighted", "unweighted"):
        print(f"\n{w}\n", oeiras_table(w).to_string(index=False))
