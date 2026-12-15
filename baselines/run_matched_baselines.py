"""
run_matched_baselines.py — Information-matched baseline comparison (reviewer response).

Question: are SynTrav's advantages in DailyLoc and SI produced by the LLM, or by
the information and constraints SynTrav receives (trip budget, tour structure,
zero-trip persons) that the original SMP did not?

All conditions are scored with the SAME evaluator as SynTrav
(Helpers/evaluation.evaluate, same zero-trip padding, same departure-class
jitter), on the SAME population as each SynTrav seed (persona group per person
and zero-trip persons), unless stated otherwise.

Conditions (one step of matching at a time)
-------------------------------------------
SynTrav               LLM pipeline output (Json_files/trajectories_weekday_big_seed{s}.json)
SMP (as reported)     original simulator, proportional persona mix, no zero-trip persons
SMP | same pop        original simulator on SynTrav's population (composition + zero-trips)
SMP-tour              + tour structure: return-home trips emitted, activity chaining
SMP-matched           + SynTrav's Poisson trip budget  (= same information as SynTrav)
Bootstrap person-days real ODiN training person-days resampled within persona group
                      (non-generative copying baseline; in-sample on train_10provinces,
                      so read it as a noise floor there and as a real baseline on holdouts)

Usage
-----
    python smp/run_matched_baselines.py                 # SynTrav seeds 3 7 42
    python smp/run_matched_baselines.py --seeds 42
    python smp/run_matched_baselines.py --seeds 3 7 13 27 42         --syntrav-template Json_files/variance/full_seed{seed}.json         --composition-matched --B 50 --out-dir smp/results/matched_composition

Composition matching (--composition-matched)
--------------------------------------------
SynTrav and the matched SMP conditions are simulated on an equal-per-persona
population (5 agents per group), while each real reference has its own persona mix.
With this flag, every condition is reweighted to the persona composition of the
reference it is scored against (share of reference respondents per group, unweighted
ODiN sample, no FactorP): persons are drawn with replacement with probability
(reference persons in group / condition persons in group), B times, and the B
evaluate() scores are averaged. The reported std is then still the spread over seeds.

Output
------
    smp/results/matched/raw.csv       per seed × label × condition
    smp/results/matched/summary.csv   mean / std over seeds
    smp/results/matched/table.md      mean ± std tables, ready to paste
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from Helpers.evaluation import evaluate, load_syn_records, prepare_real_trips
from smp.episode_extractor import load_config
from smp.estimator         import load_model
from smp.evaluator         import syn_trips_to_records
from smp.simulator         import simulate_population
from smp.simulator_matched import simulate_matched
from smp.run_smp           import (
    load_data, build_persona_list, zero_trip_correction,
    CONFIG_PATH, MODEL_PATH, RESULTS_DIR,
)

SYNTRAV_TEMPLATE = ROOT / "Json_files" / "trajectories_weekday_big_seed{seed}.json"
PERSONAS_JSON    = ROOT / "Json_files" / "persona_objects.json"
OUT_DIR          = RESULTS_DIR / "matched"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS    = ["SD", "SI", "DARD", "DailyLoc"]
CONDITIONS = [
    "SynTrav",
    "SMP (as reported)",
    "SMP | same pop",
    "SMP-tour",
    "SMP-matched",
    "Bootstrap person-days",
]
PROV_COL = "Province of residential municipality"


def parse_args():
    p = argparse.ArgumentParser(description="Information-matched baseline comparison")
    p.add_argument("--seeds", type=int, nargs="+", default=[3, 7, 42],
                   help="SynTrav seeds to mirror (default: 3 7 42)")
    p.add_argument("--syntrav-template", default=str(SYNTRAV_TEMPLATE),
                   help="SynTrav JSON path with {seed} placeholder")
    p.add_argument("--out-dir", default=str(OUT_DIR),
                   help="Where to write raw/summary/table")
    p.add_argument("--composition-matched", action="store_true",
                   help="Reweight every condition to the persona composition of each reference")
    p.add_argument("--B", type=int, default=50,
                   help="Weighted resamples per (seed, condition, reference) with --composition-matched")
    return p.parse_args()


def _repo_path(p: str) -> Path:
    """Relative paths are resolved against the repo root, not the current directory."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _n_trips(rec: dict) -> int:
    return sum(1 for t in rec.get("trips", []) if not t.get("injected_return_home", False))


def population_from_syntrav(syn_records: list[dict]) -> list[dict]:
    """Same persona group per person and same zero-trip persons as SynTrav."""
    return [
        {"person_id": f"p{i:05d}", "group_key": r["group_key"], "zero_trip": _n_trips(r) == 0}
        for i, r in enumerate(syn_records)
    ]


def build_person_day_pool(train_wkday: pd.DataFrame, cfg: dict) -> dict:
    """group_key -> list of real person-days (trip lists in syn_records format)."""
    c  = cfg["columns"]
    df = prepare_real_trips(train_wkday.copy()).sort_values(["Person_index", "departure_minutes"])
    km = pd.to_numeric(df[c["distance_hm"]], errors="coerce") * 0.1

    pool = {}
    for (gk, _pid), grp in df.assign(_km=km).groupby([c["group_key"], c["person_id"]], sort=False):
        trips = []
        for dep, dep_cls, motive, dist in zip(grp["departure_minutes"], grp["Departure time class"],
                                              grp[c["motive"]], grp["_km"]):
            trips.append({
                "time":                 None if pd.isna(dep) else f"{int(dep) // 60:02d}:{int(dep) % 60:02d}",
                "departure_time_class": str(dep_cls),
                "purpose":              str(motive),
                "distance_km":          None if pd.isna(dist) else float(dist),
            })
        pool.setdefault(gk, []).append(trips)
    return pool


def bootstrap_person_days(persons: list[dict], pool: dict, seed: int) -> list[dict]:
    rng, records = np.random.default_rng(seed), []
    for p in persons:
        days  = pool.get(p["group_key"], [])
        trips = [] if p["zero_trip"] or not days else days[rng.integers(len(days))]
        records.append({"person_id": p["person_id"], "group_key": p["group_key"], "trips": trips})
    return records


INCOME_COLLAPSE = {"Below subsistence": "Low income", "Unknown": "Below median"}


def add_group_key(df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Holdout files have no group_key. Assign it with the national taxonomy, as in
    Rural_test/build_rural_training_pool.py: base_group = Activity_status | Age class OP |
    DayType, split by income only if that base_group was split in training.
    Rows whose base_group does not exist in training get no key.
    """
    if "group_key" in df.columns:
        return df
    df = df.copy()
    tr_base = train_df["group_key"].astype(str).str.split(" | Income=", regex=False).str[0]
    split_lookup = train_df["group_key"].astype(str).str.contains("Income=", regex=False).groupby(tr_base).any()
    base = (df["Activity_status"].astype(str) + " | " + df["Age class OP"].astype(str)
            + " | " + df["DayType"].astype(str))
    income = df["income_level"].replace(INCOME_COLLAPSE).astype(str)
    is_split = base.map(split_lookup)
    df["group_key"] = np.where(is_split.isna(), None,
                               np.where(is_split.eq(True), base + " | Income=" + income, base))
    return df


def reference_group_weights(real_df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Number of reference respondents per persona group (unweighted ODiN sample)."""
    c = cfg["columns"]
    return real_df.drop_duplicates(c["person_id"]).groupby(c["group_key"]).size()


def resample_to_composition(records: list[dict], gw: pd.Series, rng) -> list[dict]:
    """
    Draw len(records) persons with replacement so each persona group gets its share
    in gw. Works for any starting composition (equal per group or proportional).
    Groups without synthetic persons cannot be represented and drop out.
    """
    n_in_group = pd.Series([r["group_key"] for r in records]).value_counts()
    p = np.array([gw.get(r["group_key"], 0) / n_in_group[r["group_key"]] for r in records], dtype=float)
    p /= p.sum()
    idx = rng.choice(len(records), size=len(records), replace=True, p=p)
    return [records[i] for i in idx]


def composition_coverage(records: list[dict], gw: pd.Series) -> float:
    """Share of reference respondents whose persona group has at least one synthetic person."""
    present = {r["group_key"] for r in records}
    return float(gw[gw.index.isin(present)].sum() / gw.sum())


def summarise_population(name: str, records: list[dict]) -> dict:
    n = np.array([_n_trips(r) for r in records])
    return {
        "condition":     name,
        "persons":       len(n),
        "mean_trips":    n.mean(),
        "share_zero":    (n == 0).mean(),
        "mean_trips_nz": n[n > 0].mean() if (n > 0).any() else np.nan,
        "share_even_nz": (n[n > 0] % 2 == 0).mean() if (n > 0).any() else np.nan,
    }


def main():
    args = parse_args()
    syntrav_template = str(_repo_path(args.syntrav_template))
    out_dir          = _repo_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg  = load_config(CONFIG_PATH)
    c    = cfg["columns"]

    #  Real references (same as notebook 4 for train; same as run_smp for holdouts)
    train_df, holdout_df = load_data(cfg)
    train_wkday = train_df[train_df[c["day_type"]] == "weekday"]
    refs = {"train_10provinces": train_wkday}
    for prov in ["Utrecht", "Friesland"]:
        h = holdout_df[(holdout_df[PROV_COL] == prov) & (holdout_df[c["day_type"]] == "weekday")]
        refs[f"holdout_{prov.lower()}"] = add_group_key(h, train_df) if args.composition_matched else h

    real = {lbl: (prepare_real_trips(df.copy()), zero_trip_correction(df, cfg)) for lbl, df in refs.items()}
    for lbl, (df, nz) in real.items():
        print(f"[ref] {lbl}: {df[c['person_id']].nunique()} persons, zero-trip padding {nz}")
    ref_weights = {lbl: reference_group_weights(df, cfg) for lbl, (df, _) in real.items()}

    model = load_model(MODEL_PATH)
    with open(PERSONAS_JSON, encoding="utf-8") as f:
        persona_lookup = {p["group_key"]: p for p in json.load(f)}
    pool = build_person_day_pool(train_wkday, cfg)

    rows, pop_rows, cov_rows = [], [], []
    for seed in args.seeds:
        syn_path = Path(syntrav_template.format(seed=seed))
        syntrav  = load_syn_records(str(syn_path))
        persons  = population_from_syntrav(syntrav)

        missing = {p["group_key"] for p in persons} - {k[0] for k in model["router"]}
        if missing:
            print(f"[seed {seed}] WARNING: {len(missing)} SynTrav groups have no SMP router (fallback used)")

        reported_trips = simulate_population(
            model, build_persona_list(train_df, cfg, len(syntrav)), seed=seed)
        reported = syn_trips_to_records(reported_trips)
        # syn_trips_to_records() does not carry persona_group over, restore it per person
        pid_group = {t["person_id"]: t["persona_group"] for t in reported_trips}
        for r in reported:
            r["group_key"] = pid_group.get(r["person_id"], r["group_key"])

        runs = {
            "SynTrav":               syntrav,
            "SMP (as reported)":     reported,
            "SMP | same pop":        simulate_matched(model, persons, persona_lookup, seed, use_budget=False, use_tours=False),
            "SMP-tour":              simulate_matched(model, persons, persona_lookup, seed, use_budget=False, use_tours=True),
            "SMP-matched":           simulate_matched(model, persons, persona_lookup, seed, use_budget=True,  use_tours=True),
            "Bootstrap person-days": bootstrap_person_days(persons, pool, seed),
        }

        for name, recs in runs.items():
            pop_rows.append({**summarise_population(name, recs), "seed": seed})
            for lbl, (real_df, n_zero) in real.items():
                if args.composition_matched:
                    gw  = ref_weights[lbl]
                    rng = np.random.default_rng(seed)
                    cov_rows.append({"seed": seed, "label": lbl, "condition": name,
                                     "coverage": composition_coverage(recs, gw)})
                    runs_b = [evaluate(real_df, resample_to_composition(recs, gw, rng),
                                       label=lbl, seed=seed + b, n_real_zero_trip=n_zero)
                              for b in range(args.B)]
                    s = {m: float(np.mean([r[m] for r in runs_b])) for m in METRICS}
                else:
                    s = evaluate(real_df, recs, label=lbl, seed=seed, n_real_zero_trip=n_zero)
                for m in METRICS:
                    rows.append({"seed": seed, "label": lbl, "condition": name, "metric": m, "value": s[m]})
        print(f"[seed {seed}] done")

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "raw.csv", index=False)

    summary = (raw.groupby(["label", "condition", "metric"])["value"]
               .agg(mean="mean", std="std").reset_index())
    summary.to_csv(out_dir / "summary.csv", index=False)

    pops = pd.DataFrame(pop_rows).groupby("condition", sort=False).mean(numeric_only=True).drop(columns="seed")
    pops.to_csv(out_dir / "population_stats.csv")
    if cov_rows:
        cov = pd.DataFrame(cov_rows).groupby(["label", "condition"], sort=False)["coverage"].mean().unstack(0)
        cov.to_csv(out_dir / "coverage.csv")

    #  Tables
    lines = [f"# Information-matched baselines (mean ± std over seeds {args.seeds})", ""]
    lines += ["Lower is better (JSD). Same evaluator, population and zero-trip padding as SynTrav.", ""]
    if args.composition_matched:
        lines += [f"Composition-matched: every condition reweighted to the persona mix of each reference "
                  f"(unweighted ODiN sample), {args.B} weighted resamples per run, averaged.", ""]
    for lbl in real:
        sub = summary[summary["label"] == lbl]
        fmt = sub.assign(v=sub["mean"].map("{:.4f}".format) + " ± " + sub["std"].map("{:.4f}".format))
        tab = fmt.pivot(index="condition", columns="metric", values="v").reindex(CONDITIONS)[METRICS]
        lines += [f"## {lbl}", "", tab.to_markdown(), ""]
    lines += ["## Trips per person (synthetic populations)", "", pops.round(3).to_markdown(), ""]
    if cov_rows:
        lines += ["## Coverage (share of reference respondents in groups with synthetic persons)", "",
                  cov.round(3).to_markdown(), ""]

    table = "\n".join(lines)
    (out_dir / "table.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
