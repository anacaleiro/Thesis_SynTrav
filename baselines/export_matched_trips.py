"""
export_matched_trips.py — Save SMP-matched trips as a CSV in the same format as
smp/results/syn_trips.csv, so the figure code can read it.

run_matched_baselines.py only writes scores (raw/summary). This re-runs the
SMP-matched condition exactly as it does there (same SynTrav population, same
seed, use_budget=True, use_tours=True) and writes the trips.

Usage
-----
    python smp/export_matched_trips.py              # seed 42
    python smp/export_matched_trips.py --seeds 3 7 42

Output
------
    smp/results/matched/syn_trips_matched_seed{s}.csv

Notes
-----
- arrival_min / duration_min are empty: the matched simulator does not produce them.
- Zero-trip persons have no rows (same as syn_trips.csv).
- Return-home trips emitted by the tour structure are kept, with
  purpose_state = "Return home" for rows where destination == "home".
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from Helpers.evaluation import load_syn_records
from smp.estimator import load_model
from smp.simulator_matched import simulate_matched
from smp.run_smp import MODEL_PATH, RESULTS_DIR
from smp.run_matched_baselines import (
    SYNTRAV_TEMPLATE, PERSONAS_JSON, population_from_syntrav,
)


def _hhmm_to_min(s):
    if not s:
        return None
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def records_to_df(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        for t in r["trips"]:
            rows.append({
                "person_id":     r["person_id"],
                "persona_group": r["group_key"],
                "day_of_week":   "weekday",
                "purpose_state": "Return home" if t.get("destination") == "home" else t["purpose"],
                "departure_min": _hhmm_to_min(t["time"]),
                "arrival_min":   None,
                "duration_min":  None,
                "distance_km":   t["distance_km"],
            })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--syntrav-template", default=str(SYNTRAV_TEMPLATE),
                   help="SynTrav JSON with {seed}; use Json_files/variance/full_seed{seed}.json for matched_variance")
    p.add_argument("--out-dir", default=str(RESULTS_DIR / "matched"))
    args = p.parse_args()

    model = load_model(MODEL_PATH)
    with open(PERSONAS_JSON, encoding="utf-8") as f:
        persona_lookup = {g["group_key"]: g for g in json.load(f)}

    out_dir = Path(args.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        persons = population_from_syntrav(load_syn_records(str(ROOT / args.syntrav_template).format(seed=seed)))
        recs = simulate_matched(model, persons, persona_lookup, seed, use_budget=True, use_tours=True)
        df = records_to_df(recs)
        out = out_dir / f"syn_trips_matched_seed{seed}.csv"
        df.to_csv(out, index=False)
        print(f"[seed {seed}] {df['person_id'].nunique()} persons with trips, {len(df)} trips -> {out}")


if __name__ == "__main__":
    main()
