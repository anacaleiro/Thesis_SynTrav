# ── Oracle baseline: balanced real-sample control for DARD (and SD/SI/DailyLoc) ──
# Answers: how much of the reported divergence is the model being imperfect,
# vs. just the mismatch between a balanced 5-per-persona sample and the
# unbalanced real ODiN population? Draws 5 REAL ODiN respondents per weekday
# persona (same structure as your synthetic agents), scores them with the
# identical evaluate() pipeline against the real reference, repeated over seeds.

import random
import pandas as pd

from Helpers.evaluation import evaluate


def build_oracle_records(odin_train_df, weekday_group_keys, seed, n_per_group=5, n_zero_trip=0):
    """
    Sample n_per_group real ODiN respondents per weekday persona group_key from
    odin_train_df (which already carries a `group_key` column matching the
    persona taxonomy), and package them in the same {group_key, trips} shape
    load_syn_records() produces — so evaluate() can score them unmodified.

    n_zero_trip: number of zero-trip placeholder records ({"trips": []}) to
    append. odin_train_df is trip-level only — a person who made zero trips
    that day has no rows in it, so the sampling above can never draw one; the
    oracle would otherwise be 100% trip-makers by construction, unlike the
    (zero-trip-corrected) reference it's scored against. This mirrors the
    atypical zero-trip agents your synthetic pipeline includes, so DailyLoc is
    scored on a comparable population instead of being structurally penalized.

    Returns (records, sampled_person_ids) — the id set is needed by the caller
    to exclude these people from the reference before scoring, so the oracle
    isn't partly comparing itself to itself.
    """
    rng = random.Random(seed)
    records, sampled_ids = [], set()

    for gk in weekday_group_keys:
        gdf = odin_train_df[odin_train_df["group_key"] == gk]
        person_ids = gdf["Person_index"].unique().tolist()
        chosen = rng.sample(person_ids, min(n_per_group, len(person_ids)))
        sampled_ids.update(chosen)
        for pid in chosen:
            p_trips = gdf[gdf["Person_index"] == pid].sort_values("Trip_ID")
            trips = [
                {
                    "purpose":              row["Motive"],
                    "departure_time_class": row["Departure time class"],
                    "distance_class":       row["Travel distance class in the Netherlands"],
                }
                for _, row in p_trips.iterrows()
            ]
            records.append({"group_key": gk, "trips": trips})

    records += [{"group_key": "oracle_zero_trip", "trips": []} for _ in range(n_zero_trip)]

    return records, sampled_ids


def run_oracle_baseline(
    odin_train_df, real_weekday_df, persona_objects,
    seeds=(3, 7, 13, 27, 42), n_per_group=5,
    n_real_zero_trip=0, geo_lookup=None,
):
    """
    Runs the oracle baseline across `seeds`, returns a per-seed DataFrame plus
    the mean/std summary row (same shape as your evaluate_seeds() outputs).
    """
    weekday_groups = [
        p["group_key"] for p in persona_objects if p.get("day_type") == "weekday"
    ]

    # Real-side zero-trip persons are scaled into the reference proportionally
    # to real_weekday_df's own trip-making population (see the Rotterdam
    # scaling elsewhere in this notebook for the same pattern). The oracle
    # sample needs the identical treatment on its own side, scaled to its own
    # (much smaller) size, or DailyLoc compares a 100%-mobile oracle against a
    # reference that isn't — see build_oracle_records()'s n_zero_trip docstring.
    n_trip_making_ref = real_weekday_df["Person_index"].nunique()

    rows = []
    for seed in seeds:
        # n_zero_trip depends on the oracle's own size, so build once without
        # it to get that count, then rebuild with the scaled amount included.
        base_records, sampled_ids = build_oracle_records(
            odin_train_df, weekday_groups, seed, n_per_group
        )
        oracle_n_zero_trip = (
            round(n_real_zero_trip * len(base_records) / n_trip_making_ref)
            if n_trip_making_ref else 0
        )
        records = base_records + [
            {"group_key": "oracle_zero_trip", "trips": []} for _ in range(oracle_n_zero_trip)
        ]

        # Exclude the sampled people from the reference — otherwise the oracle
        # partly gets scored against itself, which artificially deflates its
        # divergence relative to what the model comparison faces (synthetic
        # agents are never part of the real reference at all).
        real_excl = real_weekday_df[~real_weekday_df["Person_index"].isin(sampled_ids)]

        scores = evaluate(
            real_excl, records,
            geo_lookup=geo_lookup,
            label=f"oracle_seed{seed}",
            seed=seed,
            n_real_zero_trip=n_real_zero_trip,
        )
        scores["seed"] = seed
        scores["n_people"] = len(records)
        scores["n_zero_trip_added"] = oracle_n_zero_trip
        rows.append(scores)

    per_seed = pd.DataFrame(rows).set_index("seed")[
        ["SD", "SI", "DARD", "DailyLoc", "n_people", "n_zero_trip_added"]
    ]

    summary = per_seed[["SD", "SI", "DARD", "DailyLoc"]].agg(["mean", "std"]).T
    summary.columns = ["mean", "std"]

    return per_seed, summary


def format_oracle_table(per_seed, summary, metrics=("SD", "SI", "DARD", "DailyLoc")):
    """
    Per-seed scores plus a trailing "Mean ± std" row, values pre-formatted as
    strings — ready for display(), or print(table.to_markdown(tablefmt="grid"))
    for the box-drawn version (requires the `tabulate` package).
    """
    mean_std_row = pd.Series(
        {m: f"{summary.loc[m, 'mean']:.3f} ± {summary.loc[m, 'std']:.3f}" for m in metrics},
        name="Mean ± std",
    )

    table = per_seed[list(metrics)].round(3).astype(str)
    table.index.name = "Seed"
    table.index = table.index.astype(str)

    return pd.concat([table, mean_std_row.to_frame().T])
