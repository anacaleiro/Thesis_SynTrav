"""
B1 / B2 reweighting baselines for the Oeiras transferability test.

No LLM is involved. We take real Dutch ODiN weekday diaries and only change
HOW MUCH EACH PERSON COUNTS.

  B1: person weights from IPF so the Dutch respondents match the Oeiras
      Census 2021 population on
        (a) sex x 10-year age band
        (b) sex x employment status (employed / student / unemployed / other)
      Behaviour stays Dutch; only the population mix becomes Oeiras.
      -> competitor of C1 (C1 also gets no IMOB numbers).

  B2: B1, plus one extra step: every trip weight is multiplied by a per-mode
      factor so the overall mode share equals the IMOB 2017 AML numbers that
      are INJECTED in the Full prompt (car 58.9 / walk 23.0 / PT 15.8 /
      bicycle 0.5 / other 1.8).
      -> competitor of Full (Full also sees those numbers).

  B2p: same information as B2, but the mode-share calibration is done on PERSON
      weights. B2 multiplies each TRIP's weight by a per-mode factor, so one
      person's day can get very different weights on different trips (e.g. bike
      to work x0.016, car home x1.57): a calibrated table of trips, not a
      population of whole diaries. B2p keeps every Dutch diary whole (one weight
      per person) using entropy / raking calibration (Deville & Sarndal 1992):
      start from the B1 person weights d_i and find w_i = d_i * exp(x_i' lambda)
      as close as possible to B1 (minimum KL distance) while hitting
        (a) Oeiras Census 2021: sex x 10-year age band       (same as B1)
        (b) Oeiras Census 2021: sex x employment status      (same as B1)
        (c) IMOB 2017 AML trip mode share injected in Full   (same as B2):
            sum_i w_i * trips_i,m = share_m * sum_i w_i * trips_i   for each mode m
      -> stricter competitor of Full. What to read in its report: did it converge
      (if the Oeiras mode share is outside what Dutch diaries can be reweighted
      to, it does not), effective sample size and weight range (how few Dutch
      people carry the result), and the weight left on people who cycle at all.

Independence: this script never reads the withheld-targets file. The only
Portuguese inputs are census POPULATION COUNTS (not travel behaviour) and,
for B2 / B2p only, the injected IMOB mode share.

Inputs (all already in the repo):
  ODiN (DATA)/DATAVERSE/intermediarie_csvs/odin_train.csv   Dutch trips (same pool as the LLM patterns)
  ODiN (DATA)/DATAVERSE/ODiN Data (RAW)/Respondents.csv      exact age per person
  Portugal_POI_data/*.csv                                   Oeiras Census 2021 counts

Outputs:
  Json_files/baseline_B1_trips.csv
  Json_files/baseline_B2_trips.csv
  Json_files/baseline_report.txt        (B1 / B2)
  Json_files/baseline_B2p_trips.csv     (same columns as B1, weight = B2p weight)
  Json_files/baseline_B2p_report.txt

Usage (from the repo root, Fall2526 env):
  python Scripts/build_baselines.py
"""

import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))           # baselines/Pt_baselines
ROOT = os.path.dirname(os.path.dirname(HERE))                # project root
ODIN_TRAIN = os.path.join(ROOT, "ODiN (DATA)", "DATAVERSE", "intermediarie_csvs", "odin_train.csv")
ODIN_RESP = os.path.join(ROOT, "ODiN (DATA)", "DATAVERSE", "ODiN Data (RAW)", "Respondents.csv")
CENSUS_DIR = os.path.join(ROOT, "Portugal_POI_data")
OUT_DIR = HERE                                               # baseline CSVs/reports live next to this script
OEIRAS_CODE = "1110:Oeiras"   # municipality row (not the parish "Oeiras e São Julião...")

# ── B2 calibration target: IMOB 2017 AML mode share, exactly as INJECTED in the Full prompt ──
B2_MODE_TARGET = {"car": 58.9, "walk": 23.0, "public_transport_TC": 15.8, "bicycle": 0.5}
B2_MODE_TARGET["other"] = round(100 - sum(B2_MODE_TARGET.values()), 1)   # 1.8

# Category mappings ODiN -> IMOB
# Mode (5 classes) — same as category_mapping_ODiN_to_IMOB in the withheld file;
# everything not listed (moped, van, taxi, motorbike, ...) is "other".
MODE_IMOB = {
    "Passenger car": "car",
    "On foot": "walk",
    "Non-electric bicycle": "bicycle", "Electric bike": "bicycle", "Speed pedelec": "bicycle",
    "Train": "public_transport_TC", "Bus": "public_transport_TC", "Tram": "public_transport_TC",
    "Subway": "public_transport_TC", "Coach": "public_transport_TC",
}
# Detailed mode for the distance-by-mode table (IMOB IV.17). Car is split by role.
MODE_DETAIL = {
    "On foot": "walk",
    "Non-electric bicycle": "bicycle", "Electric bike": "bicycle", "Speed pedelec": "bicycle",
    "Train": "train", "Bus": "bus_public", "Coach": "bus_public",
    "Subway": "metro", "Tram": "metro",
}
# Purpose — CHECK against the IMOB purpose definitions before the frozen run.
PURPOSE_IMOB = {
    "To work": "work", "Professionally": "work", "Business visit in a working atmosphere": "work",
    "Taking education/course": "study",
    "Pick up/drop off people": "accompany",
    "Shopping/grocery shopping": "shopping",
    "Services/personal care": "personal_business",
    "Touring/hiking": "leisure", "Sports/hobbies": "leisure",
    "Visitors/staying over": "leisure", "Other leisure activities": "leisure",
    "Collect/deliver goods": "other", "Different purpose": "other",
    "Home": "return_home",
}
# Employment: 4 classes for weighting (what the census has) and the IMOB IV.4 labels.
EMPLOYMENT_WEIGHTING = {
    "employed": "employed", "working_retired": "employed",
    "student": "student",
    "unemployed": "unemployed",
    "retired": "other", "homemaker": "other", "inactive": "other", "incapacitated": "other",
}
EMPLOYMENT_IMOB = {
    "employed": "Trabalha", "working_retired": "Trabalha",
    "student": "Estuda",
    "unemployed": "Desempregado(a)",
    "retired": "Reformado(a)",
    "homemaker": "Doméstico(a)",
    "inactive": "Outros inativos", "incapacitated": "Outros inativos",
}

# Distance: class midpoints (km), the same values the LLM pipeline uses
# (Helpers/trajectory_generation._DIST_MIDPOINT_KM; copied because that module imports
# the LLM client libraries). Baselines use these too, so B1/B2 and the LLM conditions
# measure distance the same way. The exact ODiN distance is also missing for ~31% of
# weekday trips, while the class is always filled.
DIST_MIDPOINT_KM = {
    "0.1 to 0.5 km": 0.30, "0.5 to 1.0 km": 0.75, "1.0 to 2.5 km": 1.75, "2.5 to 3.7 km": 3.10,
    "3.7 to 5.0 km": 4.35, "5.0 to 7.5 km": 6.25, "7.5 to 10 km": 8.75, "10 to 15 km": 12.50,
    "15 to 20 km": 17.50, "20 to 30 km": 25.00, "30 to 40 km": 35.00, "40 to 50 km": 45.00,
    "50 to 75 km": 62.50, "75 to 100 km": 87.50, "100 km or more": 125.00,
}

# Age bands used for WEIGHTING (census is decennial; 80+ merged for cell size).
WEIGHT_AGE_BANDS = ["6-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def _weight_age_band(age):
    if age < 10:
        return "6-9"
    if age >= 80:
        return "80+"
    lo = (age // 10) * 10
    return f"{lo}-{lo + 9}"


def _imob_age_band(age):
    """Age bands used for EVALUATION (IMOB IV.3)."""
    if 6 <= age <= 24:
        return "6-24"
    if age <= 44:
        return "25-44"
    if age <= 64:
        return "45-64"
    if age <= 84:
        return "65-84"
    return "85+"


# ── 1. Census targets ──────────────────────────────────────────────────────────

def _census_row(name_fragment):
    path = [p for p in glob.glob(os.path.join(CENSUS_DIR, "*.csv")) if name_fragment in p]
    if len(path) != 1:
        raise FileNotFoundError(f"expected one census file containing {name_fragment!r}, found {path}")
    df = pd.read_csv(path[0], sep=";", encoding="utf-8-sig")
    return df[df.iloc[:, 0].astype(str) == OEIRAS_CODE].iloc[0]


def load_census_targets():
    """Oeiras population aged 6+, as two tables: sex x age band, sex x employment."""
    age = _census_row("Sexo e Grupo etário (decenal)")
    comm = _census_row("empregada ou estudante")
    unemp = _census_row("desempregada")

    sex_codes = {"male": "1:H", "female": "2:M"}
    decennial = ["0 - 9", "10 - 19", "20 - 29", "30 - 39", "40 - 49", "50 - 59",
                 "60 - 69", "70 - 79", "80 - 89", "90 - 99", "100 ou mais"]

    sex_age, sex_emp = {}, {}
    for sex, code in sex_codes.items():
        counts = {}
        for i, lab in enumerate(decennial, start=1):
            col = f"S7A2021:2021-{code}-{i:02d}:{lab} anos"
            counts[lab] = float(age[col])
        # ODiN covers ages 6+. The census band 0-9 is split assuming ages are
        # evenly spread inside it, so 6-9 = 4/10 of the band (approximation).
        bands = {
            "6-9": counts["0 - 9"] * 0.4,
            "10-19": counts["10 - 19"], "20-29": counts["20 - 29"], "30-39": counts["30 - 39"],
            "40-49": counts["40 - 49"], "50-59": counts["50 - 59"], "60-69": counts["60 - 69"],
            "70-79": counts["70 - 79"],
            "80+": counts["80 - 89"] + counts["90 - 99"] + counts["100 ou mais"],
        }
        pop6 = sum(bands.values())
        for b, v in bands.items():
            sex_age[(sex, b)] = v

        employed = float(comm[f"S7A2021:2021-{code}-1:Empregada-T:Total"])
        student = float(comm[f"S7A2021:2021-{code}-2:Estudante-T:Total"])
        unemployed = float(unemp[f"S7A2021:2021-{code}-T:Total-T:Total"])
        sex_emp[(sex, "employed")] = employed
        sex_emp[(sex, "student")] = student
        sex_emp[(sex, "unemployed")] = unemployed
        sex_emp[(sex, "other")] = pop6 - employed - student - unemployed   # retired, homemakers, other inactive
    return sex_age, sex_emp


# ── 2. Dutch people and trips ──────────────────────────────────────────────────

def person_id_from_move_id(move_id):
    """Exact person ID = trip ID without its last two digits (the trip number).

    Do NOT use "Unique ID for each OP" / OPID: in odin_train.csv and Respondents.csv
    it is stored rounded to 6 significant digits (e.g. 300000882980 -> 300001000000),
    so one rounded ID lumps ~2-3 different people together. The trip ID
    ("Unique ID for every move" / VerplID) is exact; dropping its last two digits
    gives the exact person (checked: 21,794 weekday persons, matching persona_objects
    n_persons; 0 persons with conflicting sex, activity status, postcode or age).
    """
    return pd.to_numeric(move_id, errors="coerce").astype("Int64") // 100


def load_respondent_ages():
    """Exact age per person, keyed by the exact person ID (see person_id_from_move_id).
    Respondents without any trip have VerplID '#NULL!' and are dropped (B1 uses trip-makers only)."""
    resp = pd.read_csv(ODIN_RESP, usecols=["VerplID", "Leeftijd"], dtype=str)
    resp["person_id"] = person_id_from_move_id(resp["VerplID"])
    resp["Leeftijd"] = pd.to_numeric(resp["Leeftijd"], errors="coerce")
    return resp.dropna(subset=["person_id", "Leeftijd"]).drop_duplicates("person_id")[["person_id", "Leeftijd"]]


def load_odin():
    cols = [
        "Unique ID for every move", "group_key", "Gender OP", "Activity_status", "DayType",
        "Destination/Purpose", "Main mode of transport travel", "Role in the main mode of transportation",
        "Departure time transfer", "Departure minute displacement", "Arrival time transfer",
        "Travel distance in the Netherlands (in hectometers)", "Travel distance class in the Netherlands",
    ]
    trips = pd.read_csv(ODIN_TRAIN, usecols=cols, low_memory=False)
    trips = trips[trips["DayType"] == "weekday"].copy()
    trips["person_id"] = person_id_from_move_id(trips["Unique ID for every move"])

    resp = load_respondent_ages()
    trips = trips.merge(resp, on="person_id", how="left")
    n_no_age = trips.loc[trips["Leeftijd"].isna(), "person_id"].nunique()
    trips = trips.dropna(subset=["Leeftijd"])

    t = pd.DataFrame({
        "person_id": trips["person_id"],
        "group_key": trips["group_key"],
        "sex": trips["Gender OP"].str.lower().map({"man": "male", "woman": "female"}),
        "age": trips["Leeftijd"].astype(int),
        "activity_status_odin": trips["Activity_status"],
        "purpose_odin": trips["Destination/Purpose"],
        "mode_odin": trips["Main mode of transport travel"],
        "car_role": trips["Role in the main mode of transportation"],
        "departure_hour": trips["Departure time transfer"],
        "departure_minute": trips["Departure minute displacement"],
        "arrival_hour": trips["Arrival time transfer"],
        "distance_class": trips["Travel distance class in the Netherlands"],
        "distance_km": trips["Travel distance class in the Netherlands"].map(DIST_MIDPOINT_KM),
        "distance_km_exact": trips["Travel distance in the Netherlands (in hectometers)"] / 10.0,
    })
    unmapped_dist = sorted(t.loc[t["distance_km"].isna(), "distance_class"].dropna().unique())
    if unmapped_dist:
        raise ValueError(f"Distance classes without a midpoint: {unmapped_dist}")
    t["age_band_weighting"] = t["age"].map(_weight_age_band)
    t["age_band_imob"] = t["age"].map(_imob_age_band)
    t["employment_weighting"] = t["activity_status_odin"].map(EMPLOYMENT_WEIGHTING)
    t["employment_imob"] = t["activity_status_odin"].map(EMPLOYMENT_IMOB)
    t["mode_imob"] = t["mode_odin"].map(MODE_IMOB).fillna("other")
    detail = t["mode_odin"].map(MODE_DETAIL)
    is_car = t["mode_odin"] == "Passenger car"
    detail[is_car & (t["car_role"] == "Passenger")] = "car_passenger"
    detail[is_car & (t["car_role"] != "Passenger")] = "car_driver"
    t["mode_detail"] = detail.fillna("other")
    t["purpose_imob"] = t["purpose_odin"].map(PURPOSE_IMOB).fillna("other")

    # First work trip of each person / first study trip (for the Census commute-mode comparison)
    t["dep_minutes"] = t["departure_hour"] * 60 + t["departure_minute"].fillna(0)
    t = t.sort_values(["person_id", "dep_minutes"]).reset_index(drop=True)
    for purpose, flag in [("work", "first_work_trip"), ("study", "first_study_trip")]:
        first_idx = t[t["purpose_imob"] == purpose].groupby("person_id").head(1).index
        t[flag] = False
        t.loc[first_idx, flag] = True

    unmapped_status = sorted(t.loc[t["employment_weighting"].isna(), "activity_status_odin"].dropna().unique())
    t = t.dropna(subset=["sex", "employment_weighting"])
    return t, n_no_age, unmapped_status


# ── 3. IPF (raking) on persons ─────────────────────────────────────────────────

def ipf(persons, margins, max_iter=1000, tol=1e-8):
    """Classic raking. persons: DataFrame with one row per person.
    margins: list of (list_of_columns, {cell_tuple: target_count}).
    Starts from equal weights (the LLM patterns were also built unweighted)."""
    w = np.ones(len(persons))
    keys = [persons[cols].apply(tuple, axis=1) for cols, _ in margins]
    for it in range(max_iter):
        max_change = 0.0
        for key, (_, target) in zip(keys, margins):
            current = pd.Series(w).groupby(key.values).sum()
            factor = key.map(lambda k: target.get(k, 0.0) / current[k] if current.get(k, 0) > 0 else 0.0).values
            max_change = max(max_change, np.abs(factor - 1).max())
            w = w * factor
        if max_change < tol:
            return w, it + 1
    return w, max_iter


# ── 4. Build B1 and B2 (then B2p, section 5) ───────────────────────────────────

def main():
    sex_age_t, sex_emp_t = load_census_targets()
    trips, n_no_age, unmapped_status = load_odin()

    persons = trips.drop_duplicates("person_id")[
        ["person_id", "sex", "age_band_weighting", "employment_weighting"]].reset_index(drop=True)

    # Census cells with no Dutch respondent at all cannot be matched (e.g. employed 6-9);
    # report any target cell that has no people in it.
    empty_cells = [c for c in sex_age_t if not ((persons["sex"] == c[0]) & (persons["age_band_weighting"] == c[1])).any()]
    empty_cells += [c for c in sex_emp_t if not ((persons["sex"] == c[0]) & (persons["employment_weighting"] == c[1])).any()]

    w, n_iter = ipf(persons, [
        (["sex", "age_band_weighting"], sex_age_t),
        (["sex", "employment_weighting"], sex_emp_t),
    ])
    persons["weight"] = w
    # Scale weights so they average 1 per person (only relative weights matter).
    persons["weight"] = persons["weight"] / persons["weight"].mean()

    b1 = trips.merge(persons[["person_id", "weight"]], on="person_id")

    # B2: per-mode factor on top of B1 so the weighted mode share = injected IMOB share
    b1_share = b1.groupby("mode_imob")["weight"].sum() / b1["weight"].sum() * 100
    mode_factor = {m: B2_MODE_TARGET[m] / b1_share[m] for m in B2_MODE_TARGET if m in b1_share}
    b2 = b1.copy()
    b2["weight"] = b2["weight"] * b2["mode_imob"].map(mode_factor)

    out_cols = ["person_id", "group_key", "weight", "sex", "age", "age_band_imob", "employment_imob",
                "activity_status_odin", "mode_imob", "mode_detail", "mode_odin",
                "purpose_imob", "purpose_odin", "departure_hour", "departure_minute",
                "arrival_hour", "distance_class", "distance_km", "distance_km_exact", "first_work_trip", "first_study_trip"]
    b1[out_cols].to_csv(os.path.join(OUT_DIR, "baseline_B1_trips.csv"), index=False)
    b2[out_cols].to_csv(os.path.join(OUT_DIR, "baseline_B2_trips.csv"), index=False)

    # ── Report: did the weighting hit its targets? ──
    lines = ["B1 / B2 reweighting baselines — build report", "=" * 60, ""]
    lines += [f"Dutch sample: weekday trips from odin_train.csv",
              f"  persons: {len(persons):,}   trips: {len(b1):,}",
              f"  persons dropped (no exact age in Respondents.csv): {n_no_age}",
              f"  trips with distance class: {b1['distance_km'].notna().sum():,}  "
              f"(exact km available: {b1['distance_km_exact'].notna().sum():,})",
              f"  unmapped activity statuses (dropped): {unmapped_status or 'none'}",
              f"IPF: converged in {n_iter} iterations; empty target cells: {empty_cells or 'none'}",
              f"Effective sample size (Kish): {persons['weight'].sum()**2 / (persons['weight']**2).sum():,.0f} "
              f"of {len(persons):,} persons",
              f"Weight range: {persons['weight'].min():.2f} – {persons['weight'].max():.2f}", ""]

    total_t = sum(sex_age_t.values())
    total_w = persons["weight"].sum()

    def share_table(title, cols, target):
        got = persons.groupby(cols)["weight"].sum() / total_w * 100
        rows = [title, f"  {'cell':<28}{'census %':>10}{'B1 %':>10}{'unweighted %':>14}"]
        raw = persons.groupby(cols).size() / len(persons) * 100
        for cell, v in target.items():
            rows.append(f"  {' / '.join(cell):<28}{v / total_t * 100:>10.2f}{got.get(cell, 0):>10.2f}{raw.get(cell, 0):>14.2f}")
        return rows + [""]

    lines += share_table("Sex x age band (persons):", ["sex", "age_band_weighting"], sex_age_t)
    lines += share_table("Sex x employment (persons):", ["sex", "employment_weighting"], sex_emp_t)

    def mode_share(df):
        return df.groupby("mode_imob")["weight"].sum() / df["weight"].sum() * 100
    raw_mode = trips.groupby("mode_imob").size() / len(trips) * 100
    m1, m2 = mode_share(b1), mode_share(b2)
    lines += ["Overall trip mode share (%):",
              f"  {'mode':<22}{'Dutch raw':>10}{'B1':>8}{'B2':>8}{'B2 target':>11}{'B2 factor':>11}"]
    for m in ["car", "walk", "public_transport_TC", "bicycle", "other"]:
        lines.append(f"  {m:<22}{raw_mode.get(m, 0):>10.2f}{m1.get(m, 0):>8.2f}{m2.get(m, 0):>8.2f}"
                     f"{B2_MODE_TARGET[m]:>11.1f}{mode_factor.get(m, float('nan')):>11.3f}")
    lines += ["",
              "Notes:",
              "- Census ages 6-9 = 0.4 x the 0-9 band (even spread assumed).",
              "- distance_km = midpoint of the ODiN distance class (same midpoints as the LLM);",
              "  distance_km_exact = ODiN exact distance, kept for reference only.",
              "- Census 'other' = population 6+ minus employed, students and unemployed.",
              "- B2 uses the IMOB AML shares injected in Full; IMOB's 15.8% PT includes taxi,",
              "  ODiN taxi is in 'other' here (see 'injected_15.8_vs_TC' in the withheld file).",
              "- This script does not read the withheld-targets file."]

    report = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "baseline_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)

    # ── B2p: person-level mode calibration, starting from the B1 weights ──
    print()
    build_b2p(b1[out_cols].reset_index(drop=True), sex_age_t, sex_emp_t)


# ── 5. B2p (person-level mode calibration) ─────────────────────────────────────

B2P_MODES = ["car", "walk", "public_transport_TC", "bicycle", "other"]


def calibrate(X, targets, d, max_iter=200, tol=1e-10):
    """Raking calibration: w = d * exp(X @ lam) with X.T @ w = targets.
    Newton on the convex dual  f(lam) = sum(w) - lam . targets  with backtracking.
    Returns w, converged, iterations, max relative constraint error."""
    lam = np.zeros(X.shape[1])
    scale = np.maximum(np.abs(targets), 1.0)

    def f(l):
        return np.sum(d * np.exp(X @ l)) - l @ targets

    for it in range(1, max_iter + 1):
        w = d * np.exp(X @ lam)
        grad = X.T @ w - targets
        err = np.max(np.abs(grad) / scale)
        if err < tol:
            return w, True, it, err
        H = X.T @ (X * w[:, None])
        step = np.linalg.lstsq(H, grad, rcond=None)[0]
        t, f0 = 1.0, f(lam)
        while f(lam - t * step) > f0 - 1e-4 * t * (grad @ step) and t > 1e-12:
            t /= 2
        lam = lam - t * step
        if not np.all(np.isfinite(lam)):
            break
    w = d * np.exp(X @ lam)
    return w, False, it, np.max(np.abs(X.T @ w - targets) / scale)


def build_b2p(trips, sex_age_t, sex_emp_t):
    """trips: the B1 trip table (one row per trip, 'weight' = B1 person weight)."""
    persons = trips.drop_duplicates("person_id")[["person_id", "weight", "sex", "age", "activity_status_odin"]]
    persons = persons.set_index("person_id")
    persons["age_band"] = persons["age"].map(_weight_age_band)
    persons["employment"] = persons["activity_status_odin"].map(EMPLOYMENT_WEIGHTING)
    n = len(persons)
    d = persons["weight"].to_numpy()

    # Trips per person by mode
    counts = (trips.groupby(["person_id", "mode_imob"]).size().unstack(fill_value=0)
              .reindex(index=persons.index, columns=B2P_MODES, fill_value=0))
    n_trips = counts.sum(axis=1).to_numpy()

    # Census targets, scaled to the number of persons (weights average 1, as in B1)
    total = sum(sex_age_t.values())
    cols, targets = [], []
    for (sex, band), v in sex_age_t.items():
        cols.append(((persons["sex"] == sex) & (persons["age_band"] == band)).astype(float).to_numpy())
        targets.append(v / total * n)
    for (sex, emp), v in sex_emp_t.items():
        if emp == "other":          # implied: sex totals are already fixed by sex x age
            continue
        cols.append(((persons["sex"] == sex) & (persons["employment"] == emp)).astype(float).to_numpy())
        targets.append(v / total * n)
    # Mode share as linear constraints: sum w_i (trips_im - s_m trips_i) = 0
    for m in B2P_MODES[:-1]:        # 'other' implied (shares sum to 100)
        cols.append(counts[m].to_numpy() - B2_MODE_TARGET[m] / 100 * n_trips)
        targets.append(0.0)
    X, T = np.column_stack(cols), np.array(targets)

    w, ok, n_iter, max_err = calibrate(X, T, d)
    w = w / w.mean()
    persons["weight_b2p"] = w

    # ── Outputs ──
    out = trips.drop(columns="weight").merge(persons["weight_b2p"].rename("weight"),
                                             left_on="person_id", right_index=True)
    out = out[trips.columns]
    out.to_csv(os.path.join(OUT_DIR, "baseline_B2p_trips.csv"), index=False)

    def ess(x):
        return x.sum() ** 2 / (x ** 2).sum()

    def mode_share(wt):
        tw = trips["person_id"].map(pd.Series(wt, index=persons.index))
        return trips.assign(w=tw).groupby("mode_imob")["w"].sum() / tw.sum() * 100

    cyclist = counts["bicycle"].to_numpy() > 0
    ratio = w / (d / d.mean())
    top1 = np.sort(w)[::-1][: max(1, n // 100)].sum() / w.sum() * 100
    s1, s2p = mode_share(d), mode_share(w)

    lines = ["B2p baseline (person-level mode calibration) — build report", "=" * 60, "",
             f"Persons: {n:,}   trips: {len(trips):,}   (from the B1 weights)",
             f"Calibration: {'CONVERGED' if ok else 'DID NOT CONVERGE'} after {n_iter} iterations; "
             f"max relative constraint error {max_err:.2e}",
             "",
             "Weight diagnostics            B1          B2p",
             f"  effective sample size   {ess(d):>8,.0f}     {ess(w):>8,.0f}   (of {n:,})",
             f"  min weight              {d.min() / d.mean():>8.3f}     {w.min():>8.3g}",
             f"  max weight              {d.max() / d.mean():>8.2f}     {w.max():>8.2f}",
             f"  weight share top 1%     {np.sort(d)[::-1][: max(1, n // 100)].sum() / d.sum() * 100:>7.1f}%     {top1:>7.1f}%",
             f"  persons with weight < 1% of their B1 weight: {(ratio < 0.01).sum():,} ({(ratio < 0.01).mean() * 100:.1f}%)",
             "",
             f"People who cycle at least once: {cyclist.sum():,} ({cyclist.mean() * 100:.1f}% of persons)",
             f"  their share of total weight:  B1 {d[cyclist].sum() / d.sum() * 100:.1f}%   "
             f"B2p {w[cyclist].sum() / w.sum() * 100:.2f}%",
             "",
             "Overall trip mode share (%):",
             f"  {'mode':<22}{'B1':>8}{'B2p':>8}{'target':>8}"]
    for m in B2P_MODES:
        lines.append(f"  {m:<22}{s1.get(m, 0):>8.2f}{s2p.get(m, 0):>8.2f}{B2_MODE_TARGET[m]:>8.1f}")

    def check(title, col, tgt):
        got = persons.groupby(["sex", col])["weight_b2p"].sum() / w.sum() * 100
        rows = ["", title, f"  {'cell':<26}{'census %':>10}{'B2p %':>10}"]
        for cell, v in tgt.items():
            rows.append(f"  {' / '.join(cell):<26}{v / total * 100:>10.2f}{got.get(cell, 0):>10.2f}")
        return rows

    lines += check("Sex x age band (persons):", "age_band", sex_age_t)
    lines += check("Sex x employment (persons):", "employment", sex_emp_t)
    lines += ["",
              "Notes:",
              "- Weights start from B1 and change as little as possible (minimum KL distance).",
              "- Same information as B2 / Full: census counts + injected IMOB AML mode share.",
              "- Each person keeps one weight, so every weighted diary is a whole real Dutch day.",
              "- This script does not read the withheld-targets file."]
    report = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "baseline_B2p_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
