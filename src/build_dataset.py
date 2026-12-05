"""Build the Sri Lanka Household Food Insecurity dataset from the BRIGHT survey (IFPRI, 2024-25).

Input : the BRIGHT survey files, unzipped into data/raw/bright/ (folders "Data" and "Documentation").
Output: data/processed/sl_household_food_insecurity.csv (one row per household).

Steps
  1. Label     - FIES food insecurity score (8 yes/no questions) -> food_insecure = score >= 4.
  2. Features  - easy-to-ask household details: location, family, education, work, housing,
                 assets, money, shocks and welfare.
  3. Save      - readable column names and values (no survey codes).

Run: python src/build_dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bright"
OUT = ROOT / "data" / "processed" / "sl_household_food_insecurity.csv"

DONT_KNOW = [998, 999, -99]  # survey codes for "don't know" / "other"


def read(module):
    return pd.read_csv(RAW / "Data" / f"{module}.tab", sep="\t", low_memory=False)


def codebook(module, variable):
    """Return {code: label} for one survey question."""
    cb = pd.read_csv(RAW / "Documentation" / "Codebook" / f"{module}_codebook.tab", sep="\t")
    cb["Variable Name"] = cb["Variable Name"].ffill()
    rows = cb[(cb["Variable Name"] == variable) & cb["Answer Code"].notna()]
    return dict(zip(rows["Answer Code"].astype(int), rows["Answer Label"]))


def clean(series):
    """Numeric value with 'don't know' codes removed."""
    s = pd.to_numeric(series, errors="coerce")
    return s.where(~s.isin(DONT_KNOW))


def yes(series):
    return (clean(series) == 1).astype(int)


# ---------------------------------------------------------------- 1. label
def food_insecurity_label():
    """FIES: 8 yes/no questions about the last 12 months. Asked to a woman (most homes) or a man."""
    women, men = read("mod_l1_food_security_w"), read("mod_l2_food_security_m")
    q_w = [f"l1_0{i}" for i in range(1, 9)]
    q_m = [f"l2_0{i}" for i in range(1, 9)]
    answered_by_woman = women[q_w].notna().all(axis=1).to_numpy()[:, None]
    answers = pd.DataFrame(np.where(answered_by_woman, women[q_w], men[q_m]), columns=range(1, 9))
    valid = answers.isin([1, 2]).all(axis=1)                 # 1 = yes, 2 = no
    label = pd.DataFrame({"household_id": women["hhcode"], "fies_score": (answers == 1).sum(axis=1)})[valid]
    label["food_insecure"] = (label.fies_score >= 4).astype(int)        # moderate or severe
    label["severely_food_insecure"] = (label.fies_score >= 7).astype(int)
    return label


# ---------------------------------------------------------------- 2. features
def location():
    a = read("mod_a_household_identification")
    return pd.DataFrame({
        "household_id": a.hhcode,
        "district": a.a_02_district.map(codebook("mod_a_household_identification", "a_02_district")),
        "sector": a.a_05.map({1: "Urban", 2: "Rural", 3: "Estate"}),
        "survey_weight": a.hhweight,
    })


EDUCATION = {1: "Primary", 2: "O/L", 3: "A/L", 4: "Vocational/Diploma", 5: "Vocational/Diploma",
             6: "Vocational/Diploma", 7: "Degree or higher", 8: "Degree or higher", 9: "Degree or higher"}


def family():
    r = read("mod_b0_roster_long")[["hhcode", "pid", "b0_02", "b0_03", "b0_04_years"]]
    r = r.merge(read("mod_b2_roster_long")[["hhcode", "pid", "b2_06", "b2_08"]], on=["hhcode", "pid"], how="left")
    r = r.merge(read("mod_b3_roster_long")[["hhcode", "pid", "b3_01"]], on=["hhcode", "pid"], how="left")
    r["age"] = clean(r.b0_04_years)
    r["education"] = clean(r.b2_08).map(EDUCATION)
    r.loc[r.education.isna() & (clean(r.b2_06) == 1), "education"] = "Below primary"
    r.loc[clean(r.b2_06) == 0, "education"] = "No schooling"

    g = r.groupby("hhcode")
    fam = pd.DataFrame({
        "household_size": g.size(),
        "children_under_15": g.age.apply(lambda a: (a < 15).sum()),
        "elderly_60_plus": g.age.apply(lambda a: (a >= 60).sum()),
        "chronically_ill_members": g.b3_01.apply(lambda s: (clean(s) == 1).sum()),
    })
    head = r[r.b0_03 == 1].drop_duplicates("hhcode").set_index("hhcode")
    fam["head_gender"] = head.b0_02.map({0: "Male", 1: "Female"})
    fam["head_age"] = head.age
    fam["head_education"] = head.education
    return fam.rename_axis("household_id").reset_index()


def work():
    e = read("mod_h1_primary_employment_long")
    status = clean(e.h1_01)
    e["daily_wage"] = (status == 1).astype(int)          # 1 = daily waged worker
    e["salaried"] = (status == 2).astype(int)            # 2 = monthly salaried
    e["employed"] = status.between(1, 6).astype(int)
    w = e.groupby("hhcode")[["employed", "daily_wage", "salaried"]].sum()
    w.columns = ["employed_members", "daily_wage_workers", "salaried_workers"]
    return w.rename_axis("household_id").reset_index()


HOUSE_TYPE = {1: "Single house", 2: "Single house", 3: "Single house", 7: "Single house", 4: "Attached house/Annex",
              5: "Flat/Apartment", 6: "Flat/Apartment", 8: "Line room", 9: "Slum/Temporary", 10: "Slum/Temporary"}
WALL = {1: "Brick", 2: "Cement block", 3: "Stone", 4: "Cabook", 5: "Clay/Mud", 6: "Cadjan/Palmyrah", 7: "Wood",
        8: "Asbestos/Metal sheet", 11: "Asbestos/Metal sheet", 9: "Other", 10: "Other"}
FLOOR = {1: "Cement", 2: "Tiles/Granite", 6: "Concrete", 3: "Mud/Sand", 5: "Mud/Sand", 4: "Wood", 7: "Other"}
TOILET = {1: "Flush (sewer/septic)", 2: "Flush (sewer/septic)", 3: "Flush (pit/other)", 4: "Flush (pit/other)",
          5: "Flush (pit/other)", 6: "Pit latrine", 7: "Pit latrine", 8: "Pit latrine", 9: "Pit latrine",
          10: "Pit latrine", 11: "Other", 12: "Other", 13: "Other", 14: "No toilet"}
WATER = {1: "Protected well", 2: "Unprotected well", 3: "Tube well", 4: "Tap water", 5: "Tap water", 6: "Tap water",
         7: "Tap water", 8: "River/Tank/Stream", 12: "River/Tank/Stream", 9: "Other", 15: "Other",
         10: "Bottled/Filtered", 13: "Bottled/Filtered", 16: "Bottled/Filtered", 11: "Bowser", 14: "Bowser"}


def housing():
    c = read("mod_c_housing")
    h = pd.DataFrame({
        "household_id": c.hhcode,
        "house_type": clean(c.c1_01).map(HOUSE_TYPE).fillna("Other"),
        "bedrooms": clean(c.c1_02),
        "wall_material": clean(c.c1_04).map(WALL).fillna("Other"),
        "floor_material": clean(c.c1_05).map(FLOOR).fillna("Other"),
        "toilet_type": clean(c.c1_08).map(TOILET).fillna("Other"),
        "has_grid_electricity": yes(c.c1_11_1),
    })
    w = read("mod_l4_water_source")
    h = h.merge(pd.DataFrame({"household_id": w.hhcode,
                              "drinking_water": clean(w.l4_01).map(WATER).fillna("Other")}), on="household_id", how="left")
    return h


def assets():
    d = read("mod_d_assets")
    count = lambda col: clean(d[col]).fillna(0)  # noqa: E731
    a = pd.DataFrame({
        "household_id": d.hhcode,
        "has_fridge": yes(d.d_15),
        "has_washing_machine": yes(d.d_12),
        "tv_count": count("d_05"),
        "smartphone_count": count("d_08"),
        "computer_count": count("d_06"),
        "motorbike_count": count("d_20"),
        "three_wheeler_count": count("d_21"),
        "car_van_count": count("d_22"),
    })
    livestock = read("mod_g1_livestock")
    a["owns_livestock"] = yes(livestock.set_index("hhcode").g1_00a).reindex(a.household_id).to_numpy()
    items = ["has_fridge", "has_washing_machine", "tv_count", "smartphone_count", "computer_count",
             "motorbike_count", "three_wheeler_count", "car_van_count", "owns_livestock"]
    a["asset_types_owned"] = (a[items] > 0).sum(axis=1)
    return a


def money():
    debt, sav = read("mod_n1_debt"), read("mod_n2_savings")
    informal = ["n1_01_5", "n1_01_7", "n1_01_11"]  # money lender/pawn, village collector, friends/family
    return pd.DataFrame({
        "household_id": debt.hhcode,
        "has_debt": yes(debt.n1_0),
        "has_informal_loan": (sum(yes(debt[c]) for c in informal) > 0).astype(int),
        "has_bank_account": yes(sav.set_index("hhcode").n2_01).reindex(debt.hhcode).to_numpy(),
    })


SHOCKS = {"o1_01_1": "shock_food_prices", "o1_01_4": "shock_job_or_income_loss", "o1_01_7": "shock_death_or_illness",
          "o1_01_9": "shock_floods", "o1_01_12": "shock_drought", "o1_01_13": "shock_crop_pests"}


def shocks():
    o = read("mod_o1_shocks")
    s = pd.DataFrame({"household_id": o.hhcode})
    for col, name in SHOCKS.items():
        s[name] = yes(o[col])
    all_shocks = [c for c in o.columns if c.startswith("o1_01_") and c.split("_")[-1].isdigit()]
    s["number_of_shocks"] = sum(yes(o[c]) for c in all_shocks)
    return s


def welfare():
    r = read("mod_r1_cash_long")
    aswesuma = r[(clean(r.r1_01) == 1) & (clean(r.r1_02) == 1)].hhcode.unique()   # programme 1 = Aswesuma
    hh = read("mod_a_household_identification").hhcode
    return pd.DataFrame({"household_id": hh, "receives_aswesuma": hh.isin(aswesuma).astype(int)})


# ---------------------------------------------------------------- 3. build
def main():
    df = location()
    for part in [family, work, housing, assets, money, shocks, welfare]:
        df = df.merge(part(), on="household_id", how="left")
    df[["employed_members", "daily_wage_workers", "salaried_workers"]] = (
        df[["employed_members", "daily_wage_workers", "salaried_workers"]].fillna(0))
    df = df.merge(food_insecurity_label(), on="household_id", how="inner")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {OUT.name}: {len(df):,} households, {df.shape[1]} columns")
    print(f"Food insecure: {df.food_insecure.mean():.1%} "
          f"(weighted {np.average(df.food_insecure, weights=df.survey_weight):.1%})")


if __name__ == "__main__":
    main()
