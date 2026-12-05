"""Streamlit app: estimate a Sri Lankan household's risk of food insecurity.

Run locally: streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL = joblib.load(ROOT / "models" / "food_insecurity_model.joblib")
META = json.loads((ROOT / "models" / "metrics.json").read_text())
OPTIONS = META["category_values"]

st.set_page_config(page_title="Food Insecurity Risk – Sri Lanka", page_icon="🍚", layout="wide")
st.title("🍚 Household Food Insecurity Risk – Sri Lanka")
st.write("Enter a household's details to estimate how likely it is to be **moderately or severely food insecure**. "
         "The model was trained on 6,808 households from the BRIGHT survey (IFPRI, 2024–25).")

yes_no = {"No": 0, "Yes": 1}

with st.form("household"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("📍 Location")
        district = st.selectbox("District", OPTIONS["district"], index=OPTIONS["district"].index("Colombo"))
        sector = st.selectbox("Sector", OPTIONS["sector"], index=OPTIONS["sector"].index("Rural"))

        st.subheader("👨‍👩‍👧 Family")
        household_size = st.number_input("Household members", 1, 20, 4)
        children = st.number_input("Children under 15", 0, 15, 1)
        elderly = st.number_input("Members aged 60+", 0, 10, 0)
        ill = st.number_input("Members with a chronic illness/disability", 0, 10, 0)
        head_gender = st.selectbox("Head of household", ["Male", "Female"])
        head_age = st.number_input("Head's age", 15, 100, 45)
        head_education = st.selectbox("Head's education", ["No schooling", "Below primary", "Primary", "O/L", "A/L",
                                                           "Vocational/Diploma", "Degree or higher"], index=3)

    with c2:
        st.subheader("💼 Work")
        employed = st.number_input("Working members", 0, 15, 1)
        daily_wage = st.number_input("…of them daily-wage workers", 0, 15, 0)
        salaried = st.number_input("…of them monthly salaried", 0, 15, 1)

        st.subheader("🏠 Housing")
        house_type = st.selectbox("House type", OPTIONS["house_type"], index=OPTIONS["house_type"].index("Single house"))
        bedrooms = st.number_input("Bedrooms", 0, 10, 2)
        wall = st.selectbox("Wall material", OPTIONS["wall_material"], index=OPTIONS["wall_material"].index("Brick"))
        floor = st.selectbox("Floor material", OPTIONS["floor_material"], index=OPTIONS["floor_material"].index("Cement"))
        toilet = st.selectbox("Toilet", OPTIONS["toilet_type"], index=OPTIONS["toilet_type"].index("Flush (pit/other)"))
        water = st.selectbox("Drinking water", OPTIONS["drinking_water"], index=OPTIONS["drinking_water"].index("Tap water"))
        electricity = st.radio("Grid electricity", ["Yes", "No"], horizontal=True)

    with c3:
        st.subheader("📺 Assets")
        fridge = st.radio("Refrigerator", ["Yes", "No"], horizontal=True)
        washing = st.radio("Washing machine", ["No", "Yes"], horizontal=True)
        tv = st.number_input("TVs", 0, 10, 1)
        phones = st.number_input("Smartphones", 0, 10, 2)
        computers = st.number_input("Computers/laptops", 0, 10, 0)
        motorbikes = st.number_input("Motorbikes", 0, 10, 1)
        three_wheelers = st.number_input("Three-wheelers", 0, 10, 0)
        cars = st.number_input("Cars/vans", 0, 10, 0)
        livestock = st.radio("Owns livestock/poultry", ["No", "Yes"], horizontal=True)

        st.subheader("💰 Money and support")
        debt = st.radio("Has any loan/debt", ["No", "Yes"], horizontal=True)
        informal = st.radio("Loan from money lender, pawn or relatives", ["No", "Yes"], horizontal=True)
        bank = st.radio("Has a bank account", ["Yes", "No"], horizontal=True)
        aswesuma = st.radio("Receives Aswesuma", ["No", "Yes"], horizontal=True)

    st.subheader("⚡ Shocks in the last 12 months")
    s1, s2, s3 = st.columns(3)
    shock_prices = s1.checkbox("Higher food prices", value=True)
    shock_job = s1.checkbox("Job or income loss")
    shock_illness = s2.checkbox("Death or illness in family")
    shock_floods = s2.checkbox("Floods")
    shock_drought = s3.checkbox("Drought / severe heat")
    shock_pests = s3.checkbox("Crop pests or diseases")
    other_shocks = st.number_input("Number of other shocks (fuel/electricity prices, taxes, theft, …)", 0, 15, 1)

    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    assets = {"has_fridge": yes_no[fridge], "has_washing_machine": yes_no[washing], "tv_count": tv,
              "smartphone_count": phones, "computer_count": computers, "motorbike_count": motorbikes,
              "three_wheeler_count": three_wheelers, "car_van_count": cars, "owns_livestock": yes_no[livestock]}
    shocks = {"shock_food_prices": int(shock_prices), "shock_job_or_income_loss": int(shock_job),
              "shock_death_or_illness": int(shock_illness), "shock_floods": int(shock_floods),
              "shock_drought": int(shock_drought), "shock_crop_pests": int(shock_pests)}
    row = {"district": district, "sector": sector, "head_gender": head_gender, "head_education": head_education,
           "house_type": house_type, "wall_material": wall, "floor_material": floor, "toilet_type": toilet,
           "drinking_water": water, "household_size": household_size, "children_under_15": children,
           "elderly_60_plus": elderly, "chronically_ill_members": ill, "head_age": head_age,
           "employed_members": employed, "daily_wage_workers": daily_wage, "salaried_workers": salaried,
           "bedrooms": bedrooms, "has_grid_electricity": yes_no[electricity], **assets,
           "asset_types_owned": sum(v > 0 for v in assets.values()), "has_debt": yes_no[debt],
           "has_informal_loan": yes_no[informal], "has_bank_account": yes_no[bank], **shocks,
           "number_of_shocks": sum(shocks.values()) + other_shocks, "receives_aswesuma": yes_no[aswesuma]}
    X = pd.DataFrame([row])[META["features"]]
    prob = MODEL.predict_proba(X)[0, 1]

    if prob < 0.3:
        level, color = "Low", "green"
    elif prob < 0.5:
        level, color = "Medium", "orange"
    else:
        level, color = "High", "red"

    st.divider()
    r1, r2 = st.columns([1, 2])
    r1.metric("Probability of food insecurity", f"{prob:.0%}")
    r1.markdown(f"### Risk level: :{color}[{level}]")
    r1.caption("Sri Lanka average: about 33% of households (BRIGHT survey 2024–25).")

    # Why? Each input's contribution to this prediction (LightGBM SHAP values)
    enc = MODEL.named_steps["prep"].transform(X)
    contrib = MODEL.named_steps["model"].booster_.predict(enc, pred_contrib=True)[0, :-1]
    effects = pd.Series(contrib, index=META["features"])
    top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(6)
    with r2:
        st.markdown("**Main factors for this household**")
        for name, value in top.items():
            arrow = "🔺 raises risk" if value > 0 else "🔻 lowers risk"
            st.write(f"- {name.replace('_', ' ').capitalize()} = `{row[name]}` → {arrow}")

with st.expander("About the model and data"):
    res = META["test_results"]
    st.markdown(f"""
- **Label:** FAO Food Insecurity Experience Scale (8 questions); score ≥ 4 = moderate or severe food insecurity.
- **Model:** LightGBM, tuned with 5-fold grid search. Test ROC-AUC **{res['LightGBM']['roc_auc']:.3f}**
  (Logistic Regression {res['Logistic Regression']['roc_auc']:.3f}, Decision Tree {res['Decision Tree']['roc_auc']:.3f}).
- **Data:** BRIGHT Integrated Household Survey of Sri Lanka 2024–2025, IFPRI (CC BY 4.0),
  [doi:10.7910/DVN/FH0DSN](https://doi.org/10.7910/DVN/FH0DSN).
- This is a screening aid for prioritising visits, not a final eligibility decision.
""")
