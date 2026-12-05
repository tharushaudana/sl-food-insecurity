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
         "The model was trained on 6,808 households from the BRIGHT survey (IFPRI, 2024–25) and uses 26 inputs.")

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
        head_age = st.number_input("Head of household's age", 15, 100, 45)
        head_education = st.selectbox("Head's education", ["No schooling", "Below primary", "Primary", "O/L", "A/L",
                                                           "Vocational/Diploma", "Degree or higher"], index=3)
        daily_wage = st.number_input("Members working as daily-wage workers", 0, 15, 0)

    with c2:
        st.subheader("🏠 Housing")
        bedrooms = st.number_input("Bedrooms", 0, 10, 2)
        floor = st.selectbox("Floor material", OPTIONS["floor_material"], index=OPTIONS["floor_material"].index("Cement"))
        toilet = st.selectbox("Toilet", OPTIONS["toilet_type"], index=OPTIONS["toilet_type"].index("Flush (pit/other)"))
        water = st.selectbox("Drinking water", OPTIONS["drinking_water"], index=OPTIONS["drinking_water"].index("Tap water"))

        st.subheader("📺 Assets")
        tv = st.number_input("TVs", 0, 10, 1)
        motorbikes = st.number_input("Motorbikes", 0, 10, 1)
        cars = st.number_input("Cars/vans", 0, 10, 0)
        owned = st.multiselect("Other items the household owns",
                               ["Refrigerator", "Washing machine", "Smartphone", "Computer/laptop", "Three-wheeler",
                                "Livestock/poultry"], default=["Refrigerator", "Smartphone"])

    with c3:
        st.subheader("💰 Money and support")
        debt = st.radio("Has any loan/debt", ["No", "Yes"], horizontal=True)
        informal = st.radio("Loan from money lender, pawn or relatives", ["No", "Yes"], horizontal=True)
        aswesuma = st.radio("Receives Aswesuma", ["No", "Yes"], horizontal=True)

        st.subheader("⚡ Shocks in the last 12 months")
        shock_prices = st.checkbox("Higher food prices", value=True)
        shock_job = st.checkbox("Job or income loss")
        shock_illness = st.checkbox("Death or illness in the family")
        other_shocks = st.number_input("Number of other shocks (fuel/electricity prices, floods, drought, theft, …)",
                                       0, 16, 1)

    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    # asset_types_owned = how many of the 9 asset types the household has (as in the dataset)
    asset_types = (tv > 0) + (motorbikes > 0) + (cars > 0) + len(owned)
    shocks = {"shock_food_prices": int(shock_prices), "shock_job_or_income_loss": int(shock_job),
              "shock_death_or_illness": int(shock_illness)}
    row = {"district": district, "sector": sector, "head_education": head_education, "floor_material": floor,
           "toilet_type": toilet, "drinking_water": water, "household_size": household_size,
           "children_under_15": children, "elderly_60_plus": elderly, "chronically_ill_members": ill,
           "head_age": head_age, "daily_wage_workers": daily_wage, "bedrooms": bedrooms,
           "has_fridge": int("Refrigerator" in owned), "has_washing_machine": int("Washing machine" in owned),
           "tv_count": tv, "motorbike_count": motorbikes, "car_van_count": cars, "asset_types_owned": asset_types,
           "has_debt": yes_no[debt], "has_informal_loan": yes_no[informal], **shocks,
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
