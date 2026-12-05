"""Streamlit app: estimate a Sri Lankan household's risk of food insecurity.

Run locally: streamlit run app.py
"""
import base64
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL = joblib.load(ROOT / "models" / "food_insecurity_model.joblib")
META = json.loads((ROOT / "models" / "metrics.json").read_text())
OPTIONS = META["category_values"]
NATIONAL_RATE = 0.33   # survey-weighted share of food-insecure households (BRIGHT 2024-25)

st.set_page_config(page_title="Food Insecurity Risk – Sri Lanka", page_icon="🍚", layout="wide")

# ---------------------------------------------------------------- style
background = base64.b64encode((ROOT / "assets" / "background.svg").read_bytes()).decode()
st.html(f"""
<style>
  [data-testid="stApp"] {{
      background: #f5f8f4 url("data:image/svg+xml;base64,{background}") center / cover fixed no-repeat;
  }}
  [data-testid="stHeader"] {{ background: transparent; }}
  .block-container {{ padding-top: 2rem; max-width: 1200px; }}
  h3 {{ font-size: 1.05rem !important; color: #1f7a5c; margin-bottom: .2rem; }}
  [data-testid="stVerticalBlockBorderWrapper"] {{
      background: rgba(255,255,255,.92); border-radius: 14px !important;
      border: 1px solid #e3ece6 !important; box-shadow: 0 4px 18px rgba(31,122,92,.06);
  }}
  .hero {{ display:flex; align-items:center; gap:24px; background:linear-gradient(120deg,#1f7a5c,#2f9b76);
          border-radius:18px; padding:26px 30px; color:white; box-shadow:0 8px 26px rgba(31,122,92,.25); }}
  .hero h1 {{ font-size:2rem; margin:0 0 6px 0; color:white; line-height:1.15; }}
  .hero p {{ margin:0 0 14px 0; opacity:.92; font-size:1rem; }}
  .chips span {{ display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.3);
                border-radius:999px; padding:4px 12px; margin:0 6px 6px 0; font-size:.85rem; }}
  .hero-art {{ flex:0 0 330px; background:#ffffff; border-radius:14px; padding:8px; }}
  .result {{ text-align:center; padding:6px 0 2px 0; }}
  .result .pct {{ font-size:3.2rem; font-weight:700; line-height:1; }}
  .pill {{ display:inline-block; padding:5px 16px; border-radius:999px; color:white; font-weight:600; margin-top:8px; }}
  .bar {{ position:relative; height:12px; border-radius:6px; margin:18px 4px 6px 4px;
          background:linear-gradient(90deg,#3aa56f 0%,#f2b544 50%,#d9534f 100%); }}
  .bar .dot {{ position:absolute; top:-5px; width:22px; height:22px; border-radius:50%; background:white;
               border:4px solid #1d2b25; transform:translateX(-50%); }}
  .bar .avg {{ position:absolute; top:-8px; height:28px; border-left:2px dashed #1d2b25; }}
  .scale {{ display:flex; justify-content:space-between; font-size:.75rem; color:#5b6b63; margin:0 4px; }}
  .factor {{ display:flex; justify-content:space-between; align-items:center; padding:8px 12px; margin:6px 0;
             border-radius:10px; background:#f7faf8; border:1px solid #e3ece6; }}
  .tag {{ font-size:.78rem; font-weight:600; padding:3px 10px; border-radius:999px; }}
  .up {{ background:#fde8e6; color:#b43b33; }}  .down {{ background:#e2f4ea; color:#1f7a5c; }}
  .footer {{ text-align:center; color:#5b6b63; font-size:.8rem; padding:18px 0 6px 0; }}
  @media (max-width: 900px) {{ .hero-art {{ display:none; }} }}
</style>
""")

# ---------------------------------------------------------------- header
hero_art = base64.b64encode((ROOT / "assets" / "hero.svg").read_bytes()).decode()
auc = META["test_results"]["LightGBM"]["roc_auc"]
st.html(f"""
<div class="hero">
  <div style="flex:1">
    <h1>Household Food Insecurity Risk</h1>
    <p>Estimate how likely a Sri Lankan household is to be <b>moderately or severely food insecure</b>,
       from details a field officer can observe or ask in a few minutes.</p>
    <div class="chips"><span>🏠 6,808 households</span><span>📍 All 25 districts</span>
      <span>📊 BRIGHT survey 2024–25</span><span>🤖 LightGBM · ROC-AUC {auc:.2f}</span></div>
  </div>
  <div class="hero-art"><img src="data:image/svg+xml;base64,{hero_art}" style="width:100%;display:block" alt="Village home and rice bowl"></div>
</div>
""")
st.write("")

# ---------------------------------------------------------------- form
yes_no = {"No": 0, "Yes": 1}
with st.form("household", border=False):
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1, st.container(border=True):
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

    with c2, st.container(border=True):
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

    with c3, st.container(border=True):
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
        st.write("")
        submitted = st.form_submit_button("Estimate risk", type="primary", use_container_width=True)

# ---------------------------------------------------------------- prediction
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
        level, color = "Low risk", "#3aa56f"
    elif prob < 0.5:
        level, color = "Medium risk", "#e0a030"
    else:
        level, color = "High risk", "#d9534f"

    # Why? Each input's contribution to this prediction (LightGBM SHAP values)
    enc = MODEL.named_steps["prep"].transform(X)
    contrib = MODEL.named_steps["model"].booster_.predict(enc, pred_contrib=True)[0, :-1]
    effects = pd.Series(contrib, index=META["features"])
    top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(6)

    st.write("")
    r1, r2 = st.columns([1, 1.4], gap="medium")
    with r1, st.container(border=True):
        st.html(f"""
        <div class="result">
          <div style="color:#5b6b63;font-size:.9rem">Probability of food insecurity</div>
          <div class="pct" style="color:{color}">{prob:.0%}</div>
          <div class="pill" style="background:{color}">{level}</div>
          <div class="bar"><div class="avg" style="left:{NATIONAL_RATE * 100:.0f}%"></div>
               <div class="dot" style="left:{prob * 100:.1f}%"></div></div>
          <div class="scale"><span>0%</span><span>¦ Sri Lanka average {NATIONAL_RATE:.0%}</span><span>100%</span></div>
        </div>""")
    with r2, st.container(border=True):
        st.subheader("🔎 Main factors for this household")
        items = ""
        for name, value in top.items():
            label = name.replace("_", " ").capitalize()
            tag = '<span class="tag up">▲ raises risk</span>' if value > 0 else '<span class="tag down">▼ lowers risk</span>'
            items += f'<div class="factor"><span>{label}: <b>{row[name]}</b></span>{tag}</div>'
        st.html(items)

st.write("")
with st.expander("ℹ️ About the model and data"):
    res = META["test_results"]
    st.markdown(f"""
- **Label:** FAO Food Insecurity Experience Scale (8 questions); score ≥ 4 = moderate or severe food insecurity.
- **Model:** LightGBM using 26 inputs, tuned with 5-fold grid search. Test ROC-AUC **{res['LightGBM']['roc_auc']:.3f}**
  (Logistic Regression {res['Logistic Regression']['roc_auc']:.3f}, Decision Tree {res['Decision Tree']['roc_auc']:.3f}).
- **Data:** BRIGHT Integrated Household Survey of Sri Lanka 2024–2025, IFPRI (CC BY 4.0),
  [doi:10.7910/DVN/FH0DSN](https://doi.org/10.7910/DVN/FH0DSN). Prepared dataset:
  [Hugging Face](https://huggingface.co/datasets/tharushaudana/sl-household-food-insecurity).
- This is a screening aid for prioritising visits, not a final eligibility decision.
""")
st.html('<div class="footer">Data provided by the International Food Policy Research Institute (IFPRI). '
        'IFPRI bears no responsibility for the analyses or interpretations presented here. · CM3720 Machine Learning</div>')
