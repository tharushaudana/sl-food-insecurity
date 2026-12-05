# 🍚 Household Food Insecurity Risk – Sri Lanka

Predict whether a Sri Lankan household is **moderately or severely food insecure** from simple household details:
location, family, work, housing, assets, debt, recent shocks and welfare received.

- **Live app:** [sl-food-insecurity.streamlit.app](https://sl-food-insecurity.streamlit.app/)
- **Dataset:** [huggingface.co/datasets/tharushaudana/sl-household-food-insecurity](https://huggingface.co/datasets/tharushaudana/sl-household-food-insecurity) (see [DATA_CARD.md](DATA_CARD.md))

![App screenshot](reports/figures/app_screenshot.png)

## Why this matters

After the 2022–23 economic crisis, about **1 in 3 Sri Lankan households** faced moderate or severe food insecurity
(BRIGHT survey, 2024–25). Welfare programmes such as **Aswesuma** must decide which families to help, but asking
detailed food questions in every home is slow. This model gives field officers a quick risk estimate from details
they can observe, so they can prioritise visits.

## Data

**Source:**
- IFPRI. 2026. *BRIGHT Integrated Household Survey of Sri Lanka, 2024–2025.* Harvard Dataverse,
  [doi:10.7910/DVN/FH0DSN](https://doi.org/10.7910/DVN/FH0DSN)
- CC BY 4.0. *This data was provided by IFPRI. IFPRI bears no responsibility for the analyses or interpretations
  of the data presented here.*

**The dataset:**
- 6,808 households from all 25 districts.
- 40 household features, merged from 14 survey modules into one clean table.
- **Label:** FAO Food Insecurity Experience Scale (8 questions). A score of 4 or more = food insecure (34% of
  households).
- Full details: [DATA_CARD.md](DATA_CARD.md).

## Model and results

**Feature selection:**
- Of the 40 household features in the dataset, the model uses **26**.
- `src/select_features.py` measured each feature's permutation importance with 5-fold cross-validation on the
  training set.
- The 14 dropped features added nothing. Single assets were already counted in `asset_types_owned`, house type
  and wall material repeated the other housing inputs, and rare shocks (floods, drought, crop pests) affected few
  households.
- Dropping them kept the same accuracy (CV ROC-AUC 0.791 with all 40 vs 0.793 with 26) and made the app form
  shorter.

**Tuning and evaluation:**
- All models were tuned with 5-fold grid search on the training set (80%).
- They were evaluated once on a held-out test set (20%, 1,362 households).

| Model | Role | Best settings | Test ROC-AUC | Accuracy | F1 |
|---|---|---|---:|---:|---:|
| Decision Tree | baseline | depth 8, min leaf 50 | 0.768 | 0.720 | 0.523 |
| Logistic Regression | baseline | C = 0.1 | 0.802 | 0.744 | 0.565 |
| **LightGBM** | **main model** | 7 leaves, lr 0.02, 600 trees, min child 60 | **0.810** | 0.747 | **0.575** |

**Why LightGBM:**
- It handles mixed categorical and numeric inputs and missing values directly.
- It captures interactions (for example, estate housing combined with daily-wage work).
- It has the best test ROC-AUC and F1. Its lead over Logistic Regression is small but consistent.

**Main drivers** (SHAP): number of asset types owned, job or income loss, food-price shock, district, bedrooms,
head's education and daily-wage work.

Charts: `reports/figures/` (ROC curves, model comparison, confusion matrix, feature importance).

## Project structure

```
├── app.py                     Streamlit app
├── src/build_dataset.py       raw BRIGHT survey files → clean dataset
├── src/select_features.py     which features help? (permutation importance, training data only)
├── src/train.py               baselines + LightGBM, tuning, evaluation, saves the model
├── data/processed/            the published dataset (CSV)
├── models/                    trained model + metrics.json
├── reports/figures/           evaluation charts
├── DATA_CARD.md               dataset description and limitations
└── requirements.txt
```

## Run it yourself

```bash
pip install -r requirements.txt
streamlit run app.py                 # uses the trained model in models/
```

To rebuild everything from the raw survey:

1. Download the BRIGHT survey from [Harvard Dataverse](https://doi.org/10.7910/DVN/FH0DSN): "Access Dataset" →
   "Download ZIP". This needs a free guestbook form.
2. Unzip it into `data/raw/bright/`, so that `data/raw/bright/Data/` and `data/raw/bright/Documentation/` exist.
3. Run:
   ```bash
   python src/build_dataset.py
   python src/select_features.py   # optional: reproduces the feature choice
   python src/train.py
   ```

## Limitations

- **Screening only:** this is a screening aid, not an eligibility decision.
- **One survey:** it is a single survey (late 2024 – early 2025), and patterns may shift after new shocks.
- **Self-reported label:** the FIES label is self-reported, and the raw-score cut-off approximates FAO's official
  method.

## Credits

- **Data:** International Food Policy Research Institute (IFPRI), BRIGHT project (CGIAR).
- **Libraries:** pandas, scikit-learn, LightGBM, Streamlit, matplotlib.
