# 🍚 Household Food Insecurity Risk – Sri Lanka

Predict whether a Sri Lankan household is **moderately or severely food insecure** from simple household details:
location, family, work, housing, assets, debt, recent shocks and welfare received.

- **Live app:** _link to be added after deployment_
- **Dataset:** _Kaggle / Hugging Face link to be added_ (see [DATA_CARD.md](DATA_CARD.md))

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

All models were tuned with 5-fold grid search on the training set (80%) and evaluated once on a held-out test set
(20%, 1,362 households).

| Model | Role | Best settings | Test ROC-AUC | Accuracy | F1 |
|---|---|---|---:|---:|---:|
| Decision Tree | baseline | depth 8, min leaf 50 | 0.763 | 0.719 | 0.494 |
| Logistic Regression | baseline | C = 0.1 | 0.806 | 0.747 | 0.575 |
| **LightGBM** | **main model** | 7 leaves, lr 0.02, 600 trees, min child 60 | **0.811** | 0.743 | 0.572 |

**Why LightGBM:**
- It handles mixed categorical and numeric inputs and missing values directly.
- It captures interactions (for example, estate housing combined with daily-wage work).
- It has the best ROC-AUC. Its lead over Logistic Regression is small but consistent across folds.

**Main drivers** (SHAP): number of asset types owned, job or income loss, food-price shock, district, bedrooms,
head's education and daily-wage work.

Charts: `reports/figures/` (ROC curves, model comparison, confusion matrix, feature importance).

## Project structure

```
├── app.py                     Streamlit app
├── src/build_dataset.py       raw BRIGHT survey files → clean dataset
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
