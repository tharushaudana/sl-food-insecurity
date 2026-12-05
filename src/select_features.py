"""Feature selection: which household details actually help the model?

Method (training data only, so the test set stays untouched):
  1. 5-fold cross-validation on the training set with LightGBM on all candidate features.
  2. Permutation importance on each validation fold: shuffle one feature and measure how much ROC-AUC drops.
  3. Keep features whose average drop is above 0.0005 AUC; compare CV AUC of the full and reduced sets.

Run: python src/select_features.py
Outputs: reports/feature_selection.csv, reports/figures/feature_selection.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

import train as t

THRESHOLD = 0.0005
# all 40 household features in the dataset (the starting point)
CANDIDATES_CAT = ["district", "sector", "head_gender", "head_education", "house_type", "wall_material",
                  "floor_material", "toilet_type", "drinking_water"]
CANDIDATES_NUM = ["household_size", "children_under_15", "elderly_60_plus", "chronically_ill_members", "head_age",
                  "employed_members", "daily_wage_workers", "salaried_workers", "bedrooms", "has_grid_electricity",
                  "has_fridge", "has_washing_machine", "tv_count", "smartphone_count", "computer_count",
                  "motorbike_count", "three_wheeler_count", "car_van_count", "owns_livestock", "asset_types_owned",
                  "has_debt", "has_informal_loan", "has_bank_account", "shock_food_prices",
                  "shock_job_or_income_loss", "shock_death_or_illness", "shock_floods", "shock_drought",
                  "shock_crop_pests", "number_of_shocks", "receives_aswesuma"]
PARAMS = {"model__learning_rate": 0.02, "model__min_child_samples": 60, "model__n_estimators": 600,
          "model__num_leaves": 7}


def lgb_model(cats, nums):
    t.CATEGORICAL, t.NUMERIC = cats, nums          # the pipeline builder reads these lists
    model, _ = t.lightgbm()
    return model.set_params(**PARAMS)


def cv_run(X, y, cats, nums, with_importance=False):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=t.SEED)
    oof, importances = np.zeros(len(X)), []
    for tr, va in cv.split(X, y):
        model = lgb_model(cats, nums).fit(X.iloc[tr][cats + nums], y.iloc[tr],
                                          model__categorical_feature=list(range(len(cats))))
        oof[va] = model.predict_proba(X.iloc[va][cats + nums])[:, 1]
        if with_importance:
            r = permutation_importance(model, X.iloc[va][cats + nums], y.iloc[va], scoring="roc_auc",
                                       n_repeats=10, random_state=0)
            importances.append(r.importances_mean)
    imp = pd.Series(np.mean(importances, axis=0), index=cats + nums) if with_importance else None
    return roc_auc_score(y, oof), imp


def main():
    df = pd.read_csv(t.DATA)
    X, y = df, df[t.TARGET]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=t.SEED)

    auc_all, imp = cv_run(X_train, y_train, CANDIDATES_CAT, CANDIDATES_NUM, with_importance=True)
    imp = imp.sort_values(ascending=False)
    keep = imp[imp > THRESHOLD].index
    cats = [c for c in CANDIDATES_CAT if c in keep]
    nums = [c for c in CANDIDATES_NUM if c in keep]
    auc_kept, _ = cv_run(X_train, y_train, cats, nums)

    print(f"All {len(imp)} candidate features: CV ROC-AUC {auc_all:.4f}")
    print(f"Kept {len(keep)} features (drop > {THRESHOLD}): CV ROC-AUC {auc_kept:.4f}")
    print("Kept categorical:", cats)
    print("Kept numeric:", nums)
    print("Dropped:", ", ".join(imp[imp <= THRESHOLD].index))

    pd.DataFrame({"auc_drop": imp, "kept": imp > THRESHOLD}).to_csv(t.ROOT / "reports" / "feature_selection.csv")
    fig, ax = plt.subplots(figsize=(7, 9))
    colors = ["#257de0" if v > THRESHOLD else "#c2c2c2" for v in imp.values[::-1]]
    ax.barh(imp.index[::-1].str.replace("_", " "), imp.values[::-1], color=colors)
    ax.axvline(THRESHOLD, color="#666666", ls="--", lw=1)
    ax.set(xlabel="Drop in ROC-AUC when the feature is shuffled (CV on training set)",
           title=f"Feature selection: {len(keep)} kept (blue), {len(imp) - len(keep)} dropped (grey)")
    fig.tight_layout()
    fig.savefig(t.FIGURES / "feature_selection.png", dpi=150)


if __name__ == "__main__":
    main()
