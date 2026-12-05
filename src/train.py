"""Train and compare models that predict household food insecurity.

  Baselines : Logistic Regression, Decision Tree (simple models)
  Main model: LightGBM (gradient-boosted trees, an ensemble)

Each model is tuned with a small grid search (5-fold cross-validation on the training set),
then evaluated once on a held-out test set (20%).

Run: python src/train.py
Outputs: models/food_insecurity_model.joblib, models/metrics.json, reports/figures/*.png
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sl_household_food_insecurity.csv"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
SEED = 42

TARGET = "food_insecure"
CATEGORICAL = ["district", "sector", "head_gender", "head_education", "house_type", "wall_material",
               "floor_material", "toilet_type", "drinking_water"]
NUMERIC = ["household_size", "children_under_15", "elderly_60_plus", "chronically_ill_members", "head_age",
           "employed_members", "daily_wage_workers", "salaried_workers", "bedrooms", "has_grid_electricity",
           "has_fridge", "has_washing_machine", "tv_count", "smartphone_count", "computer_count", "motorbike_count",
           "three_wheeler_count", "car_van_count", "owns_livestock", "asset_types_owned", "has_debt",
           "has_informal_loan", "has_bank_account", "shock_food_prices", "shock_job_or_income_loss",
           "shock_death_or_illness", "shock_floods", "shock_drought", "shock_crop_pests", "number_of_shocks",
           "receives_aswesuma"]
FEATURES = CATEGORICAL + NUMERIC


# ---------------------------------------------------------------- models
def logistic_regression():
    prep = ColumnTransformer([
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC)])
    model = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000))])
    grid = {"model__C": [0.01, 0.1, 1.0]}
    return model, grid


def decision_tree():
    prep = ColumnTransformer([
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("num", SimpleImputer(strategy="median"), NUMERIC)])
    model = Pipeline([("prep", prep), ("model", DecisionTreeClassifier(random_state=SEED))])
    grid = {"model__max_depth": [4, 6, 8], "model__min_samples_leaf": [20, 50]}
    return model, grid


def lightgbm():
    # LightGBM handles categories and missing values itself, so we only turn text categories into numbers.
    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERIC)])
    clf = lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=SEED, verbose=-1)
    model = Pipeline([("prep", prep), ("model", clf)])
    grid = {"model__num_leaves": [7, 15, 31],
            "model__learning_rate": [0.02, 0.05],
            "model__n_estimators": [300, 600],
            "model__min_child_samples": [20, 60]}
    return model, grid


# ---------------------------------------------------------------- evaluation
def evaluate(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {"roc_auc": roc_auc_score(y_true, prob), "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred), "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred)}


def save_figures(results, y_test, probs, best_model, X_test):
    FIGURES.mkdir(parents=True, exist_ok=True)
    colors = {"Logistic Regression": "#00b894", "Decision Tree": "#f2a600", "LightGBM": "#257de0"}

    # 1. ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, prob in probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, color=colors[name], lw=2, label=f"{name} (AUC {results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#9c9c9c", label="Random guess")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves on the test set")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_curves.png", dpi=150)

    # 2. Metric comparison
    metrics = ["roc_auc", "accuracy", "precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(metrics))
    for i, name in enumerate(results):
        ax.bar(x + (i - 1) * 0.27, [results[name][m] for m in metrics], width=0.25, color=colors[name], label=name)
    ax.set_xticks(x, ["ROC-AUC", "Accuracy", "Precision", "Recall", "F1"])
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on the test set")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=150)

    # 3. Confusion matrix of the final model
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_test, (probs["LightGBM"] >= 0.5).astype(int), ax=ax, cmap="Blues",
                                            display_labels=["Food secure", "Food insecure"], colorbar=False)
    ax.set_title("LightGBM confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png", dpi=150)

    # 4. What drives the prediction: mean absolute SHAP value per input
    X_enc = best_model.named_steps["prep"].transform(X_test)
    contrib = best_model.named_steps["model"].booster_.predict(X_enc, pred_contrib=True)[:, :-1]
    importance = pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(importance.index.str.replace("_", " "), importance.values, color=colors["LightGBM"])
    ax.set(xlabel="Mean |SHAP value|", title="Top 15 inputs driving the LightGBM prediction")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_importance.png", dpi=150)
    plt.close("all")
    return importance.sort_values(ascending=False)


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train {len(X_train):,} households, test {len(X_test):,}; food insecure {y.mean():.1%}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, probs, tuning, fitted = {}, {}, {}, {}
    for name, build in [("Logistic Regression", logistic_regression), ("Decision Tree", decision_tree),
                        ("LightGBM", lightgbm)]:
        model, grid = build()
        # tell LightGBM which (encoded) columns are categories: the first len(CATEGORICAL) columns
        fit_params = {"model__categorical_feature": list(range(len(CATEGORICAL)))} if name == "LightGBM" else {}
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(X_train, y_train, **fit_params)
        prob = search.best_estimator_.predict_proba(X_test)[:, 1]
        results[name], probs[name], fitted[name] = evaluate(y_test, prob), prob, search.best_estimator_
        tuning[name] = {"best_params": search.best_params_, "cv_roc_auc": search.best_score_}
        print(f"{name:20s} CV AUC {search.best_score_:.3f} | test AUC {results[name]['roc_auc']:.3f} "
              f"F1 {results[name]['f1']:.3f} | best {search.best_params_}")

    importance = save_figures(results, y_test, probs, fitted["LightGBM"], X_test)

    MODELS.mkdir(exist_ok=True)
    joblib.dump(fitted["LightGBM"], MODELS / "food_insecurity_model.joblib")
    meta = {"target": TARGET, "features": FEATURES, "categorical": CATEGORICAL, "numeric": NUMERIC,
            "train_size": len(X_train), "test_size": len(X_test), "test_results": results, "tuning": tuning,
            "top_features": importance.round(4).to_dict(),
            "category_values": {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL}}
    (MODELS / "metrics.json").write_text(json.dumps(meta, indent=2))
    print("Saved model, metrics and figures.")


if __name__ == "__main__":
    main()
