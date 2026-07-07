"""
Model Training & Comparison

Compares Logistic Regression, Random Forest, and XGBoost on the 8
engineered verification features to predict counterfeit probability, then
persists the best model.

Why these three (of the full Phase-12 list)?
  - Logistic Regression: interpretable linear baseline; coefficients are
    directly readable as feature weights -- good sanity check against our
    hand-set rule-based weights.
  - Random Forest: robust to feature scale differences and captures
    non-linear interactions (e.g. "batch invalid AND barcode invalid" is a
    much stronger counterfeit signal than either alone) with minimal tuning.
  - XGBoost: gradient-boosted trees typically win on small-to-medium
    tabular datasets like this one; also exposes clean SHAP support for
    the explainability layer.

  (SVM/KNN/Naive Bayes/plain NN are discussed in docs/THEORY.md as to why
  they are poorer fits here: SVM/KNN scale poorly and need careful feature
  scaling for marginal gain on 8 features; Naive Bayes' independence
  assumption is violated since our features are correlated by construction
  (a good counterfeit that fakes text well often also fakes color); a full
  neural net is overkill / harder to explain for a tabular, 8-feature,
  4000-row problem.)
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

FEATURES = [
    "text_match_score", "batch_validity", "expiry_validity",
    "manufacturer_trust", "image_quality_score", "packaging_similarity",
    "logo_seal_integrity", "barcode_qr_validity",
]


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1": round(f1_score(y_test, preds), 4),
        "roc_auc": round(roc_auc_score(y_test, probs), 4),
    }


def main():
    df = pd.read_csv("data/synthetic_training_data.csv")
    X = df[FEATURES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced", random_state=42
        ),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.08,
            eval_metric="logloss", random_state=42,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        ),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        fitted[name] = model
        print(f"{name:22s} -> {results[name]}")

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best_model = fitted[best_name]
    print(f"\nBest model by ROC-AUC: {best_name}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/counterfeit_classifier.pkl")
    joblib.dump(FEATURES, "models/feature_names.pkl")

    with open("models/model_comparison.json", "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    print("\nSaved best model -> models/counterfeit_classifier.pkl")


if __name__ == "__main__":
    main()
