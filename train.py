"""Compare churn classifiers and audit recall across service areas."""

# AI-assisted (ChatGPT): dependencies and approved feature list.
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import clean_customers, load_raw

NUMERIC = [
    "tenure_months", "monthly_fee", "avg_speed_mbps",
    "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# AI-assisted (ChatGPT): stratified holdout and fold-specific preprocessing.
def split_data(df, features=FEATURES):
    return train_test_split(
        df[features], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=42
    )


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    numbers = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numbers, numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("preprocess", preprocessing), ("model", model)])


# AI-assisted (ChatGPT): positive-class scores and fixed matrix order.
def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, pos_label=1, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, pos_label=1, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, pos_label=1, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (ChatGPT): compare groups in prediction order, independent of row labels.
def group_report(y_true, y_pred, groups):
    rows = pd.DataFrame({
        "actual": list(y_true), "predicted": list(y_pred), "group": list(groups)
    })
    rows["caught"] = (rows.actual == 1) & (rows.predicted == 1)
    grouped = rows.groupby("group", sort=True)
    actual = grouped.actual.sum()
    return pd.DataFrame({
        "customers": grouped.size(),
        "actual_churn_pct": (grouped.actual.mean() * 100).round(1),
        "predicted_churn_pct": (grouped.predicted.mean() * 100).round(1),
        "recall": grouped.caught.sum().div(actual.where(actual > 0)).fillna(0.0).round(3),
    })


# AI-assisted (ChatGPT): isolate the retrospective billing field on the same rows.
def _leakage_experiment(df, y_train, y_test):
    categories = CATEGORICAL + ["final_bill_raised"]
    features = NUMERIC + categories
    pipe = build_pipeline(LogisticRegression(max_iter=1000), categorical=categories)
    pipe.fit(df.loc[y_train.index, features], y_train)
    return evaluate(pipe, df.loc[y_test.index, features], y_test)


# AI-assisted (ChatGPT): train, cross-validate, audit and export results.
def main():
    df = clean_customers(load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Training: {len(X_train)} | Test: {len(X_test)} | Test churners: {y_test.sum()}")
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        fitted[name] = build_pipeline(model).fit(X_train, y_train)
        results[name] = evaluate(fitted[name], X_test, y_test)
        print(name, results[name])

    balanced = fitted["logistic_balanced"]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(balanced, X_train, y_train, scoring="f1", cv=folds)
    print(f"Balanced logistic training CV F1: {scores.mean():.3f} ± {scores.std():.3f}")

    results["leakage"] = _leakage_experiment(df, y_train, y_test)
    print("leakage", results["leakage"])
    print("Invalid for forecasting: the final bill reveals a departure after the call decision.")
    groups = df.loc[X_test.index, "area_type"]
    print("Balanced logistic test results by area type")
    print(group_report(y_test, balanced.predict(X_test), groups).to_string())

    out = Path("out")
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
