"""Regression checks for the churn experiments."""

# AI-assisted (ChatGPT): official data fixture and split checks.
import json
import shutil

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import prep
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_split(customers):
    x, test, y, labels = train.split_data(customers)
    assert (len(x), len(test), y.sum(), labels.sum()) == (450, 150, 118, 40)
    assert x.index.equals(y.index) and test.index.equals(labels.index)
    assert x.index.intersection(test.index).empty
    assert train.split_data(customers)[1].equals(test)


def test_features(customers):
    assert train.FEATURES == [
        "tenure_months", "monthly_fee", "avg_speed_mbps", "outages_last_3m",
        "support_calls_last_3m", "late_payments_last_6m", "plan", "payment_mode",
    ]
    assert train.split_data(customers)[0].columns.tolist() == train.FEATURES
    assert train.split_data(customers, ["plan"])[0].columns.tolist() == ["plan"]


# AI-assisted (ChatGPT): ensure outliers and new categories cannot affect training.
def test_preprocessing():
    pipe = train.build_pipeline(train.DummyClassifier(), ["fee"], ["plan"])
    assert isinstance(pipe, Pipeline)
    transform = pipe.named_steps["preprocess"]
    assert isinstance(transform, ColumnTransformer)
    assert not hasattr(transform, "transformers_")
    x = pd.DataFrame({"fee": [1, 3, None, 11], "plan": ["A"] * 4})
    pipe.fit(x, [0, 0, 1, 0])
    test = pd.DataFrame({"fee": [9999], "plan": ["unseen"]})
    assert pipe.predict(test).tolist() == [0]
    numbers = transform.named_transformers_["numeric"].named_steps
    assert numbers["imputer"].statistics_.tolist() == [3]
    assert numbers["scaler"].mean_.tolist() == [4.5]
    assert transform.named_transformers_["categorical"].categories_[0].tolist() == ["A"]


# AI-assisted (ChatGPT): independent metric and zero denominator checks.
def test_evaluate():
    model = train.DummyClassifier(strategy="constant", constant=1).fit([[0], [1]], [0, 1])
    assert train.evaluate(model, [[1], [2], [3]], [1, 0, 0]) == {
        "accuracy": 0.333, "precision": 0.333, "recall": 1.0,
        "f1": 0.5, "confusion": [[0, 2], [0, 1]],
    }


def test_no_positives():
    model = train.DummyClassifier(strategy="most_frequent").fit([[1]], [0])
    metrics = train.evaluate(model, [[1]], [0])
    assert metrics["confusion"] == [[1, 0], [0, 0]]
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0


# AI-assisted (ChatGPT): sorted groups, zero churn and nonconsecutive indices.
def test_group_report():
    actual = pd.Series([1, 0, 0, 1, 1], index=[8, 9, 2, 6, 1])
    report = train.group_report(actual, [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert report.index.tolist() == ["A", "B"]
    assert report.columns.tolist() == [
        "customers", "actual_churn_pct", "predicted_churn_pct", "recall"
    ]
    assert report.loc["A"].tolist() == [2, 0.0, 50.0, 0.0]
    assert report.loc["B"].tolist() == [3, 100.0, 66.7, 0.667]


# AI-assisted (ChatGPT): run real models and verify exported results against the PDF.
def test_experiments(tmp_path, monkeypatch, capsys, customers):
    (tmp_path / "data").mkdir()
    shutil.copyfile("data/customers.csv", tmp_path / "data/customers.csv")
    monkeypatch.chdir(tmp_path)
    original_cv = train.cross_val_score

    def check_cv(pipe, x, y, scoring, cv):
        assert x.equals(train.split_data(customers)[0])
        assert y.equals(train.split_data(customers)[2])
        assert isinstance(pipe, Pipeline) and scoring == "f1"
        assert (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, 42)
        return original_cv(pipe, x, y, scoring=scoring, cv=cv)

    monkeypatch.setattr(train, "cross_val_score", check_cv)
    train.main()
    output = " ".join(capsys.readouterr().out.split())
    assert "0.527 ± 0.055" in output
    assert "Rural 68 26.5 36.8 0.500" in output
    assert "Urban 82 26.8 37.8 0.682" in output
    results = json.loads((tmp_path / "out/metrics.json").read_text())
    expected = {
        "baseline": ([0.733, 0, 0, 0], [[110, 0], [40, 0]]),
        "logistic": ([0.800, 0.750, 0.375, 0.500], [[105, 5], [25, 15]]),
        "logistic_balanced": ([0.680, 0.429, 0.600, 0.500], [[78, 32], [16, 24]]),
        "tree": ([0.747, 0.571, 0.200, 0.296], [[104, 6], [32, 8]]),
        "leakage": ([0.993, 1.000, 0.975, 0.987], [[110, 0], [1, 39]]),
    }
    assert results.keys() == expected.keys()
    for name, (scores, matrix) in expected.items():
        values = [results[name][k] for k in ("accuracy", "precision", "recall", "f1")]
        assert values == pytest.approx(scores, abs=0.01)
        assert results[name]["confusion"] == matrix
    assert "final_bill_raised" not in train.FEATURES
