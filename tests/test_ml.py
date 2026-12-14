import pandas as pd
import pytest
import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

# AI-assisted (ChatGPT): normalize case and whitespace before label lookup.
def test_labels_normalize():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


@pytest.mark.parametrize("label", ["maybe", " "])
def test_labels_invalid(label):
    with pytest.raises(KeyError):
        ml_utils.encode_labels([label])

# AI-assisted (ChatGPT): fit the scaler on stratified training rows only.
def test_scale_train_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    a, b, c, d, scaler = ml_utils.split_and_scale(X, [0] * 28 + [1] * 12)
    assert (len(a), len(b), sum(c), sum(d)) == (30, 10, 9, 3)
    assert a.mean(axis=0).round(6).tolist() == [0, 0]
    assert scaler.n_samples_seen_ == 30


def test_scale_custom_split():
    X = [[i] for i in range(20)]
    y = [0, 1] * 10
    train_x, test_x, _, labels, scaler = ml_utils.split_and_scale(X, y, 0.2, 7)
    assert len(train_x) == 16 and sum(labels) == 2
    assert scaler.n_samples_seen_ == 16
    assert len(test_x) == 4

# AI-assisted (ChatGPT): include probabilities equal to the threshold.
def test_threshold_default():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]


def test_threshold_custom():
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]

# AI-assisted (ChatGPT): distinguish false positives from false negatives.
def test_counts_example():
    actual = [1, 0, 1, 1, 0, 0, 1, 0]
    predicted = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(actual, predicted) == (3, 1, 2, 2)


@pytest.mark.parametrize("actual, predicted, expected", [
    (0, 1, (0, 1, 0, 0)),
    (1, 0, (0, 0, 1, 0)),
])
def test_counts_errors(actual, predicted, expected):
    assert ml_utils.confusion_counts([actual], [predicted]) == expected

# AI-assisted (ChatGPT): guard precision and recall denominators independently.
def test_precision_example():
    actual = [1, 0, 1, 1, 0, 0, 1, 0]
    predicted = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(actual, predicted) == (0.667, 0.5)


@pytest.mark.parametrize("actual, predicted", [
    ([1, 1, 0], [0, 0, 0]),
    ([0, 0], [1, 0]),
    ([0], [0]),
])
def test_precision_zero_denominators(actual, predicted):
    assert ml_utils.precision_recall(actual, predicted) == (0.0, 0.0)

# AI-assisted (ChatGPT): calculate F1 with the harmonic mean.
@pytest.mark.parametrize("precision, recall, expected", [
    (1.0, 0.5, 0.667),
    (0.667, 0.5, 0.572),
    (0, 0, 0.0),
    (0, 1, 0.0),
])
def test_f1_harmonic_mean(precision, recall, expected):
    assert ml_utils.f1(precision, recall) == expected
