"""Task 3 checks using the official tickets and controlled model outputs."""

# AI-assisted (ChatGPT): official input and evaluation fixtures.
import hashlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import tickets


@pytest.fixture(scope="module")
def data():
    return pd.read_csv("data/tickets.csv")


@pytest.fixture(scope="module")
def evaluation(data):
    return tickets.train_and_evaluate(data)


# AI-assisted (ChatGPT): verify the original attachment and label counts.
def test_official_csv(data):
    digest = hashlib.sha256(Path("data/tickets.csv").read_bytes()).hexdigest()
    assert digest == "acda46c0cff5ebf3b1696d6116d2a890f3de5f82752e4be5af0e8e68ade983c5"
    assert data.columns.tolist() == ["ticket_id", "text", "category"]
    assert data.category.value_counts().to_dict() == {
        "billing": 68, "installation": 46, "no_connection": 66, "slow_speed": 60
    }


# AI-assisted (ChatGPT): normalisation and pipeline contract.
@pytest.mark.parametrize("text, expected", [
    (" NET not working!!! Since 9AM... ", "net not working since 9am"),
    ("Bill: Rs.1,250??", "bill rs 1 250"),
    (" NO   internet\tNOT-working ", "no internet not working"),
    ("", ""), ("இணையம் வேலை செய்யவில்லை", ""), ("!!!", ""),
])
def test_clean(text, expected):
    assert tickets.clean_text(text) == expected


# AI-assisted (ChatGPT): check the exact pipeline settings.
def test_pipeline():
    model = tickets.build_text_model()
    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["tfidf", "nb"]
    vec, nb = model.steps[0][1], model.steps[1][1]
    assert isinstance(vec, TfidfVectorizer)
    assert vec.preprocessor is tickets.clean_text
    assert vec.ngram_range == (1, 2) and vec.stop_words is None
    assert isinstance(nb, MultinomialNB) and nb.alpha == 0.1


# AI-assisted (ChatGPT): compare held-out rows and training-only vocabulary.
def test_split_and_metrics(data, evaluation):
    model, metrics, x, y = evaluation
    train, test, _, labels = train_test_split(
        data.text, data.category, test_size=0.25, stratify=data.category, random_state=42
    )
    assert (len(train), len(x)) == (180, 60)
    assert x.equals(test) and y.equals(labels)
    vec = model.named_steps["tfidf"]
    analyze = vec.build_analyzer()
    assert set(vec.vocabulary_) == {term for text in train for term in analyze(text)}
    assert model.named_steps["nb"].class_count_.sum() == 180
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}


# AI-assisted (ChatGPT): verify observed rankings and deliberate score ties.
def test_top_words(evaluation):
    model = evaluation[0]
    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]
    assert tickets.top_words(model, "billing") == ["bill", "for", "but", "payment", "month"]


def test_tie_order():
    model = SimpleNamespace(named_steps={
        "nb": SimpleNamespace(classes_=["billing"], feature_log_prob_=[[-2, -1, -2]]),
        "tfidf": SimpleNamespace(get_feature_names_out=lambda: ["month", "for", "bill"]),
    })
    assert tickets.top_words(model, "billing") == ["for", "bill", "month"]


# AI-assisted (ChatGPT): boundary cases that display the same rounded confidence.
@pytest.mark.parametrize("score, expected", [(0.499, "needs_human"), (0.5, "billing")])
def test_confidence_boundary(score, expected):
    model = SimpleNamespace(classes_=tickets.CATEGORIES,
                            predict_proba=lambda _: [[score, 0.2, 0.2, 0.6 - score]])
    assert tickets.predict_ticket(model, "hello") == (expected, 0.5)
    assert tickets.predict_ticket(model, "hello", 0.6)[0] == "needs_human"


# AI-assisted (ChatGPT): full-data predictions and exact CLI formatting.
@pytest.mark.parametrize("text, expected", [
    ("net not working since morning", "no_connection (1.00)"),
    ("bill amount double this month", "billing (1.00)"),
    ("speed only 5 mbps in the night", "slow_speed (0.99)"),
    ("new connection for my shop in Melur", "installation (0.99)"),
    ("hello", "needs_human (0.36) - send to a support agent"),
    ("இணையம் வேலை செய்யவில்லை", "needs_human (0.28) - send to a support agent"),
])
def test_predictions(text, expected, capsys):
    assert tickets.main([text]) == 0
    assert capsys.readouterr().out == expected + "\n"


# AI-assisted (ChatGPT): subprocess exit status and evaluation output.
def test_usage():
    result = subprocess.run([sys.executable, "tickets.py"], capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == 'Usage: python tickets.py "<ticket text>"\n'


def test_evaluation_cli(capsys):
    assert tickets.main(["--evaluate"]) == 0
    output = capsys.readouterr().out
    assert "Accuracy: 0.967" in output and "Macro F1: 0.963" in output
    assert "Confusion matrix" in output
    for category in tickets.CATEGORIES:
        assert f"{category}: " in output
