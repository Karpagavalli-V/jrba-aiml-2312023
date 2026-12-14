"""Classify Malligai Fibernet tickets or evaluate the classifier on held-out tickets."""

# AI-assisted (ChatGPT): Task 3 imports and category order.
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


# AI-assisted (ChatGPT): preserve negation and learn single words and pairs.
def clean_text(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


# AI-assisted (ChatGPT): fit the vocabulary only on training tickets.
def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25,
        stratify=df["category"], random_state=42,
    )
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (ChatGPT): rank terms by class likelihood, then alphabetically.
def top_words(model, category, n=5):
    nb = model.named_steps["nb"]
    scores = nb.feature_log_prob_[list(nb.classes_).index(category)]
    terms = model.named_steps["tfidf"].get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda pair: (-pair[1], pair[0]))
    return [str(term) for term, _ in ranked[:n]]


# AI-assisted (ChatGPT): apply the threshold before rounding for display.
def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]
    best = max(range(len(probabilities)), key=probabilities.__getitem__)
    confidence = float(probabilities[best])
    category = str(model.classes_[best]) if confidence >= min_confidence else "needs_human"
    return category, round(confidence, 2)


# AI-assisted (ChatGPT): display test results separately from live predictions.
def _print_evaluation(df):
    model, metrics, X_test, y_test = train_and_evaluate(df)
    print(f"Test tickets: {len(X_test)}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Macro F1: {metrics['macro_f1']:.3f}")
    matrix = confusion_matrix(y_test, model.predict(X_test), labels=CATEGORIES)
    print("Confusion matrix (actual rows, predicted columns)")
    print(pd.DataFrame(matrix, index=CATEGORIES, columns=CATEGORIES).to_string())
    print("Top five terms")
    for category in CATEGORIES:
        print(f"{category}: {', '.join(top_words(model, category))}")


# AI-assisted (ChatGPT): command-line routing and support-agent fallback.
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args or not " ".join(args).strip():
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    df = pd.read_csv("data/tickets.csv")
    if args == ["--evaluate"]:
        _print_evaluation(df)
    else:
        model = build_text_model().fit(df["text"], df["category"])
        category, probability = predict_ticket(model, " ".join(args))
        suffix = " - send to a support agent" if category == "needs_human" else ""
        print(f"{category} ({probability:.2f}){suffix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
