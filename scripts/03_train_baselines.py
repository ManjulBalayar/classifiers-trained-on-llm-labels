"""Train human-label baselines on the TF-IDF features.

Each model is fit on the training split. Its one hyperparameter is chosen
by validation macro-F1. The test set is scored only after that choice.
"""

import csv
import json
import sys
from pathlib import Path

from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from text_features import make_vectorizer

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
SUMMARY_PATH = ROOT / "outputs" / "03_baseline_results.json"
PREDICTIONS_PATH = ROOT / "outputs" / "03_test_predictions.csv"
FEATURE_SUMMARY_PATH = ROOT / "outputs" / "02_feature_summary.json"

RANDOM_SEED = 42
# Below this, a model is not beating a weak classifier on 12 intents.
MINIMUM_TEST_ACCURACY = 0.40


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    texts = [row["text"].strip() for row in rows]
    labels = [row["category"].strip() for row in rows]
    return texts, labels


def scores(model, features, labels):
    predicted = model.predict(features)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "predicted": predicted,
    }


def fit_and_score(model, x_train, y_train, x_val, y_val):
    model.fit(x_train, y_train)
    train = scores(model, x_train, y_train)
    val = scores(model, x_val, y_val)
    return train, val


def select(rows):
    """Prefer the higher validation macro-F1, then the smaller parameter."""
    return max(rows, key=lambda row: (row["val_macro_f1"], -row["param_value"]))


def logistic_regression(c_value):
    # saga handles sparse TF-IDF and does not depend on SciPy's L-BFGS options.
    return LogisticRegression(
        C=c_value,
        solver="saga",
        max_iter=5000,
        random_state=RANDOM_SEED,
    )


def linear_svm(c_value):
    return LinearSVC(
        C=c_value,
        dual=True,
        max_iter=5000,
        random_state=RANDOM_SEED,
    )


def perceptron(eta0):
    return Perceptron(
        eta0=eta0,
        max_iter=2000,
        random_state=RANDOM_SEED,
        tol=1e-3,
    )


def evaluate_grid(name, param_name, builders, x_train, y_train, x_val, y_val):
    rows = []
    for param_value, builder in builders:
        model = builder(param_value)
        train, val = fit_and_score(model, x_train, y_train, x_val, y_val)
        rows.append(
            {
                "model": name,
                "param_name": param_name,
                "param_value": param_value,
                "train_accuracy": train["accuracy"],
                "train_macro_f1": train["macro_f1"],
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
            }
        )
    chosen = select(rows)
    final_model = builders[[value for value, _ in builders].index(chosen["param_value"])][1](
        chosen["param_value"]
    )
    final_model.fit(x_train, y_train)
    return chosen, rows, final_model


def format_row(row, test_accuracy=None, test_macro_f1=None):
    test_acc = "" if test_accuracy is None else f"{test_accuracy:7.3f}"
    test_f1 = "" if test_macro_f1 is None else f"{test_macro_f1:7.3f}"
    marker = "*" if row.get("selected") else " "
    return (
        f"{marker} {row['model']:<22} {row['param_name']}={row['param_value']:<4} "
        f"{row['train_accuracy']:7.3f} {row['train_macro_f1']:7.3f} "
        f"{row['val_accuracy']:7.3f} {row['val_macro_f1']:7.3f} "
        f"{test_acc:>7} {test_f1:>7}"
    )


def main():
    train_texts, y_train = load_rows(SPLIT_DIR / "train.csv")
    val_texts, y_val = load_rows(SPLIT_DIR / "val.csv")
    test_texts, y_test = load_rows(SPLIT_DIR / "test.csv")
    problems = []

    if (len(y_train), len(y_val), len(y_test)) != (1376, 345, 480):
        problems.append(
            f"split sizes are {len(y_train)}, {len(y_val)}, {len(y_test)}; "
            "expected 1376, 345, 480"
        )

    vectorizer = make_vectorizer()
    x_train = vectorizer.fit_transform(train_texts)
    x_val = vectorizer.transform(val_texts)
    x_test = vectorizer.transform(test_texts)
    expected_features = json.loads(FEATURE_SUMMARY_PATH.read_text(encoding="utf-8"))[
        "n_features"
    ]
    if x_train.shape[1] != expected_features:
        problems.append(
            f"feature count is {x_train.shape[1]}, expected {expected_features}"
        )

    specs = [
        (
            "logistic_regression",
            "C",
            [(0.1, logistic_regression), (1.0, logistic_regression), (10.0, logistic_regression)],
        ),
        (
            "linear_svm",
            "C",
            [(0.1, linear_svm), (1.0, linear_svm), (10.0, linear_svm)],
        ),
        (
            "perceptron",
            "eta0",
            [(0.01, perceptron), (0.1, perceptron), (1.0, perceptron)],
        ),
    ]

    selected = []
    grids = []
    predictions = {"text": test_texts, "human_label": y_test}
    known_labels = set(y_train)
    if problems:
        print("BASELINE CHECK FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1

    for name, param_name, builders in specs:
        chosen, rows, model = evaluate_grid(
            name, param_name, builders, x_train, y_train, x_val, y_val
        )
        test = scores(model, x_test, y_test)
        if set(test["predicted"]) - known_labels:
            problems.append(f"{name} predicted a label that is not in the training set")
        if test["accuracy"] < MINIMUM_TEST_ACCURACY:
            problems.append(
                f"{name} test accuracy {test['accuracy']:.3f} is below "
                f"{MINIMUM_TEST_ACCURACY:.2f}"
            )
        chosen["selected"] = True
        chosen["test_accuracy"] = test["accuracy"]
        chosen["test_macro_f1"] = test["macro_f1"]
        for row in rows:
            row["selected"] = row["param_value"] == chosen["param_value"]
        selected.append(chosen)
        grids.extend(rows)
        predictions[name] = [str(label) for label in test["predicted"]]

    if problems:
        print("BASELINE CHECK FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1

    summary = {
        "selection_metric": "validation_macro_f1",
        "random_seed": RANDOM_SEED,
        "fit_on": "train_only",
        "selected": [
            {key: value for key, value in row.items() if key != "selected"}
            for row in selected
        ],
        "grid": grids,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with PREDICTIONS_PATH.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["text", "human_label", "logistic_regression", "linear_svm", "perceptron"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(len(y_test)):
            writer.writerow({name: predictions[name][index] for name in fieldnames})

    print("Hyperparameter chosen by validation macro-F1. Star marks the chosen setting.")
    print("Test scores are reported only for that chosen setting.")
    print()
    header = (
        f"  {'model':<22} {'param':<8} "
        f"{'tr_acc':>7} {'tr_f1':>7} {'va_acc':>7} {'va_f1':>7} "
        f"{'te_acc':>7} {'te_f1':>7}"
    )
    print(header)
    print("-" * len(header))
    selected_by_key = {
        (row["model"], row["param_value"]): row for row in selected
    }
    for row in grids:
        chosen = selected_by_key.get((row["model"], row["param_value"]))
        if chosen is None:
            print(format_row(row))
        else:
            print(format_row(row, chosen["test_accuracy"], chosen["test_macro_f1"]))
    print()
    print("step 3 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
