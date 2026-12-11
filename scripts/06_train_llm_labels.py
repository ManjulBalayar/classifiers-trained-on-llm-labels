"""Train the same classifiers on LLM labels and compare them to human labels.

Hyperparameters are chosen by validation macro-F1 against the human
validation labels. The test set is scored once, also against human labels.
The vectorizer is fit on the fitting queries only, as in the baseline.
"""

import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from text_features import make_vectorizer  # noqa: E402

BASELINE_PATH = ROOT / "scripts" / "03_train_baselines.py"
SPLIT_DIR = ROOT / "data" / "splits"
LABEL_PATH = ROOT / "data" / "labels" / "train_llm.csv"
SUMMARY_PATH = ROOT / "outputs" / "06_llm_results.json"
PREDICTIONS_PATH = ROOT / "outputs" / "06_test_predictions.csv"
BASELINE_RESULTS_PATH = ROOT / "outputs" / "03_baseline_results.json"
FEATURE_SUMMARY_PATH = ROOT / "outputs" / "02_feature_summary.json"


def load_baselines():
    spec = importlib.util.spec_from_file_location("baselines", BASELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def per_class_f1(labels, predicted):
    classes = sorted(set(labels) | set(predicted))
    scores = f1_score(labels, predicted, labels=classes, average=None, zero_division=0)
    return {label: float(score) for label, score in zip(classes, scores)}


def confusion_pairs(true_labels, predicted, limit=12):
    counts = Counter(
        (true_label, pred_label)
        for true_label, pred_label in zip(true_labels, predicted)
        if true_label != pred_label
    )
    return [
        {"true": true_label, "predicted": pred_label, "count": count}
        for (true_label, pred_label), count in counts.most_common(limit)
    ]


def agreement_report(rows):
    human = [row["human_label"] for row in rows]
    generated = [row["llm_label"] for row in rows]
    classes = sorted(set(human))
    per_class = {}
    for label in classes:
        indexes = [i for i, value in enumerate(human) if value == label]
        matched = sum(generated[i] == label for i in indexes)
        per_class[label] = {
            "support": len(indexes),
            "matches": matched,
            "accuracy": matched / len(indexes),
        }
    return {
        "n": len(rows),
        "matches": sum(a == b for a, b in zip(human, generated)),
        "accuracy": float(accuracy_score(human, generated)),
        "macro_f1": float(f1_score(human, generated, average="macro")),
        "per_class": per_class,
        "confusions": confusion_pairs(human, generated),
    }


def main():
    baselines = load_baselines()
    label_rows = load_csv(LABEL_PATH)
    val_rows = load_csv(SPLIT_DIR / "val.csv")
    test_rows = load_csv(SPLIT_DIR / "test.csv")
    problems = []

    if len(label_rows) != 1376:
        problems.append(f"LLM label file has {len(label_rows)} rows, expected 1376")
    blank = [row["row_index"] for row in label_rows if not row["llm_label"].strip()]
    if blank:
        problems.append(f"{len(blank)} fitting rows have no parsed LLM label")
    if [int(row["row_index"]) for row in label_rows] != list(range(len(label_rows))):
        problems.append("LLM label rows are not in fitting-split order")

    train_texts = [row["text"].strip() for row in label_rows]
    y_train_llm = [row["llm_label"].strip() for row in label_rows]
    y_train_human = [row["human_label"].strip() for row in label_rows]
    val_texts = [row["text"].strip() for row in val_rows]
    y_val = [row["category"].strip() for row in val_rows]
    test_texts = [row["text"].strip() for row in test_rows]
    y_test = [row["category"].strip() for row in test_rows]

    if (len(y_val), len(y_test)) != (345, 480):
        problems.append(f"val/test sizes are {len(y_val)}, {len(y_test)}; expected 345, 480")

    vectorizer = make_vectorizer()
    x_train = vectorizer.fit_transform(train_texts)
    x_val = vectorizer.transform(val_texts)
    x_test = vectorizer.transform(test_texts)
    expected_features = json.loads(FEATURE_SUMMARY_PATH.read_text(encoding="utf-8"))["n_features"]
    if x_train.shape[1] != expected_features:
        problems.append(f"feature count is {x_train.shape[1]}, expected {expected_features}")

    if problems:
        print("LLM TRAIN CHECK FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1

    specs = [
        (
            "logistic_regression",
            "C",
            [
                (0.1, baselines.logistic_regression),
                (1.0, baselines.logistic_regression),
                (10.0, baselines.logistic_regression),
            ],
        ),
        (
            "linear_svm",
            "C",
            [(0.1, baselines.linear_svm), (1.0, baselines.linear_svm), (10.0, baselines.linear_svm)],
        ),
        (
            "perceptron",
            "eta0",
            [(0.01, baselines.perceptron), (0.1, baselines.perceptron), (1.0, baselines.perceptron)],
        ),
    ]

    selected = []
    grids = []
    predictions = {"text": test_texts, "human_label": y_test}
    per_class = {}
    confusions = {}
    for name, param_name, builders in specs:
        chosen, rows, model = baselines.evaluate_grid(
            name, param_name, builders, x_train, y_train_llm, x_val, y_val
        )
        test = baselines.scores(model, x_test, y_test)
        chosen["test_accuracy"] = test["accuracy"]
        chosen["test_macro_f1"] = test["macro_f1"]
        for row in rows:
            row["selected"] = row["param_value"] == chosen["param_value"]
        selected.append(chosen)
        grids.extend(rows)
        predicted = [str(label) for label in test["predicted"]]
        predictions[name] = predicted
        per_class[name] = per_class_f1(y_test, predicted)
        confusions[name] = confusion_pairs(y_test, predicted)

    human_baseline = {
        row["model"]: row
        for row in json.loads(BASELINE_RESULTS_PATH.read_text(encoding="utf-8"))["selected"]
    }
    comparison = []
    for row in selected:
        baseline = human_baseline[row["model"]]
        comparison.append(
            {
                "model": row["model"],
                "llm_setting": row["param_value"],
                "human_setting": baseline["param_value"],
                "human_test_accuracy": baseline["test_accuracy"],
                "human_test_macro_f1": baseline["test_macro_f1"],
                "llm_test_accuracy": row["test_accuracy"],
                "llm_test_macro_f1": row["test_macro_f1"],
                "macro_f1_drop": baseline["test_macro_f1"] - row["test_macro_f1"],
            }
        )

    summary = {
        "label_source": "qwen2.5-3b-instruct-4bit",
        "prompt": "zero-shot intent names and short definitions",
        "fit_on": "train_llm_labels",
        "validation_labels": "human",
        "test_labels": "human",
        "selection_metric": "validation_macro_f1",
        "label_agreement": agreement_report(label_rows),
        "selected": [{key: value for key, value in row.items() if key != "selected"} for row in selected],
        "grid": grids,
        "per_class_f1": per_class,
        "confusions": confusions,
        "comparison_to_human_labels": comparison,
        "train_human_vs_llm_mismatch": sum(
            human != generated for human, generated in zip(y_train_human, y_train_llm)
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with PREDICTIONS_PATH.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["text", "human_label", "logistic_regression", "linear_svm", "perceptron"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(len(y_test)):
            writer.writerow({name: predictions[name][index] for name in fieldnames})

    print("Label agreement with hidden human labels:")
    agree = summary["label_agreement"]
    print(f"  accuracy {agree['accuracy']:.3f}  macro-F1 {agree['macro_f1']:.3f}  mismatches {summary['train_human_vs_llm_mismatch']}")
    print()
    print(f"{'model':<22} {'human F1':>8} {'llm F1':>8} {'drop':>8}")
    for row in comparison:
        print(
            f"{row['model']:<22} {row['human_test_macro_f1']:8.3f} "
            f"{row['llm_test_macro_f1']:8.3f} {row['macro_f1_drop']:8.3f}"
        )
    print()
    print("step 6 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
