"""Check per-class scores and the confusions behind the baseline test results.

Overall accuracy and macro-F1 are recomputed from the saved predictions and
compared with the step 3 results, so the error table describes the same run.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = ROOT / "outputs" / "03_test_predictions.csv"
BASELINE_PATH = ROOT / "outputs" / "03_baseline_results.json"
SUMMARY_PATH = ROOT / "outputs" / "04_error_summary.json"

MODELS = ("logistic_regression", "linear_svm", "perceptron")
SCORE_TOLERANCE = 1e-12
TOP_CONFUSIONS = 8
EXAMPLES_PER_PAIR = 2


def load_predictions(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def per_class_f1(labels, predicted):
    classes = sorted(set(labels))
    scores = f1_score(labels, predicted, labels=classes, average=None, zero_division=0)
    return {label: float(score) for label, score in zip(classes, scores)}


def confusion_pairs(labels, predicted):
    counts = Counter(
        (true_label, pred_label)
        for true_label, pred_label in zip(labels, predicted)
        if true_label != pred_label
    )
    return [
        {"true": true_label, "predicted": pred_label, "count": count}
        for (true_label, pred_label), count in counts.most_common()
    ]


def examples_for_pair(rows, model, true_label, pred_label, limit):
    found = []
    for row in rows:
        if row["human_label"] == true_label and row[model] == pred_label:
            found.append(row["text"])
        if len(found) == limit:
            break
    return found


def main():
    rows = load_predictions(PREDICTIONS_PATH)
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    expected = {item["model"]: item for item in baseline["selected"]}
    labels = [row["human_label"] for row in rows]
    support = Counter(labels)
    problems = []

    if len(rows) != 480:
        problems.append(f"prediction file has {len(rows)} rows, expected 480")
    if any(count != 40 for count in support.values()) or len(support) != 12:
        problems.append(f"test support is not 40 per intent: {dict(support)}")

    model_reports = {}
    for model in MODELS:
        predicted = [row[model] for row in rows]
        accuracy = float(accuracy_score(labels, predicted))
        macro_f1 = float(f1_score(labels, predicted, average="macro"))
        saved = expected[model]
        if abs(accuracy - saved["test_accuracy"]) > SCORE_TOLERANCE:
            problems.append(
                f"{model} accuracy {accuracy} does not match saved {saved['test_accuracy']}"
            )
        if abs(macro_f1 - saved["test_macro_f1"]) > SCORE_TOLERANCE:
            problems.append(
                f"{model} macro-F1 {macro_f1} does not match saved {saved['test_macro_f1']}"
            )
        class_f1 = per_class_f1(labels, predicted)
        pairs = confusion_pairs(labels, predicted)
        for pair in pairs[:TOP_CONFUSIONS]:
            pair["examples"] = examples_for_pair(
                rows, model, pair["true"], pair["predicted"], EXAMPLES_PER_PAIR
            )
        model_reports[model] = {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "n_errors": int(sum(pair["count"] for pair in pairs)),
            "per_class_f1": class_f1,
            "confusions": pairs,
        }

    if problems:
        print("ERROR CHECK FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1

    shared = shared_confusions(model_reports)
    summary = {"models": model_reports, "confusions_shared_by_all_models": shared}
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    labels_sorted = sorted(support)
    print("Per-class test F1. Overall scores match the step 3 baseline file.")
    print()
    header = f"{'intent':<40} {'logreg':>8} {'svm':>8} {'percep':>8}"
    print(header)
    print("-" * len(header))
    for label in labels_sorted:
        print(
            f"{label:<40} "
            f"{model_reports['logistic_regression']['per_class_f1'][label]:8.3f} "
            f"{model_reports['linear_svm']['per_class_f1'][label]:8.3f} "
            f"{model_reports['perceptron']['per_class_f1'][label]:8.3f}"
        )
    print("-" * len(header))
    print(
        f"{'macro-F1':<40} "
        f"{model_reports['logistic_regression']['macro_f1']:8.3f} "
        f"{model_reports['linear_svm']['macro_f1']:8.3f} "
        f"{model_reports['perceptron']['macro_f1']:8.3f}"
    )
    print(
        f"{'errors / 480':<40} "
        f"{model_reports['logistic_regression']['n_errors']:8d} "
        f"{model_reports['linear_svm']['n_errors']:8d} "
        f"{model_reports['perceptron']['n_errors']:8d}"
    )

    print()
    print("Most common logistic-regression confusions:")
    for pair in model_reports["logistic_regression"]["confusions"][:TOP_CONFUSIONS]:
        print(f"- {pair['true']} -> {pair['predicted']}: {pair['count']}")
        for text in pair["examples"]:
            print(f"    {text}")

    print()
    print("Confusions made by all three models:")
    if not shared:
        print("- none")
    for pair in shared:
        print(f"- {pair['true']} -> {pair['predicted']}: {pair['counts']}")

    print()
    print("step 4 checks passed")
    return 0


def shared_confusions(model_reports):
    by_model = {
        model: {(pair["true"], pair["predicted"]): pair["count"] for pair in report["confusions"]}
        for model, report in model_reports.items()
    }
    common = set.intersection(*(set(pairs) for pairs in by_model.values()))
    shared = []
    for true_label, pred_label in common:
        counts = {model: by_model[model][(true_label, pred_label)] for model in MODELS}
        shared.append(
            {
                "true": true_label,
                "predicted": pred_label,
                "counts": counts,
                "total": sum(counts.values()),
            }
        )
    shared.sort(key=lambda pair: pair["total"], reverse=True)
    return shared


if __name__ == "__main__":
    sys.exit(main())
