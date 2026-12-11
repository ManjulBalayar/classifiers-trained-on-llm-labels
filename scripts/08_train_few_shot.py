"""Train the same classifiers on the few-shot LLM labels.

This reuses step 6 unchanged, pointing it at the few-shot label file and
writing separate outputs. Selection and scoring are identical: validation
macro-F1 against human validation labels, test scored once against human
labels.
"""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEP6_PATH = ROOT / "scripts" / "06_train_llm_labels.py"
LABEL_PATH = ROOT / "data" / "labels" / "train_llm_fewshot.csv"
SUMMARY_PATH = ROOT / "outputs" / "08_fewshot_results.json"
PREDICTIONS_PATH = ROOT / "outputs" / "08_fewshot_test_predictions.csv"
EXAMPLES_PATH = ROOT / "outputs" / "07_few_shot_examples.json"


def load_step6():
    spec = importlib.util.spec_from_file_location("step6", STEP6_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    step6 = load_step6()
    step6.LABEL_PATH = LABEL_PATH
    step6.SUMMARY_PATH = SUMMARY_PATH
    step6.PREDICTIONS_PATH = PREDICTIONS_PATH
    status = step6.main()
    if status:
        return status

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))["examples"]
    example_indexes = {example["row_index"] for example in examples}
    label_rows = [
        row
        for row in step6.load_csv(LABEL_PATH)
        if int(row["row_index"]) not in example_indexes
    ]

    result = {
        "label_source": "qwen2.5-3b-instruct-4bit",
        "prompt": "few-shot: zero-shot system prompt plus 3 human-labeled fitting examples per intent",
        "few_shot_examples": len(examples),
        "few_shot_example_rows": sorted(example_indexes),
    }
    for key, value in summary.items():
        if key not in ("label_source", "prompt"):
            result[key] = value
    result["label_agreement_model_labeled_only"] = step6.agreement_report(label_rows)
    SUMMARY_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    agree = result["label_agreement_model_labeled_only"]
    print(
        f"agreement on {agree['n']} model-labeled rows: "
        f"accuracy {agree['accuracy']:.3f}  macro-F1 {agree['macro_f1']:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
