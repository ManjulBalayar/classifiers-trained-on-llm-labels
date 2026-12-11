"""Train the same classifiers locally on the labels produced in Colab.

The Colab notebook labeled the fitting queries with Qwen2.5-3B-Instruct in
16-bit, once zero-shot and once few-shot. Training here, rather than in
Colab, keeps every classifier score in the report on the same machine and
library build as the human-label and local zero-shot results.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEP6_PATH = ROOT / "scripts" / "06_train_llm_labels.py"
COLAB_DIR = ROOT / "colab_results"
LABEL_DIR = ROOT / "data" / "labels"
EXAMPLES_PATH = ROOT / "outputs" / "07_few_shot_examples.json"

RUNS = {
    "colab_zeroshot": "zero-shot, Qwen2.5-3B-Instruct 16-bit (Colab T4)",
    "colab_fewshot": "few-shot with 36 human-labeled fitting examples, Qwen2.5-3B-Instruct 16-bit (Colab T4)",
}


def load_step6():
    spec = importlib.util.spec_from_file_location("step6", STEP6_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    example_rows = {
        example["row_index"]
        for example in json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))["examples"]
    }
    for tag, description in RUNS.items():
        source = COLAB_DIR / f"train_llm_{tag}.csv"
        label_path = LABEL_DIR / f"train_llm_{tag}.csv"
        shutil.copyfile(source, label_path)

        step6 = load_step6()
        step6.LABEL_PATH = label_path
        step6.SUMMARY_PATH = ROOT / "outputs" / f"10_{tag}_results.json"
        step6.PREDICTIONS_PATH = ROOT / "outputs" / f"10_{tag}_test_predictions.csv"
        print(f"=== {tag} ===")
        status = step6.main()
        if status:
            return status

        summary = json.loads(step6.SUMMARY_PATH.read_text(encoding="utf-8"))
        summary["label_source"] = description
        model_rows = [
            row for row in step6.load_csv(label_path) if int(row["row_index"]) not in example_rows
        ]
        summary["label_agreement_model_labeled_only"] = step6.agreement_report(model_rows)
        step6.SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        agree = summary["label_agreement_model_labeled_only"]
        print(
            f"agreement on the {agree['n']} rows not used as few-shot examples: "
            f"accuracy {agree['accuracy']:.3f}  macro-F1 {agree['macro_f1']:.3f}\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
