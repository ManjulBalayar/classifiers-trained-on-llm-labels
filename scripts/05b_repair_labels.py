"""Ask the model again when the first answer was not one of the twelve intents.

Rows that already have a parsed label are left unchanged.
"""

import csv
import sys
from pathlib import Path

from mlx_lm import generate, load

from importlib.machinery import SourceFileLoader

ROOT = Path(__file__).resolve().parents[1]
LABEL_PATH = ROOT / "data" / "labels" / "train_llm.csv"
labeler = SourceFileLoader(
    "labeler", str(ROOT / "scripts" / "05_label_with_llm.py")
).load_module()


def repair_prompt(tokenizer, text):
    names = ", ".join(labeler.INTENTS)
    messages = [
        {"role": "system", "content": labeler.system_prompt()},
        {"role": "user", "content": f"Query: {text}"},
        {
            "role": "user",
            "content": (
                "Your reply must be exactly one of these names and no other words: "
                f"{names}"
            ),
        },
    ]
    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    return rendered


def main():
    with LABEL_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    pending = [row for row in rows if not row["llm_label"].strip()]
    print(f"rows to repair: {len(pending)}")
    if not pending:
        return 0

    model, tokenizer = load(labeler.MODEL_ID)
    for row in pending:
        raw = generate(
            model,
            tokenizer,
            prompt=repair_prompt(tokenizer, row["text"]),
            max_tokens=labeler.MAX_TOKENS,
            verbose=False,
        )
        row["raw_response"] = raw.replace("\n", " ").strip()
        row["llm_label"] = labeler.parse_label(raw)
        print(f"row {row['row_index']}: {row['llm_label'] or 'STILL BLANK'} <= {row['raw_response'][:120]}")

    labeler.write_rows(LABEL_PATH, {int(row["row_index"]): row for row in rows})
    still = sum(1 for row in rows if not row["llm_label"].strip())
    print(f"still blank: {still}")
    return 1 if still else 0


if __name__ == "__main__":
    sys.exit(main())
