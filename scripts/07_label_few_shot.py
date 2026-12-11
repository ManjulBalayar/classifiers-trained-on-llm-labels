"""Label the fitting queries with the same model, adding human-labeled examples.

Three examples per intent are drawn from the fitting split only. They are
shown as earlier chat turns, interleaved across intents. The example rows
keep their human label and are not sent to the model. The system prompt,
model, decoding and parsing are the same as in the zero-shot run.
"""

import argparse
import json
import random
import sys
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path

from mlx_lm import batch_generate, generate, load

ROOT = Path(__file__).resolve().parents[1]
LABEL_PATH = ROOT / "data" / "labels" / "train_llm_fewshot.csv"
EXAMPLES_PATH = ROOT / "outputs" / "07_few_shot_examples.json"
REPAIR_NOTE_PATH = ROOT / "outputs" / "07_repair_note.json"

labeler = SourceFileLoader(
    "labeler", str(ROOT / "scripts" / "05_label_with_llm.py")
).load_module()

SEED = 42
PER_INTENT = 3
MIN_WORDS = 4
MAX_WORDS = 25
BATCH_SIZE = 8


def choose_examples(train_rows):
    rng = random.Random(SEED)
    chosen = {}
    for intent in labeler.INTENTS:
        candidates = [
            index
            for index, row in enumerate(train_rows)
            if row["category"] == intent
            and MIN_WORDS <= len(row["text"].split()) <= MAX_WORDS
        ]
        chosen[intent] = sorted(rng.sample(candidates, PER_INTENT))
    ordered = []
    for round_index in range(PER_INTENT):
        for intent in labeler.INTENTS:
            index = chosen[intent][round_index]
            ordered.append(
                {
                    "row_index": index,
                    "text": train_rows[index]["text"],
                    "category": intent,
                }
            )
    return ordered


def example_messages(examples):
    messages = [{"role": "system", "content": labeler.system_prompt()}]
    for example in examples:
        messages.append({"role": "user", "content": f"Query: {example['text']}"})
        messages.append({"role": "assistant", "content": example["category"]})
    return messages


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )


def build_prompt(tokenizer, examples, text):
    messages = example_messages(examples)
    messages.append({"role": "user", "content": f"Query: {text}"})
    return tokenizer.encode(render(tokenizer, messages))


def repair_prompt(tokenizer, examples, text):
    names = ", ".join(labeler.INTENTS)
    messages = example_messages(examples)
    messages.append({"role": "user", "content": f"Query: {text}"})
    messages.append(
        {
            "role": "user",
            "content": (
                "Your reply must be exactly one of these names and no other words: "
                f"{names}"
            ),
        }
    )
    return render(tokenizer, messages)


def repair(model, tokenizer, examples, train_rows, done):
    blank = [index for index in sorted(done) if not done[index]["llm_label"]]
    print(f"rows to repair: {len(blank)}", flush=True)
    if not blank and REPAIR_NOTE_PATH.exists():
        return 0
    note = []
    for index in blank:
        first = done[index]["raw_response"]
        raw = generate(
            model,
            tokenizer,
            prompt=repair_prompt(tokenizer, examples, train_rows[index]["text"]),
            max_tokens=labeler.MAX_TOKENS,
            verbose=False,
        )
        cleaned = raw.replace("\n", " ").strip()
        done[index]["raw_response"] = cleaned
        done[index]["llm_label"] = labeler.parse_label(cleaned)
        note.append(
            {
                "row_index": index,
                "text": train_rows[index]["text"],
                "first_reply": first,
                "repair_reply": cleaned,
                "repair_label": done[index]["llm_label"],
            }
        )
        print(f"row {index}: {done[index]['llm_label'] or 'STILL BLANK'} <= {cleaned[:120]}", flush=True)
    labeler.write_rows(LABEL_PATH, done)
    REPAIR_NOTE_PATH.write_text(
        json.dumps({"repaired_rows": len(note), "rows": note}, indent=2) + "\n",
        encoding="utf-8",
    )
    return sum(1 for index in done if not done[index]["llm_label"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="label only the first N pending rows")
    args = parser.parse_args()

    train_rows = labeler.load_train_rows()
    if len(train_rows) != 1376:
        print(f"LABEL CHECK FAILED: expected 1376 fitting rows, found {len(train_rows)}")
        return 1

    examples = choose_examples(train_rows)
    example_indexes = {example["row_index"] for example in examples}
    EXAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXAMPLES_PATH.write_text(
        json.dumps(
            {
                "seed": SEED,
                "per_intent": PER_INTENT,
                "word_range": [MIN_WORDS, MAX_WORDS],
                "source": "data/splits/train.csv",
                "order": "round-robin by intent, in prompt order",
                "examples": examples,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    done = labeler.load_done(LABEL_PATH)
    for index in example_indexes:
        row = train_rows[index]
        done[index] = {
            "row_index": index,
            "text": row["text"],
            "human_label": row["category"],
            "llm_label": row["category"],
            "raw_response": "human_example",
        }
    pending = [index for index in range(len(train_rows)) if index not in done]
    if args.limit:
        pending = pending[: args.limit]

    print(f"model: {labeler.MODEL_ID}")
    print(f"examples: {len(examples)}")
    print(f"already labeled (including examples): {len(done)}")
    print(f"pending: {len(pending)}", flush=True)

    model, tokenizer = load(labeler.MODEL_ID)
    started = time.time()
    for start in range(0, len(pending), BATCH_SIZE):
        chunk = pending[start : start + BATCH_SIZE]
        prompts = [build_prompt(tokenizer, examples, train_rows[index]["text"]) for index in chunk]
        result = batch_generate(
            model, tokenizer, prompts, max_tokens=labeler.MAX_TOKENS, verbose=False
        )
        for index, raw in zip(chunk, result.texts):
            row = train_rows[index]
            cleaned = raw.replace("\n", " ").strip()
            done[index] = {
                "row_index": index,
                "text": row["text"],
                "human_label": row["category"],
                "llm_label": labeler.parse_label(cleaned),
                "raw_response": cleaned,
            }
        labeler.write_rows(LABEL_PATH, done)
        filled = sum(1 for index in chunk if done[index]["llm_label"])
        print(
            f"labeled {len(done)}/{len(train_rows)} "
            f"(this batch parsed {filled}/{len(chunk)}, {time.time() - started:.0f}s)",
            flush=True,
        )
    labeler.write_rows(LABEL_PATH, done)

    if args.limit or len(done) < len(train_rows):
        print("partial run; remaining rows were not sent to the model")
        return 0

    still = repair(model, tokenizer, examples, train_rows, done)
    print(f"still blank: {still}")
    print(f"total time this run: {time.time() - started:.0f}s")
    return 1 if still else 0


if __name__ == "__main__":
    sys.exit(main())
