"""Assign an intent to each fitting query with a local instruction model.

The human label is stored beside the generated label so agreement can be
measured later. It is not included in the prompt. Validation and test
queries are not sent to the model.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

from mlx_lm import batch_generate, load

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "splits" / "train.csv"
LABEL_PATH = ROOT / "data" / "labels" / "train_llm.csv"

MODEL_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"
MAX_TOKENS = 24
BATCH_SIZE = 8

INTENTS = (
    "card_arrival",
    "card_delivery_estimate",
    "card_not_working",
    "lost_or_stolen_card",
    "failed_transfer",
    "cancel_transfer",
    "transfer_not_received_by_recipient",
    "cash_withdrawal_charge",
    "declined_cash_withdrawal",
    "exchange_rate",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
)

INTENT_HELP = {
    "card_arrival": "the customer is asking about a card that is coming or has not arrived",
    "card_delivery_estimate": "the customer wants to know how long card delivery takes",
    "card_not_working": "the customer's card does not work",
    "lost_or_stolen_card": "the customer lost a card or it was stolen",
    "failed_transfer": "a transfer the customer tried to send did not go through",
    "cancel_transfer": "the customer wants to cancel a transfer",
    "transfer_not_received_by_recipient": "money was sent but the recipient has not received it",
    "cash_withdrawal_charge": "the customer is asking about a fee for withdrawing cash",
    "declined_cash_withdrawal": "a cash withdrawal was declined",
    "exchange_rate": "the customer is asking what an exchange rate is",
    "card_payment_not_recognised": "a card payment appears that the customer does not recognise",
    "card_payment_wrong_exchange_rate": "a card payment was converted at an exchange rate the customer thinks is wrong",
}


def system_prompt():
    lines = [
        "You assign one banking intent to a customer query.",
        "Reply with exactly one intent name from this list and nothing else.",
        "",
    ]
    for name in INTENTS:
        lines.append(f"{name}: {INTENT_HELP[name]}")
    return "\n".join(lines)


def parse_label(text):
    compact = " ".join(text.lower().replace("-", " ").replace("_", " ").split())
    compact = compact.replace(" ", "_")
    spaced = compact.replace("_", " ")
    for label in sorted(INTENTS, key=len, reverse=True):
        if label in compact or label.replace("_", " ") in spaced:
            return label
    return ""


def load_train_rows():
    with TRAIN_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["text"] = row["text"].strip()
        row["category"] = row["category"].strip()
    return rows


def load_done(path):
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if rows and "row_index" not in rows[0]:
        raise SystemExit(f"{path} is missing row_index; delete it and label again")
    return {int(row["row_index"]): row for row in rows}


def write_rows(path, by_index):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["row_index", "text", "human_label", "llm_label", "raw_response"],
        )
        writer.writeheader()
        for index in sorted(by_index):
            writer.writerow(by_index[index])


def build_prompt(tokenizer, text):
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": f"Query: {text}"},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer.encode(rendered)


def label_batch(model, tokenizer, texts):
    prompts = [build_prompt(tokenizer, text) for text in texts]
    result = batch_generate(
        model,
        tokenizer,
        prompts,
        max_tokens=MAX_TOKENS,
        verbose=False,
    )
    labeled = []
    for text, raw in zip(texts, result.texts):
        cleaned = raw.strip()
        labeled.append((text, parse_label(cleaned), cleaned))
    return labeled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="label only the first N pending rows")
    args = parser.parse_args()

    train_rows = load_train_rows()
    if len(train_rows) != 1376:
        print(f"LABEL CHECK FAILED: expected 1376 fitting rows, found {len(train_rows)}")
        return 1

    done = load_done(LABEL_PATH)
    pending = [index for index in range(len(train_rows)) if index not in done]
    if args.limit:
        pending = pending[: args.limit]

    print(f"model: {MODEL_ID}")
    print(f"already labeled: {len(done)}")
    print(f"pending: {len(pending)}")
    if not pending:
        print("nothing to label")
        return 0

    model, tokenizer = load(MODEL_ID)
    started = time.time()
    for start in range(0, len(pending), BATCH_SIZE):
        chunk = pending[start : start + BATCH_SIZE]
        texts = [train_rows[index]["text"] for index in chunk]
        labeled = label_batch(model, tokenizer, texts)
        for index, (_, label, raw) in zip(chunk, labeled):
            row = train_rows[index]
            done[index] = {
                "row_index": index,
                "text": row["text"],
                "human_label": row["category"],
                "llm_label": label,
                "raw_response": raw.replace("\n", " ").strip(),
            }
        write_rows(LABEL_PATH, done)
        filled = sum(1 for index in chunk if done[index]["llm_label"])
        elapsed = time.time() - started
        print(
            f"labeled {len(done)}/{len(train_rows)} "
            f"(this batch parsed {filled}/{len(chunk)}, {elapsed:.0f}s)",
            flush=True,
        )

    missing = [
        index
        for index in range(len(train_rows))
        if index not in done or not done[index]["llm_label"]
    ]
    if args.limit:
        missing = [index for index in missing if index in pending]
    print(f"rows without a parsed label: {len(missing)}")
    if args.limit:
        print("partial run; remaining rows were not sent to the model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
