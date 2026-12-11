"""Download BANKING77 and keep a 12-intent subset for the midterm baseline.

The official files are the PolyAI train/test CSVs. This script checks the
published split sizes, filters to the intents named in the project proposal,
and writes the subset used by later steps.
"""

import csv
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SUBSET_DIR = ROOT / "data" / "subset"

TRAIN_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/train.csv"
)
TEST_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/test.csv"
)

# Themes from the proposal: card arrival, failed transfers, cash withdrawals,
# exchange rates, and payment problems. Nearby intents are included so the
# baseline has to separate similar requests, not only unrelated topics.
SELECTED_INTENTS = (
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

EXPECTED_FULL_COUNTS = {"train": 10003, "test": 3080}
EXPECTED_N_INTENTS = 77


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"already present: {destination.relative_to(ROOT)}")
        return
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, destination)
    print(f"saved {destination.relative_to(ROOT)}")


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SystemExit(f"{path} has no header")
        fields = [name.strip() for name in reader.fieldnames]
        if fields != ["text", "category"]:
            raise SystemExit(f"{path} columns are {fields}, expected text, category")
        rows = []
        for raw in reader:
            text = (raw.get("text") or raw.get("text ") or "").strip()
            category = (raw.get("category") or raw.get("category ") or "").strip()
            if not text or not category:
                raise SystemExit(f"{path} has an empty text or category")
            rows.append({"text": text, "category": category})
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(rows)


def check_full_split(name, rows):
    counts = Counter(row["category"] for row in rows)
    expected = EXPECTED_FULL_COUNTS[name]
    problems = []
    if len(rows) != expected:
        problems.append(f"{name} has {len(rows)} rows, expected {expected}")
    if len(counts) != EXPECTED_N_INTENTS:
        problems.append(f"{name} has {len(counts)} intents, expected {EXPECTED_N_INTENTS}")
    missing = [intent for intent in SELECTED_INTENTS if counts[intent] == 0]
    if missing:
        problems.append(f"{name} is missing selected intents: {missing}")
    return counts, problems


def main():
    download(TRAIN_URL, RAW_DIR / "train.csv")
    download(TEST_URL, RAW_DIR / "test.csv")

    splits = {
        "train": load_rows(RAW_DIR / "train.csv"),
        "test": load_rows(RAW_DIR / "test.csv"),
    }

    problems = []
    full_counts = {}
    for name, rows in splits.items():
        counts, split_problems = check_full_split(name, rows)
        full_counts[name] = counts
        problems.extend(split_problems)

    if problems:
        print("DATA CHECK FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1

    print(
        f"full BANKING77 ok: train={len(splits['train'])}, "
        f"test={len(splits['test'])}, intents={EXPECTED_N_INTENTS}"
    )

    selected = set(SELECTED_INTENTS)
    subset = {
        name: [row for row in rows if row["category"] in selected]
        for name, rows in splits.items()
    }
    for name, rows in subset.items():
        write_rows(SUBSET_DIR / f"{name}.csv", rows)

    print()
    print(f"{'intent':<40} {'train':>6} {'test':>6}")
    print("-" * 54)
    for intent in SELECTED_INTENTS:
        print(
            f"{intent:<40} {full_counts['train'][intent]:>6} "
            f"{full_counts['test'][intent]:>6}"
        )
    print("-" * 54)
    print(
        f"{'TOTAL':<40} {len(subset['train']):>6} {len(subset['test']):>6}"
    )

    print()
    print("one training example per selected intent:")
    shown = set()
    for row in subset["train"]:
        if row["category"] in shown:
            continue
        shown.add(row["category"])
        print(f"- [{row['category']}] {row['text']}")
        if len(shown) == len(SELECTED_INTENTS):
            break

    reloaded = load_rows(SUBSET_DIR / "train.csv")
    if len(reloaded) != len(subset["train"]):
        print("DATA CHECK FAILED")
        print("- saved training subset does not reload to the same size")
        return 1

    print()
    print("step 1 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
