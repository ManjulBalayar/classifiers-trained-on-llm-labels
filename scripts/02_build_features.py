"""Hold out a validation split and build TF-IDF features.

The vectorizer is fit on the training portion only. Validation and test
queries are transformed with that fitted vectorizer, so test text never
affects the vocabulary or the IDF weights.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

from text_features import MIN_DF, NGRAM_RANGE, make_vectorizer

ROOT = Path(__file__).resolve().parents[1]
SUBSET_DIR = ROOT / "data" / "subset"
SPLIT_DIR = ROOT / "data" / "splits"
SUMMARY_PATH = ROOT / "outputs" / "02_feature_summary.json"

VALIDATION_FRACTION = 0.2
RANDOM_SEED = 42
EXPECTED_WORDS = ("card", "transfer", "exchange", "withdrawal", "payment")


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["text"] = row["text"].strip()
        row["category"] = row["category"].strip()
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(rows)


def counts_by_label(rows):
    return Counter(row["category"] for row in rows)


def main():
    subset_train = load_rows(SUBSET_DIR / "train.csv")
    subset_test = load_rows(SUBSET_DIR / "test.csv")
    problems = []

    if len(subset_train) != 1721 or len(subset_test) != 480:
        problems.append(
            f"subset sizes are train={len(subset_train)} test={len(subset_test)}, "
            "expected 1721 and 480"
        )

    labels = [row["category"] for row in subset_train]
    train_rows, val_rows = train_test_split(
        subset_train,
        test_size=VALIDATION_FRACTION,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    train_counts = counts_by_label(train_rows)
    val_counts = counts_by_label(val_rows)
    test_counts = counts_by_label(subset_test)
    if set(train_counts) != set(val_counts) or set(train_counts) != set(test_counts):
        problems.append("train, validation, and test do not cover the same intents")
    if any(count < 10 for count in val_counts.values()):
        problems.append(f"a validation class has fewer than 10 examples: {dict(val_counts)}")

    train_texts = {row["text"] for row in train_rows}
    val_texts = {row["text"] for row in val_rows}
    test_texts = {row["text"] for row in subset_test}
    if train_texts & val_texts:
        problems.append("a query appears in both train and validation")
    if (train_texts | val_texts) & test_texts:
        problems.append("a test query also appears in train or validation")
    if len(train_rows) + len(val_rows) != len(subset_train):
        problems.append("train and validation do not add up to the subset training set")

    vectorizer = make_vectorizer()
    x_train = vectorizer.fit_transform([row["text"] for row in train_rows])
    x_val = vectorizer.transform([row["text"] for row in val_rows])
    x_test = vectorizer.transform([row["text"] for row in subset_test])

    n_features = x_train.shape[1]
    if x_val.shape[1] != n_features or x_test.shape[1] != n_features:
        problems.append("validation or test feature width does not match training")
    if x_train.shape[0] != len(train_rows) or x_val.shape[0] != len(val_rows):
        problems.append("feature row counts do not match the split sizes")

    zero_rows = {
        "train": int((x_train.getnnz(axis=1) == 0).sum()),
        "val": int((x_val.getnnz(axis=1) == 0).sum()),
        "test": int((x_test.getnnz(axis=1) == 0).sum()),
    }
    if any(zero_rows.values()):
        problems.append(f"some queries became all-zero vectors: {zero_rows}")

    vocabulary = vectorizer.vocabulary_
    missing_words = [word for word in EXPECTED_WORDS if word not in vocabulary]
    if missing_words:
        problems.append(f"vocabulary is missing expected words: {missing_words}")

    sample = train_rows[0]
    sample_vector = vectorizer.transform([sample["text"]])
    weighted = sorted(
        (
            (weight, term)
            for term, index in vocabulary.items()
            if (weight := sample_vector[0, index]) > 0
        ),
        reverse=True,
    )
    if not weighted:
        problems.append("the sample training query has no TF-IDF features")

    if problems:
        print("FEATURE CHECK FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1

    write_rows(SPLIT_DIR / "train.csv", train_rows)
    write_rows(SPLIT_DIR / "val.csv", val_rows)
    write_rows(SPLIT_DIR / "test.csv", subset_test)

    reloaded_train = load_rows(SPLIT_DIR / "train.csv")
    reloaded_val = load_rows(SPLIT_DIR / "val.csv")
    if len(reloaded_train) != len(train_rows) or len(reloaded_val) != len(val_rows):
        print("FEATURE CHECK FAILED")
        print("- saved splits do not reload to the same sizes")
        return 1

    document_frequency = Counter()
    for text in (row["text"] for row in train_rows):
        document_frequency.update(vectorizer.build_analyzer()(text))
    top_terms = document_frequency.most_common(12)

    summary = {
        "validation_fraction": VALIDATION_FRACTION,
        "random_seed": RANDOM_SEED,
        "ngram_range": list(NGRAM_RANGE),
        "min_df": MIN_DF,
        "sublinear_tf": True,
        "stop_words": None,
        "sizes": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(subset_test),
        },
        "n_features": n_features,
        "nonzero_entries": {
            "train": int(x_train.nnz),
            "val": int(x_val.nnz),
            "test": int(x_test.nnz),
        },
        "class_counts": {
            label: {
                "train": train_counts[label],
                "val": val_counts[label],
                "test": test_counts[label],
            }
            for label in sorted(train_counts)
        },
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"split: train={len(train_rows)} val={len(val_rows)} "
        f"test={len(subset_test)}  seed={RANDOM_SEED}"
    )
    print(
        f"tf-idf: unigrams+bigrams, min_df={MIN_DF}, "
        f"features={n_features}, fit on train only"
    )
    print()
    print(f"{'intent':<40} {'train':>6} {'val':>6} {'test':>6}")
    print("-" * 60)
    for label in sorted(train_counts):
        print(
            f"{label:<40} {train_counts[label]:>6} "
            f"{val_counts[label]:>6} {test_counts[label]:>6}"
        )
    print("-" * 60)
    print(
        f"{'TOTAL':<40} {len(train_rows):>6} "
        f"{len(val_rows):>6} {len(subset_test):>6}"
    )
    print()
    print("most common training terms:")
    for term, count in top_terms:
        print(f"- {term}: {count} queries")
    print()
    print(f"sample query: {sample['text']}")
    print("highest TF-IDF terms in that query:")
    for weight, term in weighted[:8]:
        print(f"- {term}: {weight:.3f}")
    print()
    print("step 2 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
