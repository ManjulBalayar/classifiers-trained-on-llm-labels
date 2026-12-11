"""Build a self-contained Colab notebook for the zero-shot and few-shot labeling runs.

The notebook embeds the train/validation/test splits, the 36 few-shot examples,
and the local zero-shot labels, so nothing else has to be uploaded. The prompt
text and the label parser are copied from 05_label_with_llm.py at build time.
"""

import ast
import base64
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELER_PATH = ROOT / "scripts" / "05_label_with_llm.py"
NOTEBOOK_PATH = ROOT / "colab_fewshot_labeling.ipynb"


def load_split(name):
    with (ROOT / "data" / "splits" / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return [[row["text"].strip(), row["category"].strip()] for row in csv.DictReader(handle)]


def load_local_zero_shot():
    with (ROOT / "data" / "labels" / "train_llm.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["row_index"]))
    return [row["llm_label"] for row in rows]


def labeler_source():
    source = LABELER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    pieces = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("INTENTS", "INTENT_HELP", "MAX_TOKENS"):
                pieces[name] = ast.get_source_segment(source, node)
        if isinstance(node, ast.FunctionDef) and node.name in ("system_prompt", "parse_label"):
            pieces[node.name] = ast.get_source_segment(source, node)
    missing = {"INTENTS", "INTENT_HELP", "MAX_TOKENS", "system_prompt", "parse_label"} - set(pieces)
    if missing:
        raise SystemExit(f"could not find {missing} in {LABELER_PATH}")
    return "\n\n".join(
        pieces[name]
        for name in ("MAX_TOKENS", "INTENTS", "INTENT_HELP", "system_prompt", "parse_label")
    )


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def main():
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    examples = json.loads((ROOT / "outputs" / "07_few_shot_examples.json").read_text(encoding="utf-8"))["examples"]
    payload = {
        "train": train,
        "val": val,
        "test": test,
        "few_shot_examples": examples,
        "local_zero_shot_labels": load_local_zero_shot(),
    }
    blob = base64.b64encode(gzip.compress(json.dumps(payload).encode("utf-8"))).decode("ascii")
    wrapped = "\n".join(blob[i : i + 100] for i in range(0, len(blob), 100))

    cells = [
        markdown(
            """
# Zero-shot vs. few-shot LLM labels (Colab, T4)

**Before running:** Runtime > Change runtime type > **T4 GPU**. Then Runtime > **Run all**.

What this notebook does:
1. Loads `Qwen/Qwen2.5-3B-Instruct` in 16-bit on the GPU, with greedy decoding (no sampling).
2. **Zero-shot:** labels all 1,376 training messages with the same prompt as the local run.
3. **Few-shot:** the same prompt plus the same 36 human-labeled examples (3 per intent) as earlier chat turns. Those 36 rows keep their human label; the model labels the other 1,340.
4. Measures agreement with the hidden human labels.
5. Trains logistic regression, linear SVM, and perceptron on TF-IDF features (same settings as the project) for each label source, and scores them on the 480 human-labeled test messages.
6. Saves everything to `colab_results.zip` and downloads it.

All data is embedded below, so nothing needs to be uploaded. Expected time: about 15-30 minutes in total.

**Send back:** the printed output of the **Summary** cells, and the downloaded `colab_results.zip`.
"""
        ),
        code(
            """
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install "scikit-learn==1.6.1" accelerate
"""
        ),
        code(
            f"""
import base64, csv, gzip, io, json, os, time, zipfile
from collections import Counter

DATA_B64 = \"\"\"
{wrapped}
\"\"\"
DATA = json.loads(gzip.decompress(base64.b64decode(DATA_B64.replace("\\n", ""))).decode("utf-8"))

TRAIN = DATA["train"]
VAL = DATA["val"]
TEST = DATA["test"]
EXAMPLES = DATA["few_shot_examples"]
LOCAL_ZERO = DATA["local_zero_shot_labels"]

train_texts = [text for text, _ in TRAIN]
train_human = [label for _, label in TRAIN]
assert (len(TRAIN), len(VAL), len(TEST)) == (1376, 345, 480), (len(TRAIN), len(VAL), len(TEST))
assert set(Counter(label for _, label in TEST).values()) == {{40}}
assert len(EXAMPLES) == 36 and len(LOCAL_ZERO) == 1376
for ex in EXAMPLES:
    assert TRAIN[ex["row_index"]] == [ex["text"], ex["category"]], ex
EXAMPLE_ROWS = {{ex["row_index"] for ex in EXAMPLES}}
MODEL_ROWS = [i for i in range(len(TRAIN)) if i not in EXAMPLE_ROWS]
print("data ok:", len(TRAIN), "train,", len(VAL), "val,", len(TEST), "test;", len(EXAMPLES), "few-shot examples;", len(MODEL_ROWS), "rows for the model")
"""
        ),
        markdown("Prompt text and label parser, copied unchanged from `scripts/05_label_with_llm.py`."),
        code(labeler_source()),
        code(
            """
def zero_shot_messages(text):
    return [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": f"Query: {text}"},
    ]


def few_shot_messages(text):
    messages = [{"role": "system", "content": system_prompt()}]
    for ex in EXAMPLES:
        messages.append({"role": "user", "content": f"Query: {ex['text']}"})
        messages.append({"role": "assistant", "content": ex["category"]})
    messages.append({"role": "user", "content": f"Query: {text}"})
    return messages


def with_repair_turn(messages):
    names = ", ".join(INTENTS)
    return messages + [
        {"role": "user", "content": f"Your reply must be exactly one of these names and no other words: {names}"}
    ]
"""
        ),
        code(
            """
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
EOS_IDS = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
GEN_CFG = GenerationConfig(
    max_new_tokens=MAX_TOKENS,
    do_sample=False,
    repetition_penalty=1.0,
    pad_token_id=tok.pad_token_id,
    eos_token_id=EOS_IDS,
)


def load_model(dtype):
    global model
    if "model" in globals():
        del model
        torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, device_map="cuda")
    model.eval()
    print("loaded", MODEL_ID, "as", dtype)


def render(messages):
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def generate(prompts):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(**enc, generation_config=GEN_CFG)
    new_tokens = out[:, enc["input_ids"].shape[1]:]
    return [tok.decode(t, skip_special_tokens=True).replace("\\n", " ").strip() for t in new_tokens]


load_model(torch.float16)
"""
        ),
        markdown(
            """
### Pilot
Labels 16 messages both ways and prints the replies. If 16-bit gives broken replies on the T4, the cell switches to 32-bit automatically (slower, still fits).
"""
        ),
        code(
            """
pilot_rows = MODEL_ROWS[:16]


def run_pilot():
    good = 0
    for name, build in (("zero-shot", zero_shot_messages), ("few-shot", few_shot_messages)):
        replies = generate([render(build(train_texts[i])) for i in pilot_rows])
        print(f"--- {name} ---")
        for i, reply in zip(pilot_rows, replies):
            label = parse_label(reply)
            good += bool(label)
            mark = "match" if label == train_human[i] else "     "
            print(f"{mark}  human={train_human[i]:<36} reply={reply[:60]!r}")
    return good


valid = run_pilot()
print(f"\\nvalid replies: {valid}/32")
if valid < 28:
    print("Too many invalid replies in 16-bit; reloading in 32-bit and retrying.")
    load_model(torch.float32)
    valid = run_pilot()
    print(f"\\nvalid replies in 32-bit: {valid}/32")
DTYPE_USED = str(model.dtype)
"""
        ),
        code(
            """
def label_rows(rows, build, name, batch_size):
    \"\"\"Label the given row indexes. Longest prompts go first so a memory error shows up early.\"\"\"
    prompts = {i: render(build(train_texts[i])) for i in rows}
    lengths = {i: len(tok(prompts[i], add_special_tokens=False)["input_ids"]) for i in rows}
    order = sorted(rows, key=lambda i: -lengths[i])
    print(f"{name}: {len(order)} rows, prompt length {min(lengths.values())}-{max(lengths.values())} tokens")
    raw = {}
    start, pos, batches = time.time(), 0, 0
    while pos < len(order):
        chunk = order[pos : pos + batch_size]
        try:
            replies = generate([prompts[i] for i in chunk])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            print(f"out of memory; batch size -> {batch_size}")
            continue
        raw.update(zip(chunk, replies))
        pos += len(chunk)
        batches += 1
        if batches % 10 == 0 or pos == len(order):
            print(f"  {pos}/{len(order)} rows, {time.time() - start:.0f}s")
    elapsed = time.time() - start

    repairs = []
    for i in sorted(rows):
        if not parse_label(raw[i]):
            first = raw[i]
            raw[i] = generate([render(with_repair_turn(build(train_texts[i])))])[0]
            repairs.append({"row_index": i, "text": train_texts[i], "first_reply": first,
                            "repair_reply": raw[i], "repair_label": parse_label(raw[i])})
    labels = {i: parse_label(raw[i]) for i in rows}
    blank = sum(1 for i in rows if not labels[i])
    print(f"{name}: done in {elapsed:.0f}s; repaired {len(repairs)} rows; still blank: {blank}")
    return labels, raw, repairs, elapsed
"""
        ),
        markdown("### Zero-shot labeling (all 1,376 training messages)"),
        code(
            """
zs_labels, zs_raw, zs_repairs, zs_time = label_rows(list(range(len(TRAIN))), zero_shot_messages, "zero-shot", batch_size=32)
"""
        ),
        markdown("### Few-shot labeling (1,340 messages; the 36 example rows keep their human label)"),
        code(
            """
fs_model_labels, fs_raw, fs_repairs, fs_time = label_rows(MODEL_ROWS, few_shot_messages, "few-shot", batch_size=16)
fs_labels = {i: train_human[i] for i in EXAMPLE_ROWS}
fs_labels.update(fs_model_labels)
for i in EXAMPLE_ROWS:
    fs_raw[i] = "human_example"
"""
        ),
        markdown("### Summary 1: agreement with the hidden human labels"),
        code(
            """
from sklearn.metrics import accuracy_score, f1_score


def agreement(rows, generated):
    human = [train_human[i] for i in rows]
    gen = [generated[i] or "BLANK" for i in rows]
    per_intent = {}
    for intent in INTENTS:
        idx = [k for k, h in enumerate(human) if h == intent]
        per_intent[intent] = sum(gen[k] == intent for k in idx) / len(idx)
    return {
        "n": len(rows),
        "accuracy": accuracy_score(human, gen),
        "macro_f1": f1_score(human, gen, labels=list(INTENTS), average="macro", zero_division=0),
        "per_intent": per_intent,
        "times_used": Counter(gen),
        "confusions": Counter((h, g) for h, g in zip(human, gen) if h != g).most_common(10),
    }


local_zero = dict(enumerate(LOCAL_ZERO))
sources = {
    "local_zero_4bit": local_zero,
    "colab_zero": zs_labels,
    "colab_few": fs_labels,
}
ALL_ROWS = list(range(len(TRAIN)))
agree = {}
for name, labels in sources.items():
    agree[name] = {"all_1376": agreement(ALL_ROWS, labels), "model_rows_1340": agreement(MODEL_ROWS, labels)}

print("model:", MODEL_ID, "| dtype:", DTYPE_USED, "| greedy decoding")
print(f"labeling time: zero-shot {zs_time:.0f}s, few-shot {fs_time:.0f}s")
print(f"repaired rows: zero-shot {len(zs_repairs)}, few-shot {len(fs_repairs)}")
same = sum(local_zero[i] == zs_labels[i] for i in ALL_ROWS)
print(f"colab zero-shot labels identical to local 4-bit zero-shot labels: {same}/1376")
print()
print(f"{'source':<18} {'acc(1376)':>10} {'mF1(1376)':>10} {'acc(1340)':>10} {'mF1(1340)':>10}")
for name in sources:
    a, b = agree[name]["all_1376"], agree[name]["model_rows_1340"]
    print(f"{name:<18} {a['accuracy']:10.3f} {a['macro_f1']:10.3f} {b['accuracy']:10.3f} {b['macro_f1']:10.3f}")
print()
print("Per-intent agreement on the 1,340 model-labeled rows")
print(f"{'intent':<36} {'human n':>7} {'local0':>7} {'colab0':>7} {'few':>7}   times used: local0 colab0 few")
human_counts = Counter(train_human[i] for i in MODEL_ROWS)
for intent in INTENTS:
    vals = [agree[s]["model_rows_1340"]["per_intent"][intent] for s in sources]
    used = [agree[s]["model_rows_1340"]["times_used"][intent] for s in sources]
    print(f"{intent:<36} {human_counts[intent]:7d} " + " ".join(f"{v:7.3f}" for v in vals)
          + f"   {used[0]:6d} {used[1]:6d} {used[2]:4d}")
for name in ("colab_zero", "colab_few"):
    print(f"\\nTop confusions, {name} (human -> generated), 1,340 rows:")
    for (h, g), c in agree[name]["model_rows_1340"]["confusions"]:
        print(f"  {c:4d}  {h} -> {g}")
"""
        ),
        markdown("### Summary 2: classifiers trained on each label source, scored on the 480 human-labeled test messages"),
        code(
            """
import warnings
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
print("scikit-learn", sklearn.__version__)

val_texts, y_val = [t for t, _ in VAL], [l for _, l in VAL]
test_texts, y_test = [t for t, _ in TEST], [l for _, l in TEST]
vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_train = vec.fit_transform(train_texts)
X_val, X_test = vec.transform(val_texts), vec.transform(test_texts)
print("features:", X_train.shape[1], "(project: 2523)")

GRIDS = {
    "logistic_regression": ("C", [0.1, 1.0, 10.0], lambda v: LogisticRegression(C=v, solver="saga", max_iter=5000, random_state=42)),
    "linear_svm": ("C", [0.1, 1.0, 10.0], lambda v: LinearSVC(C=v, dual=True, max_iter=5000, random_state=42)),
    "perceptron": ("eta0", [0.01, 0.1, 1.0], lambda v: Perceptron(eta0=v, max_iter=2000, random_state=42, tol=1e-3)),
}


def train_and_score(y_train):
    out = {}
    for name, (pname, values, build) in GRIDS.items():
        grid = []
        for v in values:
            m = build(v).fit(X_train, y_train)
            grid.append((f1_score(y_val, m.predict(X_val), average="macro"), v))
        best_f1, best_v = max(grid, key=lambda g: (g[0], -g[1]))
        m = build(best_v).fit(X_train, y_train)
        pred = m.predict(X_test)
        out[name] = {
            "param": f"{pname}={best_v}",
            "val_grid": {str(v): round(f, 4) for f, v in grid},
            "val_macro_f1": best_f1,
            "test_accuracy": accuracy_score(y_test, pred),
            "test_macro_f1": f1_score(y_test, pred, average="macro"),
            "errors": int(sum(p != t for p, t in zip(pred, y_test))),
            "per_intent_f1": dict(zip(sorted(INTENTS), f1_score(y_test, pred, labels=sorted(INTENTS), average=None))),
            "confusions": Counter((t, p) for t, p in zip(y_test, pred) if t != p).most_common(8),
        }
    return out


label_sets = {
    "human": train_human,
    "local_zero_4bit": LOCAL_ZERO,
    "colab_zero": [zs_labels[i] for i in ALL_ROWS],
    "colab_few": [fs_labels[i] for i in ALL_ROWS],
}
results = {name: train_and_score(y) for name, y in label_sets.items()}

expected = {"human": (0.942, 0.938, 0.914), "local_zero_4bit": (0.634, 0.637, 0.607)}
print(f"\\n{'labels':<16} {'model':<20} {'setting':<10} {'val mF1':>8} {'test acc':>9} {'test mF1':>9} {'errors':>7}")
for src, res in results.items():
    for name, r in res.items():
        print(f"{src:<16} {name:<20} {r['param']:<10} {r['val_macro_f1']:8.3f} {r['test_accuracy']:9.3f} {r['test_macro_f1']:9.3f} {r['errors']:7d}")
    if src in expected:
        got = tuple(round(res[m]["test_macro_f1"], 3) for m in GRIDS)
        print(f"  check vs project numbers {expected[src]}: {'MATCH' if got == expected[src] else 'DIFFERENT ' + str(got)}")

print("\\nPer-intent test F1 (logistic regression)")
print(f"{'intent':<36} {'human':>7} {'local0':>7} {'colab0':>7} {'few':>7}")
for intent in sorted(INTENTS):
    print(f"{intent:<36} " + " ".join(f"{results[s]['logistic_regression']['per_intent_f1'][intent]:7.3f}" for s in label_sets))
print("\\nPer-intent test F1, few-shot labels: SVM / perceptron")
for intent in sorted(INTENTS):
    print(f"{intent:<36} {results['colab_few']['linear_svm']['per_intent_f1'][intent]:7.3f} {results['colab_few']['perceptron']['per_intent_f1'][intent]:7.3f}")
print("\\nTop test confusions, logistic regression on few-shot labels (human -> predicted):")
for (t, p), c in results["colab_few"]["logistic_regression"]["confusions"]:
    print(f"  {c:4d}  {t} -> {p}")
"""
        ),
        markdown("### Save and download everything"),
        code(
            """
def label_csv(labels, raw):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["row_index", "text", "human_label", "llm_label", "raw_response"])
    for i in ALL_ROWS:
        w.writerow([i, train_texts[i], train_human[i], labels[i], raw[i]])
    return buf.getvalue()


summary = {
    "model": MODEL_ID,
    "dtype": DTYPE_USED,
    "decoding": "greedy, max_new_tokens=%d, repetition_penalty=1.0" % MAX_TOKENS,
    "labeling_seconds": {"zero_shot": zs_time, "few_shot": fs_time},
    "repaired_rows": {"zero_shot": len(zs_repairs), "few_shot": len(fs_repairs)},
    "few_shot_example_rows": sorted(EXAMPLE_ROWS),
    "agreement": {s: {k: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()}
                      for k, v in agree[s].items()} for s in agree},
    "classifiers": results,
}
with zipfile.ZipFile("colab_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("train_llm_colab_zeroshot.csv", label_csv(zs_labels, zs_raw))
    z.writestr("train_llm_colab_fewshot.csv", label_csv(fs_labels, fs_raw))
    z.writestr("colab_repairs.json", json.dumps({"zero_shot": zs_repairs, "few_shot": fs_repairs}, indent=2))
    z.writestr("colab_results.json", json.dumps(summary, indent=2, default=str))
print("wrote colab_results.zip")
try:
    from google.colab import files
    files.download("colab_results.zip")
except ImportError:
    print("not running in Colab; the zip is in the working directory")
"""
        ),
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {NOTEBOOK_PATH.relative_to(ROOT)} ({NOTEBOOK_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
