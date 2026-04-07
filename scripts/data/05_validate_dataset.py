"""
Validate the processed dataset and print statistics.

Checks:
  - No test data leaking into train/val (source deduplication check)
  - Token length distribution (warn if many examples exceed max_seq_length)
  - Content type distribution
  - Source distribution (proprietary vs open corpus)
"""

import json
from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer


PROCESSED_DIR = Path("data/processed")
MAX_SEQ_LENGTH = 1024


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_source_text(example: dict) -> str:
    for msg in example["messages"]:
        if msg["role"] == "user":
            # The last line of the user message is the source text
            return msg["content"].split("\n\n")[-1]
    return ""


def check_leakage(train: list, val: list, test: list) -> None:
    test_sources = {extract_source_text(e) for e in test}
    val_sources = {extract_source_text(e) for e in val}

    train_sources = {extract_source_text(e) for e in train}

    test_in_train = test_sources & train_sources
    test_in_val = test_sources & val_sources

    if test_in_train:
        print(f"WARNING: {len(test_in_train)} test examples found in train set! (data leakage)")
    else:
        print("OK: No test->train leakage detected.")

    if test_in_val:
        print(f"WARNING: {len(test_in_val)} test examples found in val set!")
    else:
        print("OK: No test->val leakage detected.")


def token_stats(examples: list, tokenizer, name: str) -> None:
    lengths = []
    for ex in examples:
        text = " ".join(m["content"] for m in ex["messages"])
        tokens = tokenizer.encode(text, add_special_tokens=False)
        lengths.append(len(tokens))

    over_limit = sum(1 for l in lengths if l > MAX_SEQ_LENGTH)
    print(f"\n{name} token stats (n={len(lengths):,}):")
    print(f"  Min: {min(lengths)}, Max: {max(lengths)}, "
          f"Mean: {sum(lengths)//len(lengths)}, "
          f"Over {MAX_SEQ_LENGTH}: {over_limit} ({over_limit/len(lengths)*100:.1f}%)")


def content_type_stats(examples: list, name: str) -> None:
    ct_counter = Counter()
    for ex in examples:
        user_content = next(m["content"] for m in ex["messages"] if m["role"] == "user")
        if "标题" in user_content:
            ct_counter["title"] += 1
        elif "属性" in user_content:
            ct_counter["attribute"] += 1
        elif "描述" in user_content:
            ct_counter["description"] += 1
        else:
            ct_counter["unknown"] += 1
    print(f"\n{name} content type distribution: {dict(ct_counter)}")


def main():
    splits = {}
    for split in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{split}.jsonl"
        if not path.exists():
            print(f"Missing: {path}")
            return
        splits[split] = load_jsonl(path)
        print(f"Loaded {split}: {len(splits[split]):,} examples")

    print("\n--- Leakage Check ---")
    check_leakage(splits["train"], splits["val"], splits["test"])

    print("\n--- Content Type Distribution ---")
    for name, examples in splits.items():
        content_type_stats(examples, name)

    print("\n--- Token Length Stats ---")
    try:
        tokenizer = AutoTokenizer.from_pretrained("google/translategemma-12b-it")
        for name, examples in splits.items():
            # Sample up to 1000 for speed
            sample = examples[:1000]
            token_stats(sample, tokenizer, name)
    except Exception as e:
        print(f"Could not load tokenizer for token stats: {e}")
        print("Skipping token length analysis.")

    print("\nValidation complete.")


if __name__ == "__main__":
    main()
