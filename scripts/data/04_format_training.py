"""
Convert parallel pairs into TranslateGemma instruction-tuning format.

Blending strategy:
  - Proprietary pairs:    50% (upsampled to hit target ratio)
  - CCMatrix filtered:    35%
  - WikiMatrix filtered:  15%

Output: data/processed/train.jsonl, val.jsonl, test.jsonl

The test set is drawn exclusively from proprietary data to ensure
evaluation reflects real business use cases.
"""

import json
import random
from pathlib import Path

from tqdm import tqdm


SYSTEM_PROMPT = (
    "你是一名专业的跨境电商中俄翻译，专注于运动鞋、服饰、配件、美妆类目。翻译要求：\n"
    "- 使用自然的俄语电商表达风格\n"
    "- 品牌名保留原始拼写（Nike、Adidas 等，不要转写为西里尔字母）\n"
    "- 尺码、颜色等属性用俄语电商规范翻译\n"
    "- 商品标题应简洁，便于用户快速浏览\n"
    "- 商品描述保持原文的卖点聚焦风格\n"
    "- 严禁添加原文中不存在的信息"
)

PROCESSED_DIR = Path("data/processed")
RAW_DIR = Path("data/raw")
PROPRIETARY_PATH = Path("data/proprietary/zh_ru_pairs.jsonl")

# Blend ratios
BLEND = {
    "proprietary": 0.50,
    "ccmatrix": 0.35,
    "wikimatrix": 0.15,
}

# val/test size (absolute counts, rest goes to train)
VAL_SIZE = 500
TEST_SIZE = 500   # exclusively from proprietary


def build_user_message(zh: str, content_type: str, attr_name: str = "") -> str:
    if content_type == "title":
        return f"将以下商品标题从中文翻译为俄语：\n\n{zh}"
    elif content_type == "attribute":
        label = f"（{attr_name}）" if attr_name else ""
        return f"将以下商品属性{label}从中文翻译为俄语：\n\n{zh}"
    else:
        return f"将以下商品描述从中文翻译为俄语：\n\n{zh}"


def to_chat_example(record: dict) -> dict:
    content_type = record.get("content_type", "title")
    attr_name = record.get("attr_name", "")
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_user_message(record["zh"], content_type, attr_name)},
            {"role": "assistant", "content": record["ru"]},
        ]
    }


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_with_upsample(records: list[dict], target_n: int, seed: int = 42) -> list[dict]:
    """Sample target_n items from records, repeating if needed (upsample)."""
    rng = random.Random(seed)
    if len(records) >= target_n:
        return rng.sample(records, target_n)
    # Upsample by repeating and sampling
    multiplied = records * (target_n // len(records) + 1)
    return rng.sample(multiplied, target_n)


def main():
    random.seed(42)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Load proprietary data
    proprietary = load_jsonl(PROPRIETARY_PATH)
    if not proprietary:
        print("WARNING: No proprietary data found. Run 03_mine_proprietary.py first.")
        print("Proceeding with open-corpus data only.")

    # Load open-corpus data
    ccmatrix_path = RAW_DIR / "ccmatrix" / "zh_ru_filtered.jsonl"
    wikimatrix_path = RAW_DIR / "wikimatrix" / "zh_ru_filtered.jsonl"
    ccmatrix = load_jsonl(ccmatrix_path)
    wikimatrix = load_jsonl(wikimatrix_path)

    # Infer content_type for open-corpus pairs (heuristic by length)
    for record in ccmatrix + wikimatrix:
        if "content_type" not in record:
            n = len(record["zh"])
            record["content_type"] = "attribute" if n <= 30 else ("title" if n <= 80 else "description")

    # Reserve test set from proprietary only
    random.shuffle(proprietary)
    test_records = proprietary[:TEST_SIZE]
    remaining_proprietary = proprietary[TEST_SIZE:]

    # Build validation set (mix, dominated by proprietary)
    val_prop = remaining_proprietary[:VAL_SIZE // 2]
    val_open = (ccmatrix + wikimatrix)[:VAL_SIZE // 2]
    val_records = val_prop + val_open
    random.shuffle(val_records)

    remaining_proprietary = remaining_proprietary[VAL_SIZE // 2:]
    remaining_open = (ccmatrix + wikimatrix)[VAL_SIZE // 2:]

    # Build training set with target blend
    total_open = len(remaining_open)
    total_proprietary = len(remaining_proprietary)

    if total_open == 0 and total_proprietary == 0:
        print("ERROR: No data available. Exiting.")
        return

    # Determine target training size based on available data
    # If proprietary is 50%, target = proprietary / 0.5
    # If open corpus is 50%, target = open / 0.5
    target_from_proprietary = int(total_proprietary / BLEND["proprietary"]) if total_proprietary else 0
    target_from_open = int(total_open / (BLEND["ccmatrix"] + BLEND["wikimatrix"])) if total_open else 0
    total_train_target = min(target_from_proprietary, target_from_open) if (target_from_proprietary and target_from_open) else max(target_from_proprietary, target_from_open)

    n_proprietary = int(total_train_target * BLEND["proprietary"])
    n_ccmatrix = int(total_train_target * BLEND["ccmatrix"])
    n_wikimatrix = int(total_train_target * BLEND["wikimatrix"])

    train_proprietary = sample_with_upsample(remaining_proprietary, n_proprietary) if remaining_proprietary else []
    train_ccmatrix = sample_with_upsample(ccmatrix, n_ccmatrix) if ccmatrix else []
    train_wikimatrix = sample_with_upsample(wikimatrix, n_wikimatrix) if wikimatrix else []

    train_records = train_proprietary + train_ccmatrix + train_wikimatrix
    random.shuffle(train_records)

    # Write splits
    splits = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }

    for split_name, records in splits.items():
        out_path = PROCESSED_DIR / f"{split_name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as fout:
            for record in tqdm(records, desc=f"Writing {split_name}", unit="pairs"):
                example = to_chat_example(record)
                fout.write(json.dumps(example, ensure_ascii=False) + "\n")
        print(f"  {split_name}: {len(records):,} examples -> {out_path}")

    print("\nDataset preparation complete.")
    print(f"  Train: {len(train_records):,} | Val: {len(val_records):,} | Test: {len(test_records):,}")


if __name__ == "__main__":
    main()
