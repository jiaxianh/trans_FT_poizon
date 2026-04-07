"""
Extract Chinese-Russian translation pairs from internal proprietary data.

Supports input formats:
  - Excel (.xlsx): expects columns zh_col and ru_col (configurable)
  - CSV (.csv): same column convention
  - JSONL (.jsonl): expects {"zh": ..., "ru": ...} per line

Output: data/proprietary/zh_ru_pairs.jsonl
        (tagged with source=proprietary for upsampling in training)

Usage:
    python scripts/data/03_mine_proprietary.py \
        --input data/proprietary/raw/ \
        --zh-col "中文" \
        --ru-col "俄文"
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm


OUT_PATH = Path("data/proprietary/zh_ru_pairs.jsonl")


def read_excel_or_csv(file_path: Path, zh_col: str, ru_col: str) -> list[dict]:
    if file_path.suffix == ".xlsx":
        df = pd.read_excel(file_path, engine="openpyxl")
    else:
        df = pd.read_csv(file_path)

    if zh_col not in df.columns or ru_col not in df.columns:
        available = list(df.columns)
        raise ValueError(
            f"Columns '{zh_col}' or '{ru_col}' not found in {file_path}.\n"
            f"Available columns: {available}"
        )

    pairs = []
    for _, row in df.iterrows():
        zh = str(row[zh_col]).strip() if pd.notna(row[zh_col]) else ""
        ru = str(row[ru_col]).strip() if pd.notna(row[ru_col]) else ""
        if zh and ru and zh != "nan" and ru != "nan":
            pairs.append({"zh": zh, "ru": ru})
    return pairs


def read_jsonl(file_path: Path) -> list[dict]:
    pairs = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            if item.get("zh") and item.get("ru"):
                pairs.append({"zh": item["zh"], "ru": item["ru"]})
    return pairs


def infer_content_type(zh: str) -> str:
    """Heuristic: classify by length into title / attribute / description."""
    length = len(zh)
    if length <= 30:
        return "attribute"
    elif length <= 80:
        return "title"
    else:
        return "description"


def main():
    parser = argparse.ArgumentParser(description="Mine proprietary zh-ru translation pairs")
    parser.add_argument("--input", type=Path, default=Path("data/proprietary/raw"),
                        help="Directory containing source files")
    parser.add_argument("--zh-col", default="中文", help="Chinese column name in Excel/CSV")
    parser.add_argument("--ru-col", default="俄文", help="Russian column name in Excel/CSV")
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Input directory {args.input} does not exist.")
        print("Please place your internal translation files there and re-run.")
        return

    all_pairs = []
    source_files = list(args.input.glob("**/*.xlsx")) + \
                   list(args.input.glob("**/*.csv")) + \
                   list(args.input.glob("**/*.jsonl"))

    if not source_files:
        print(f"No .xlsx / .csv / .jsonl files found in {args.input}")
        return

    for fp in tqdm(source_files, desc="Reading files"):
        try:
            if fp.suffix == ".jsonl":
                pairs = read_jsonl(fp)
            else:
                pairs = read_excel_or_csv(fp, args.zh_col, args.ru_col)
            print(f"  {fp.name}: {len(pairs)} pairs")
            all_pairs.extend(pairs)
        except Exception as e:
            print(f"  WARNING: Failed to read {fp}: {e}")

    # Deduplicate by source
    seen = set()
    deduped = []
    for pair in all_pairs:
        key = pair["zh"]
        if key not in seen:
            seen.add(key)
            deduped.append(pair)

    # Tag with metadata for training pipeline
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fout:
        for pair in deduped:
            record = {
                "zh": pair["zh"],
                "ru": pair["ru"],
                "source": "proprietary",
                "domain_ecommerce": True,
                "content_type": infer_content_type(pair["zh"]),
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nExtracted {len(deduped):,} unique pairs -> {args.output}")


if __name__ == "__main__":
    main()
