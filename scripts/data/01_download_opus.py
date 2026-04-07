"""
Download Chinese-Russian parallel corpora from OPUS.

Sources:
  - CCMatrix: LASER-scored high-quality web pairs (primary)
  - WikiMatrix: Wikipedia-based pairs (for general fluency regularization)

Output: data/raw/{corpus}/zh_ru.jsonl
"""

import argparse
import json
import os
from pathlib import Path

from opustools import OpusRead
from tqdm import tqdm


CORPORA = {
    "CCMatrix": {
        "min_score": 1.06,   # LASER score threshold; below this is typically noise
        "max_pairs": 2_000_000,
    },
    "WikiMatrix": {
        "min_score": 1.04,
        "max_pairs": 300_000,
    },
}

RAW_DIR = Path("data/raw")


def download_corpus(corpus_name: str, min_score: float, max_pairs: int) -> None:
    out_dir = RAW_DIR / corpus_name.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "zh_ru.jsonl"

    if out_path.exists():
        print(f"[{corpus_name}] Already exists at {out_path}, skipping download.")
        return

    print(f"[{corpus_name}] Starting download (max {max_pairs:,} pairs, score >= {min_score}) ...")

    reader = OpusRead(
        corpus=corpus_name,
        source="zh",
        target="ru",
        download_dir=str(RAW_DIR / corpus_name.lower() / "raw_xml"),
        suppress_prompts=True,
        attribute="score",          # CCMatrix embeds LASER score in the XML
        threshold=min_score,
        write_mode="moses",
        leave_non_alignments_out=True,
    )

    count = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for pair in tqdm(reader.read(), desc=corpus_name, unit="pairs"):
            if count >= max_pairs:
                break
            src, tgt = pair
            if src and tgt:
                fout.write(json.dumps({"zh": src.strip(), "ru": tgt.strip(),
                                       "corpus": corpus_name}, ensure_ascii=False) + "\n")
                count += 1

    print(f"[{corpus_name}] Saved {count:,} pairs to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Download zh-ru corpora from OPUS")
    parser.add_argument("--corpus", choices=list(CORPORA.keys()) + ["all"], default="all")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    targets = CORPORA.keys() if args.corpus == "all" else [args.corpus]
    for name in targets:
        cfg = CORPORA[name]
        download_corpus(name, cfg["min_score"], cfg["max_pairs"])


if __name__ == "__main__":
    main()
