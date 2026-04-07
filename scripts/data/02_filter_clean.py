"""
Filter and clean raw parallel corpora.

Pipeline (applied in order):
  1. Length filter: source 5-200 chars, target 5-300 chars, ratio 0.4-4.0
  2. Language detection: langdetect 3-vote, reject mismatched pairs
  3. MinHash LSH deduplication on source side (Jaccard threshold 0.8)
  4. E-commerce keyword scoring and domain flagging

Input:  data/raw/{corpus}/zh_ru.jsonl
Output: data/raw/{corpus}/zh_ru_filtered.jsonl
        data/raw/combined_filtered.jsonl  (all corpora merged)
"""

import json
import re
from pathlib import Path
from collections import Counter

from datasketch import MinHash, MinHashLSH
from langdetect import detect_langs, LangDetectException
from tqdm import tqdm


RAW_DIR = Path("data/raw")

# E-commerce domain keyword lexicon for domain scoring
ECOMMERCE_KEYWORDS_ZH = {
    "运动鞋", "球鞋", "跑鞋", "篮球鞋", "休闲鞋", "板鞋", "帆布鞋",
    "服装", "上衣", "外套", "卫衣", "T恤", "连衣裙", "裤子", "裙子",
    "配件", "包包", "背包", "钱包", "手表", "墨镜", "帽子",
    "Nike", "Adidas", "New Balance", "Air Jordan", "Supreme", "Off-White",
    "颜色", "尺码", "尺寸", "材质", "品牌", "型号", "款式",
    "限定", "联名", "复刻", "正品", "潮牌",
}
ECOMMERCE_KEYWORDS_RU = {
    "кроссовки", "кеды", "кроссовок", "обувь", "ботинки", "кеда",
    "одежда", "толстовка", "куртка", "футболка", "платье", "брюки",
    "сумка", "рюкзак", "аксессуары", "часы", "очки", "шапка",
    "Nike", "Adidas", "Jordan", "бренд", "размер", "цвет", "модель",
    "лимитированный", "коллаборация", "оригинал",
}


def language_vote(text: str, expected_lang: str, n_votes: int = 3) -> bool:
    """Return True if majority vote confirms expected language."""
    votes = []
    for _ in range(n_votes):
        try:
            langs = detect_langs(text)
            top = langs[0]
            votes.append(top.lang == expected_lang and top.prob > 0.7)
        except LangDetectException:
            votes.append(False)
    return sum(votes) > n_votes // 2


def length_ok(zh: str, ru: str) -> bool:
    if not (5 <= len(zh) <= 200):
        return False
    if not (5 <= len(ru) <= 300):
        return False
    ratio = len(ru) / max(len(zh), 1)
    return 0.4 <= ratio <= 4.0


def has_ecommerce_domain(zh: str, ru: str) -> bool:
    zh_hit = any(kw in zh for kw in ECOMMERCE_KEYWORDS_ZH)
    ru_hit = any(kw.lower() in ru.lower() for kw in ECOMMERCE_KEYWORDS_RU)
    return zh_hit or ru_hit


def make_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    # Shingling on characters (3-grams) — better for CJK than word tokens
    shingles = {text[i:i+3] for i in range(len(text) - 2)}
    for s in shingles:
        m.update(s.encode("utf-8"))
    return m


def filter_corpus(in_path: Path, out_path: Path, lsh: MinHashLSH) -> dict:
    stats = Counter()
    written = 0

    with open(in_path, encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc=f"Filtering {in_path.parent.name}", unit="pairs"):
            stats["total"] += 1
            item = json.loads(line)
            zh, ru = item["zh"], item["ru"]

            if not length_ok(zh, ru):
                stats["length_filtered"] += 1
                continue

            if not language_vote(zh, "zh"):
                stats["lang_filtered_zh"] += 1
                continue

            if not language_vote(ru, "ru"):
                stats["lang_filtered_ru"] += 1
                continue

            mh = make_minhash(zh)
            if lsh.query(mh):
                stats["dedup_filtered"] += 1
                continue
            lsh.insert(str(stats["total"]), mh)

            item["domain_ecommerce"] = has_ecommerce_domain(zh, ru)
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
            stats["written"] += 1

    return dict(stats)


def main():
    # Shared LSH across all corpora for cross-corpus deduplication
    lsh = MinHashLSH(threshold=0.8, num_perm=128)

    combined_path = RAW_DIR / "combined_filtered.jsonl"
    combined_lines = []

    corpora = sorted(RAW_DIR.glob("*/zh_ru.jsonl"))
    if not corpora:
        print("No raw corpora found. Run 01_download_opus.py first.")
        return

    for in_path in corpora:
        out_path = in_path.parent / "zh_ru_filtered.jsonl"
        print(f"\nProcessing {in_path} ...")
        stats = filter_corpus(in_path, out_path, lsh)
        print(f"  Stats: {stats}")

        with open(out_path, encoding="utf-8") as f:
            combined_lines.extend(f.readlines())

    # Write combined file
    with open(combined_path, "w", encoding="utf-8") as fout:
        fout.writelines(combined_lines)

    print(f"\nCombined filtered corpus: {len(combined_lines):,} pairs -> {combined_path}")


if __name__ == "__main__":
    main()
