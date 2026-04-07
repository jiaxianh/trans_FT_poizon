"""
Evaluate the fine-tuned model on the test set using BLEU and chrF metrics.

Primary metric: chrF (character n-gram F-score)
  - More appropriate for Russian than BLEU (morphologically rich language)
  - Rewards correct case inflections that BLEU penalizes

Auxiliary metric: BLEU
  - Industry-standard reference for MT comparisons

Expected scores on proprietary test set post fine-tuning:
  - chrF > 52
  - BLEU > 25

Usage:
    python scripts/evaluation/eval_bleu_chrf.py --model outputs/merged
    python scripts/evaluation/eval_bleu_chrf.py --model outputs/merged_awq --quantization awq
    python scripts/evaluation/eval_bleu_chrf.py --model google/translategemma-12b-it  # baseline
"""

import argparse
import json
from pathlib import Path

import sacrebleu
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch


TEST_FILE = "data/processed/test.jsonl"
SAMPLE_OUTPUT_FILE = "outputs/eval_samples.jsonl"
TEMPERATURE = 0.1    # Near-deterministic for evaluation reproducibility


def load_test_examples(path: str) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            examples.append(json.loads(line.strip()))
    return examples


def extract_system_and_user(example: dict) -> tuple[str, str]:
    system = next(m["content"] for m in example["messages"] if m["role"] == "system")
    user = next(m["content"] for m in example["messages"] if m["role"] == "user")
    return system, user


def extract_reference(example: dict) -> str:
    return next(m["content"] for m in example["messages"] if m["role"] == "assistant")


def generate_translations(model_path: str, examples: list[dict], quantization: str | None,
                           max_new_tokens: int = 512) -> list[str]:
    print(f"Loading model: {model_path} ...")

    load_kwargs = {"device_map": "auto", "torch_dtype": torch.bfloat16}
    if quantization == "awq":
        load_kwargs["quantization_config"] = None  # AWQ model is pre-quantized

    pipe = pipeline(
        "text-generation",
        model=model_path,
        tokenizer=model_path,
        **load_kwargs,
    )

    hypotheses = []
    for example in tqdm(examples, desc="Generating", unit="ex"):
        system, user = extract_system_and_user(example)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        output = pipe(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=TEMPERATURE,
            do_sample=False,    # Greedy for eval
        )
        hypothesis = output[0]["generated_text"][-1]["content"].strip()
        hypotheses.append(hypothesis)

    return hypotheses


def compute_metrics(hypotheses: list[str], references: list[str]) -> dict:
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2)  # chrF++

    return {
        "bleu": round(bleu.score, 2),
        "chrf": round(chrf.score, 2),
        "bleu_details": str(bleu),
        "chrf_details": str(chrf),
        "n_examples": len(hypotheses),
    }


def save_samples(examples: list[dict], hypotheses: list[str], references: list[str],
                 out_path: str, n: int = 50) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        for ex, hyp, ref in list(zip(examples, hypotheses, references))[:n]:
            _, user = extract_system_and_user(ex)
            source = user.split("\n\n")[-1]
            seg_chrf = sacrebleu.sentence_chrf(hyp, [ref]).score
            fout.write(json.dumps({
                "source": source,
                "reference": ref,
                "hypothesis": hyp,
                "chrf": round(seg_chrf, 2),
            }, ensure_ascii=False) + "\n")
    print(f"Saved {n} evaluation samples to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate translation quality")
    parser.add_argument("--model", default="outputs/merged")
    parser.add_argument("--test-file", default=TEST_FILE)
    parser.add_argument("--quantization", default=None, choices=["awq", None])
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Limit evaluation to first N examples (for quick checks)")
    parser.add_argument("--samples-out", default=SAMPLE_OUTPUT_FILE)
    args = parser.parse_args()

    examples = load_test_examples(args.test_file)
    if args.max_examples:
        examples = examples[:args.max_examples]
    print(f"Evaluating on {len(examples)} test examples ...")

    references = [extract_reference(ex) for ex in examples]
    hypotheses = generate_translations(args.model, examples, args.quantization)

    metrics = compute_metrics(hypotheses, references)

    print("\n=== Evaluation Results ===")
    print(f"  chrF++: {metrics['chrf']}  (target: >52)")
    print(f"  BLEU:   {metrics['bleu']}  (target: >25)")
    print(f"  N:      {metrics['n_examples']}")
    print(f"\nDetails:")
    print(f"  {metrics['chrf_details']}")
    print(f"  {metrics['bleu_details']}")

    save_samples(examples, hypotheses, references, args.samples_out)

    # Save full metrics to file
    metrics_path = Path(args.model) / "eval_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
