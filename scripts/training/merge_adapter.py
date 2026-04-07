"""
Merge the trained LoRA adapter into the base model and optionally quantize with AWQ.

Steps:
  1. Load base model + LoRA adapter (from outputs/adapter)
  2. Merge and save as bf16 (outputs/merged) for vLLM serving
  3. Optionally apply AWQ 4-bit quantization (outputs/merged_awq) for
     higher throughput on RTX 4090

Usage:
    python scripts/training/merge_adapter.py
    python scripts/training/merge_adapter.py --no-awq   # skip quantization
"""

import argparse
from pathlib import Path

from unsloth import FastLanguageModel


ADAPTER_PATH = "outputs/adapter"
MERGED_PATH = "outputs/merged"
MERGED_AWQ_PATH = "outputs/merged_awq"
MAX_SEQ_LENGTH = 1024


def merge_model(adapter_path: str, output_path: str) -> None:
    print(f"Loading adapter from {adapter_path} ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_path,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    print(f"Merging and saving bf16 model to {output_path} ...")
    model.save_pretrained_merged(
        output_path,
        tokenizer,
        save_method="merged_16bit",
    )
    print(f"Merged model saved: {output_path}")


def quantize_awq(merged_path: str, awq_output_path: str) -> None:
    """
    Apply AWQ 4-bit quantization to the merged model.
    Reduces ~24GB bf16 -> ~8GB, increases vLLM throughput ~40%.
    """
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError:
        print("autoawq not installed. Run: pip install autoawq")
        print("Skipping AWQ quantization.")
        return

    print(f"Loading merged model for AWQ quantization ...")
    model = AutoAWQForCausalLM.from_pretrained(merged_path, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(merged_path)

    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",   # GEMM is faster than GEMV for batch inference
    }

    print("Running AWQ calibration and quantization (this may take 20-30 minutes) ...")
    model.quantize(tokenizer, quant_config=quant_config)

    model.save_quantized(awq_output_path)
    tokenizer.save_pretrained(awq_output_path)
    print(f"AWQ quantized model saved: {awq_output_path}")


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter and optionally quantize")
    parser.add_argument("--adapter", default=ADAPTER_PATH)
    parser.add_argument("--output", default=MERGED_PATH)
    parser.add_argument("--awq-output", default=MERGED_AWQ_PATH)
    parser.add_argument("--no-awq", action="store_true", help="Skip AWQ quantization")
    args = parser.parse_args()

    if not Path(args.adapter).exists():
        print(f"Adapter not found at {args.adapter}. Run train.py first.")
        return

    merge_model(args.adapter, args.output)

    if not args.no_awq:
        quantize_awq(args.output, args.awq_output)
        print(f"\nRecommended vLLM serving command:")
        print(f"  python -m vllm.entrypoints.openai.api_server \\")
        print(f"    --model {args.awq_output} \\")
        print(f"    --quantization awq \\")
        print(f"    --max-model-len {MAX_SEQ_LENGTH} \\")
        print(f"    --gpu-memory-utilization 0.90")
    else:
        print(f"\nRecommended vLLM serving command (bf16):")
        print(f"  python -m vllm.entrypoints.openai.api_server \\")
        print(f"    --model {args.output} \\")
        print(f"    --dtype bfloat16 \\")
        print(f"    --max-model-len {MAX_SEQ_LENGTH}")


if __name__ == "__main__":
    main()
