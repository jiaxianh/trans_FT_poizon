"""
QLoRA fine-tuning of TranslateGemma 12B using Unsloth + TRL SFTTrainer.

Hardware: RTX 4090 24GB (single GPU)
Estimated training time: ~6-8 hours for ~500K examples, 3 epochs

Usage:
    python scripts/training/train.py
    python scripts/training/train.py --config configs/training_config.yaml
    python scripts/training/train.py --smoke-test   # 5000 examples, 1 epoch
"""

import argparse
from pathlib import Path

import yaml
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_training_args(cfg: dict, smoke_test: bool) -> TrainingArguments:
    # Keys in training_config.yaml that are not TrainingArguments fields
    exclude = {"base_model", "model_dtype", "load_in_4bit", "train_file",
               "val_file", "max_seq_length"}
    args_dict = {k: v for k, v in cfg.items() if k not in exclude}

    if smoke_test:
        args_dict.update({
            "num_train_epochs": 1,
            "max_steps": 100,
            "eval_steps": 50,
            "save_steps": 50,
            "logging_steps": 10,
            "output_dir": "outputs/smoke_test",
        })

    return TrainingArguments(**args_dict)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune TranslateGemma with QLoRA")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--lora-config", default="configs/lora_config.yaml")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run with 5000 examples for pipeline validation")
    args = parser.parse_args()

    train_cfg = load_config(args.config)
    lora_cfg = load_config(args.lora_config)

    print(f"Loading base model: {train_cfg['base_model']}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=train_cfg["base_model"],
        max_seq_length=train_cfg["max_seq_length"],
        dtype=None,           # Auto: bf16 on Ampere+
        load_in_4bit=train_cfg["load_in_4bit"],
    )

    print(f"Applying LoRA (r={lora_cfg['r']}, alpha={lora_cfg['lora_alpha']}) ...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        target_modules=lora_cfg["target_modules"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        use_gradient_checkpointing=lora_cfg["use_gradient_checkpointing"],
        random_state=lora_cfg["random_state"],
        use_rslora=lora_cfg["use_rslora"],
    )

    # Load dataset
    data_files = {
        "train": train_cfg["train_file"],
        "validation": train_cfg["val_file"],
    }
    dataset = load_dataset("json", data_files=data_files)

    if args.smoke_test:
        dataset["train"] = dataset["train"].select(range(min(5000, len(dataset["train"]))))
        dataset["validation"] = dataset["validation"].select(range(min(100, len(dataset["validation"]))))
        print(f"Smoke test mode: {len(dataset['train'])} train, {len(dataset['validation'])} val examples")
    else:
        print(f"Full training: {len(dataset['train']):,} train, {len(dataset['validation']):,} val examples")

    training_args = get_training_args(train_cfg, args.smoke_test)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        max_seq_length=train_cfg["max_seq_length"],
        dataset_num_proc=4,
        # packing=False: translation examples have variable lengths and paired
        # source-target structure that should not be mixed across examples
        packing=False,
        args=training_args,
    )

    print("Starting training ...")
    trainer_stats = trainer.train()

    print(f"\nTraining complete.")
    print(f"  Runtime: {trainer_stats.metrics.get('train_runtime', 0):.0f}s")
    print(f"  Samples/s: {trainer_stats.metrics.get('train_samples_per_second', 0):.1f}")

    output_dir = training_args.output_dir
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nAdapter saved to: {output_dir}")


if __name__ == "__main__":
    main()
