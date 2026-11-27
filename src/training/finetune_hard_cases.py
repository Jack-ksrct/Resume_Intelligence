"""Continue training a copy of an existing LoRA adapter on the hard cases.

The original adapter is only read. The result is a separate adapter directory.
This is an intentional overfit: after this run the 25-case suite is a training
set and can no longer be described as a held-out benchmark.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

from .lora_config import get_lora_config

CONFIG = Path("config/training_hard_cases.yaml")


class EpochLog(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            print(json.dumps({"step": state.global_step, **logs}, sort_keys=True), flush=True)


def main(config_path=CONFIG):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to claim QLoRA training.")
    torch.manual_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()

    source = Path(config["source_adapter"])
    output = Path(config["output_dir"])
    if not source.exists():
        raise FileNotFoundError(f"Source adapter not found: {source}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output}")

    base_dir = config["base_model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        device_map="auto",
        dtype=torch.float16,
        quantization_config=quantization,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(model, str(source), is_trainable=True)
    model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={
            "train": config["train_file"],
            "validation": config["validation_file"],
        },
    )

    def render(row):
        messages = [dict(message) for message in row["messages"]]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {
            "text": text,
            "token_count": len(tokenizer(text, add_special_tokens=False)["input_ids"]),
        }

    dataset = dataset.map(render, remove_columns=dataset["train"].column_names)
    dropped = {
        split: len(dataset[split]) - len(
            dataset[split].filter(lambda row: row["token_count"] <= config["max_seq_length"])
        )
        for split in dataset
    }
    dataset = dataset.filter(lambda row: row["token_count"] <= config["max_seq_length"])
    dataset = dataset.remove_columns("token_count")
    if len(dataset["train"]) == 0 or len(dataset["validation"]) == 0:
        raise ValueError("Sequence filter removed all hard-case rows.")

    arguments = SFTConfig(
        output_dir=config["checkpoint_dir"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"],
        logging_steps=config["logging_steps"],
        save_strategy="no",
        eval_strategy="no",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=config.get("optimizer", "paged_adamw_8bit"),
        fp16=False,
        bf16=False,
        max_length=config["max_seq_length"],
        dataset_text_field="text",
        packing=False,
        report_to="none",
        seed=config["seed"],
    )
    trainer = SFTTrainer(
        model=model,
        args=arguments,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        callbacks=[EpochLog()],
    )
    started = time.time()
    result = trainer.train()
    metrics = trainer.evaluate()
    elapsed = time.time() - started

    output.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output))
    tokenizer.save_pretrained(str(output))

    record = {
        "source_adapter": str(source),
        "output_dir": str(output),
        "train_file": config["train_file"],
        "validation_file": config["validation_file"],
        "train_examples": len(dataset["train"]),
        "validation_examples": len(dataset["validation"]),
        "sequence_filter_dropped": dropped,
        "epochs": config["epochs"],
        "train_metrics": result.metrics,
        "validation_metrics": metrics,
        "elapsed_seconds": elapsed,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1048576,
        "warning": "The 25 hard cases were used for training; this suite is no longer held out.",
    }
    results_path = Path(config["results_path"])
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
