import argparse
import os
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adknob.data import DEFAULT_DATASET, load_split
from adknob.modeling import add_control_tokens
from adknob.trainer import AdKnobCollator, AdKnobDPOTrainer, tokenize_pair

SEED = 42


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data", default=DEFAULT_DATASET, help="Hub repo id or local copy of MI-KnobSet")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, device_map="auto",
        attn_implementation="eager",
    )
    model.config.use_cache = False
    add_control_tokens(model, tokenizer, seed=SEED)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules="all-linear",
    ))
    model.print_trainable_parameters()

    dataset = load_split(args.data, "pairs", "train").shuffle(seed=SEED)
    dataset = dataset.map(lambda ex: tokenize_pair(ex, tokenizer), remove_columns=dataset.column_names,
                          num_proc=min(8, os.cpu_count() or 1))

    config = DPOConfig(
        output_dir=args.output_dir,
        beta=0.01,
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        num_train_epochs=5,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        optim="paged_adamw_32bit",
        bf16=True,
        max_length=1024,
        logging_steps=5,
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="none",
        seed=SEED,
    )
    trainer = AdKnobDPOTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=AdKnobCollator(pad_token_id=tokenizer.pad_token_id),
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
