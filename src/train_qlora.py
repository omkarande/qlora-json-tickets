"""QLoRA SFT with a visible training loop (not a magic Trainer one-liner).

What this file is meant to prove you understand:
  - 4-bit NF4 + double quant  = Q in QLoRA (frozen quantized base)
  - LoRA adapters             = the only trainable params
  - loss only on assistant tokens
  - grad checkpoint + accum   = how 4GB can train at all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


IGNORE = -100


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--train", default="data/train.jsonl")
    p.add_argument("--val", default="data/val.jsonl")
    p.add_argument("--out", default="outputs/qlora-adapter")
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=0, help="0 = one full epoch pass * epochs")
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def mask_assistant(tokenizer, messages: list[dict], max_len: int) -> dict[str, torch.Tensor]:
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
    )["input_ids"]
    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
    )["input_ids"]
    labels = list(full_ids)
    cut = min(len(prompt_ids), len(labels))
    for i in range(cut):
        labels[i] = IGNORE
    if all(x == IGNORE for x in labels):
        labels = list(full_ids)
    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def collate(features: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(f["input_ids"].size(0) for f in features)
    b = len(features)
    input_ids = torch.full((b, max_len), pad_id, dtype=torch.long)
    labels = torch.full((b, max_len), IGNORE, dtype=torch.long)
    attn = torch.zeros((b, max_len), dtype=torch.long)
    for i, f in enumerate(features):
        n = f["input_ids"].size(0)
        input_ids[i, :n] = f["input_ids"]
        labels[i, :n] = f["labels"]
        attn[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not visible. Create the Python 3.12 venv and install "
            "torch from the cu124 index (see README). CPU will not QLoRA this."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    raw = load_dataset("json", data_files={"train": args.train, "val": args.val})

    def to_tensors(example):
        enc = mask_assistant(tokenizer, example["messages"], args.max_seq_len)
        return {
            "input_ids": enc["input_ids"].tolist(),
            "labels": enc["labels"].tolist(),
        }

    train_ds = raw["train"].map(to_tensors, remove_columns=raw["train"].column_names)

    def as_tensors(xs):
        return [
            {
                "input_ids": torch.tensor(x["input_ids"], dtype=torch.long),
                "labels": torch.tensor(x["labels"], dtype=torch.long),
            }
            for x in xs
        ]

    device = next(model.parameters()).device

    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda xs: collate(as_tensors(xs), tokenizer.pad_token_id),
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb_optim

        optimizer = bnb_optim.optim.PagedAdamW8bit(trainable, lr=args.lr)
        print("Optimizer: PagedAdamW8bit (QLoRA-style)")
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr)
        print("Optimizer: AdamW (bitsandbytes 8-bit Adam not available)")

    model.train()
    step = 0
    optimizer.zero_grad(set_to_none=True)
    running = 0.0
    max_steps = args.max_steps or (len(loader) * args.epochs)

    pbar = tqdm(total=max_steps, desc="qlora")
    for epoch in range(args.epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running += loss.item()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            pbar.set_postfix(epoch=epoch, loss=f"{running / max(1, step / args.grad_accum):.4f}")
            pbar.update(1)
            if step >= max_steps:
                break
        if step >= max_steps:
            break
    pbar.close()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {
        "base_model": args.model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_seq_len": args.max_seq_len,
        "steps": step,
        "quantization": "nf4-double-quant",
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved adapter -> {out}")


if __name__ == "__main__":
    main()
