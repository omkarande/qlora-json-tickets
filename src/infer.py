"""One-off inference for demos and LinkedIn screenshots."""

from __future__ import annotations

import argparse

import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_dataset import SYSTEM


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", default="outputs/qlora-adapter")
    p.add_argument("--email", required=True)
    p.add_argument("--no-adapter", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    if not args.no_adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": args.email},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    print(tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True))


if __name__ == "__main__":
    main()
