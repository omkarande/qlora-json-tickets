"""Frozen-test comparison: base 0-shot vs base few-shot vs QLoRA adapter.

Run this BEFORE you rewrite the prompt or retrain. The test file is the contract.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

FEWSHOT = [
    (
        "YOU CHARGED ME TWICE. $240 yesterday and $240 again today. I want a refund NOW and I want to talk to a real person, not a bot.",
        '{"category":"billing","priority":"P0","sentiment":"angry","needs_human":true,"summary":"Customer charged twice and wants a refund and a human."}',
    ),
    (
        "tiny thing: settings page says 'Recieve emails' — missing i. Love the new layout though!",
        '{"category":"bug","priority":"P3","sentiment":"positive","needs_human":false,"summary":"Minor UI typo on the settings page."}',
    ),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", default="outputs/qlora-adapter")
    p.add_argument("--test", default="data/test.jsonl")
    p.add_argument("--out", default="results/metrics.json")
    p.add_argument("--max-new", type=int, default=160)
    p.add_argument("--limit", type=int, default=0, help="0 = all test rows")
    return p.parse_args()


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def parse_obj(text: str) -> dict | None:
    m = JSON_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


def load_model(base: str, adapter: str | None):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        base,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


@torch.inference_mode()
def generate(tok, model, messages: list[dict], max_new: int) -> str:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    gen = out[0, enc["input_ids"].shape[1] :]
    return tok.decode(gen, skip_special_tokens=True)


def score(rows: list[dict], tok, model, mode: str, max_new: int) -> dict:
    fields = ["category", "priority", "sentiment", "needs_human"]
    n = len(rows)
    valid = 0
    hits = {k: 0 for k in fields}
    exact = 0
    for row in tqdm(rows, desc=mode):
        gold = row["label"]
        user = row["messages"][1]["content"]
        system = row["messages"][0]["content"]
        msgs = [{"role": "system", "content": system}]
        if mode == "fewshot":
            for u, a in FEWSHOT:
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
        msgs.append({"role": "user", "content": user})
        text = generate(tok, model, msgs, max_new)
        pred = parse_obj(text)
        if pred is None:
            continue
        valid += 1
        ok = True
        for k in fields:
            if pred.get(k) == gold.get(k):
                hits[k] += 1
            else:
                ok = False
        if ok:
            exact += 1
    return {
        "n": n,
        "json_valid": round(valid / n, 4),
        "exact_fields": round(exact / n, 4),
        **{f"acc_{k}": round(hits[k] / n, 4) for k in fields},
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not visible. See README.")
    rows = load_jsonl(args.test)
    if args.limit:
        rows = rows[: args.limit]

    print("Loading base 4-bit…")
    tok, base = load_model(args.model, None)
    zero = score(rows, tok, base, "zeroshot", args.max_new)
    few = score(rows, tok, base, "fewshot", args.max_new)
    del base
    torch.cuda.empty_cache()

    adapter_path = Path(args.adapter)
    adapter_metrics = None
    if adapter_path.exists():
        print("Loading QLoRA adapter…")
        tok, tuned = load_model(args.model, str(adapter_path))
        adapter_metrics = score(rows, tok, tuned, "qlora", args.max_new)
    else:
        print(f"No adapter at {adapter_path} — skipping QLoRA column.")

    report = {
        "model": args.model,
        "test": args.test,
        "n": len(rows),
        "base_zeroshot_4bit": zero,
        "base_fewshot_4bit": few,
        "qlora_4bit": adapter_metrics,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")
    print("Paste the three columns into README / LinkedIn. Do not round after the fact.")


if __name__ == "__main__":
    main()
