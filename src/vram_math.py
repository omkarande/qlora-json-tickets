"""Back-of-envelope VRAM so LoRA / QLoRA / quantization are not slogans.

These are heuristics, not a profiler. Run this, screenshot the table, then
compare to nvidia-smi during train and eval.
"""

from __future__ import annotations

# bytes / parameter (training)
# Full FT fp16: weights(2) + grads(4) + Adam m/v(8) ≈ 14–16
BYTES_FULL_FT = 16
# LoRA on fp16 base: weights(2) + activations/overhead; optimizer only on adapters
BYTES_LORA_BASE_FP16 = 2.5
# QLoRA: 4-bit weights (~0.5) + LoRA fp16 adapters + paged Adam + activations
BYTES_QLORA = 0.75
# Inference
BYTES_INFER = {"fp16": 2.0, "int8": 1.0, "int4": 0.5}


def gb(n_params: float, bytes_per: float, overhead_gb: float = 0.6) -> float:
    return (n_params * bytes_per) / (1024**3) + overhead_gb


def main() -> None:
    models = [
        ("Qwen2.5-1.5B (this repo default)", 1.5e9),
        ("Llama-3.2-3B", 3.2e9),
        ("Qwen2.5-7B / Llama-3.1-8B", 8.0e9),
    ]
    print("Your GPU: RTX 3050 Ti Laptop ~4.0 GB VRAM\n")
    print(f"{'Model':<36} {'Full FT':>8} {'LoRA fp16':>10} {'QLoRA 4bit':>11} {'Infer 4bit':>11}")
    print("-" * 80)
    for name, p in models:
        print(
            f"{name:<36} "
            f"{gb(p, BYTES_FULL_FT):>7.1f}G "
            f"{gb(p, BYTES_LORA_BASE_FP16):>9.1f}G "
            f"{gb(p, BYTES_QLORA):>10.1f}G "
            f"{gb(p, BYTES_INFER['int4'], 0.4):>10.1f}G"
        )
    print()
    print("Why this repo uses QLoRA on 1.5B:")
    print("  - Full fine-tune of 1.5B (~24G) does not fit.")
    print("  - LoRA on an fp16 1.5B base (~4.4G) is already at the 4G ceiling.")
    print("  - QLoRA keeps the frozen base in NF4 (4-bit) and trains small adapters.")
    print("  - 7B/8B QLoRA wants ~10-16G. Use Colab (notebooks/colab_qlora.ipynb) for that.")
    print()
    print("QLoRA paper tricks used in src/train_qlora.py:")
    print("  NF4 quantization, double (nested) quant, gradient checkpointing, 8-bit Adam.")


if __name__ == "__main__":
    main()
