# QLoRA on a 4GB laptop: support email → JSON

Fine-tune **Qwen2.5-1.5B-Instruct** with **QLoRA** (NF4 + LoRA adapters) so messy support mail becomes strict JSON. Built to run on an **RTX 3050 Ti 4GB** — the GPU constraint is the point.

This is not “I ran someone else’s notebook.” The training loop is in `src/train_qlora.py`. Eval is frozen **before** training.

## What you should be able to explain after this

| Term | What this repo actually does |
|---|---|
| Quantization | Frozen base weights stored as **NF4 4-bit** (`BitsAndBytesConfig`) |
| Double quant | Nested quantization of the quantization constants (QLoRA paper) |
| LoRA | Train tiny `A`/`B` matrices on attention + MLP projections |
| QLoRA | LoRA **on top of** that 4-bit base, so 1.5B fits in 4GB |
| SFT | Next-token loss **only on the assistant JSON**, not the email |

## Results (n = 50 frozen test, Qwen2.5-1.5B-Instruct, 4-bit)

Trained with QLoRA (NF4). Eval in `results/metrics.json`.

| Setup | JSON valid | Exact field match | Category | Priority | Sentiment | needs_human |
|---|---|---|---|---|---|---|
| Base 4-bit, 0-shot | 96% | **2%** | 52% | **18%** | 52% | 64% |
| Base 4-bit, 2-shot | 100% | **2%** | 62% | 34% | 54% | 70% |
| **QLoRA adapter, 4-bit** | 100% | **98%** | 100% | **100%** | 98% | 100% |

What this actually says:

- The base model already knew **JSON**. Fine-tuning was not a formatting trick.
- Few-shot almost did not move **exact match** (still 2%). Extra examples in the prompt were not enough to learn the priority rubric.
- QLoRA is where **labels** jumped, especially priority (18% → 100%).

Caveat: the data is **synthetic paraphrases** of a small template bank. 98% is “the adapter learned this task,” not “this is production ticket routing.” Next: real tickets and a split that holds out whole templates.

## VRAM math (screenshot this)

```powershell
python src/vram_math.py
```

On 4GB: full FT of 1.5B does not fit. LoRA on fp16 1.5B is already at the ceiling. QLoRA is how training happens at all. 7B/8B QLoRA → use `notebooks/colab_qlora.ipynb`.

## Setup (Windows)

Python **3.12** (3.13 is too new for bitsandbytes). CUDA PyTorch, then the rest:

```powershell
cd C:\Users\omkar\OneDrive\Desktop\FineTune\qlora-json-tickets
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), torch.cuda.get_device_name(0)"
```

If `torch.cuda.is_available()` is False, you still have the CPU wheel. Uninstall torch and install from the `cu124` index again.

## Run

```powershell
python src/generate_dataset.py
python src/train_qlora.py
python src/eval.py
python src/infer.py --email "YOU CHARGED ME TWICE. 240 yesterday and 240 today. I want a human."
```

First train downloads the 1.5B model (a few GB). Adapter writes to `outputs/qlora-adapter` (small; safe to commit if you want reviewers to skip training).

Smoke test (2 minutes, not a real run):

```powershell
python src/train_qlora.py --max-steps 8 --out outputs/smoke
```

## LinkedIn

Use `LINKEDIN.md` after eval. Post the metrics table + `nvidia-smi` during training + one `infer.py` before/after. Repo link in the first comment.

## Layout

```
src/generate_dataset.py  frozen synthetic tickets
src/vram_math.py         why 4GB forces QLoRA
src/train_qlora.py       visible QLoRA loop
src/eval.py              0-shot vs few-shot vs adapter
src/infer.py             demo one email
notebooks/colab_qlora.ipynb   same idea on a 7B if you rent a T4
```
