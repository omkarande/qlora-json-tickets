I QLoRA-tuned Qwen2.5-1.5B so messy support email becomes strict JSON.

I did not post a loss curve. I posted a frozen test (n=50).

The surprise: the base model already produced valid JSON (96–100%).

What it failed at was the labels — especially priority (18% 0-shot, 34% with 2-shot). Exact match on all fields stayed at 2% even with few-shot.

Same base + QLoRA adapter (4-bit NF4):

• JSON valid 100%
• Exact field match 2% → 98%
• Priority 18% → 100%

So this was not “LoRA taught the model to speak JSON.” Prompting already did that. Fine-tuning taught the routing rubric that two extra examples in the prompt did not.

VRAM was the other constraint. Full FT of 1.5B is ~23GB. My laptop GPU is 4GB. QLoRA keeps the frozen base in 4-bit and trains ~1.2% of parameters. I ran the job on a Colab T4 for speed; the code is written so a 4GB card is the design point.

Honest limit: synthetic paraphrases, not real tickets. Next is a real labeled set and a check that general instruction-following did not collapse.

Repo in the first comment (training loop, eval, metrics.json).

If you work with LLM APIs all day: measure prompt vs few-shot vs adapter before you decide to fine-tune.
