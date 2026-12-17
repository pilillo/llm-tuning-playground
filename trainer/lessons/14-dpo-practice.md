# DPO in practice: beta, learning rate, SFT first, good pairs

**Why it matters:** DPO is sensitive to a few settings and very sensitive to its data. Small mistakes either do nothing or quietly degrade the model.

## Beta
`beta` (β, TRL default **0.1**) controls how far the policy may move from the reference: **higher β means less deviation**. Lower β lets the model drift further to satisfy the preferences. Typical values are 0.01–0.5. If the model degrades, raise β. If nothing changes, lower it, or check the learning rate.

## Learning rate: small
DPO needs much smaller learning rates than SFT. TRL suggests about 5e-7 for full fine-tuning and **5e-6 with LoRA**. The playground's `dpo-qwen1.5b-lora.yaml` uses 5.0e-6 with β = 0.1. An SFT-sized LoRA rate (2e-4) on DPO typically overshoots and wrecks the model.

## SFT first, then DPO
DPO refines a model that already roughly does the task. The standard recipe:

```
uv run pg-sft configs/sft-qwen1.5b-lora.yaml
uv run pg-dpo configs/dpo-qwen1.5b-lora.yaml --set dpo.init_adapter=runs/sft-qwen1.5b
```

With `init_adapter`, the playground **merges the SFT adapter into the base weights** and trains a **fresh LoRA adapter** on top. So the DPO **reference model is the SFT model**, and in `pg-eval` "before" means the SFT model. With 4-bit quantization, merging isn't possible, so the SFT adapter itself keeps training.

## What makes a good pair
- **Same prompt**, two answers that differ in the property you care about (correctness, tone, format), not in random noise.
- Rejected answers that look like the model's **own typical mistakes**. The playground's `toy-json-pref` uses realistic near-misses: JSON wrapped in prose and code fences, age as a string, a `job` key instead of `occupation`, a prefix like `JSON:`, or a plain sentence.
- **Consistent labels.** Noisy or contradictory preferences cap what DPO can learn.
- Watch for **length bias**: if chosen answers are systematically longer, DPO can learn "longer is better".

## Datasets
`ultrafeedback` (`trl-lib/ultrafeedback_binarized`) is a standard general-purpose preference set. For your own data, write `{"prompt", "chosen", "rejected"}` JSONL. Values can be strings or message lists.

## Variants you'll see named
TRL's `loss_type` defaults to `"sigmoid"` (the original DPO loss). Alternatives include `"ipo"` and `"hinge"`. You don't need them to start.

## Exam traps
- Raising β to "learn the preferences harder" does the opposite: it keeps the model closer to the reference.
- DPO from a base model that can't do the task yields weak contrasts. Do SFT first.
- With `init_adapter` the reference is the SFT model, not the original base.
- Flipped chosen/rejected columns train the opposite behaviour without any error.

## Recap
- β (default 0.1): higher = stay closer to the reference.
- LoRA DPO learning rate about 5e-6. SFT-sized rates break it.
- SFT → DPO via `init_adapter`. Pairs on the same prompt that differ only where it matters.
