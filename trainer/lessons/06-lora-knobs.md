# LoRA knobs: rank, alpha, target modules, learning rate

**Why it matters:** most LoRA advice is about four settings. Knowing what each one changes tells you which to touch when a run underfits or misbehaves.

## Rank r
`r` is the inner dimension of B·A. Higher r means more trainable parameters and more capacity for the update, which grows linearly with r. Common values are 8–64. PEFT's default is **r = 8**. The playground uses **r = 16**.

## Alpha and the scale alpha/r
The update is multiplied by **alpha / r**. With `r: 16, alpha: 32` (the playground's configs) the scale is 2. If you double r but keep alpha fixed, the scale halves. That's why people often set alpha = 2·r, so the effective step size stays similar when they change r.

**rsLoRA** (`use_rslora=True`) scales by **alpha / √r** instead. This stabilises training at high ranks.

## Target modules
`target_modules` chooses which linear layers get an adapter:
- a list such as `[q_proj, v_proj]` (attention only, the original LoRA setup). Names depend on the architecture.
- **`"all-linear"`**: every linear layer (attention *and* MLP), **excluding the output layer**. QLoRA showed that adapting all linear layers can match full fine-tuning. This is the playground's default.

More targets means more trainable parameters, but usually better quality per GPU-hour than simply raising r.

## Dropout and bias
`lora_dropout` (the playground uses 0.05) regularises the adapter input. `bias="none"` (the default) keeps biases frozen. With `"all"` or `"lora_only"`, disabling the adapter no longer gives back the exact base model.

## Learning rate: higher than full fine-tuning
Adapters have few parameters and start at zero, so LoRA uses a learning rate about **10× higher** than full fine-tuning. TRL's guidance:

| Trainer | Full fine-tune | With LoRA |
|---|---|---|
| SFT | 2.0e-5 | 2.0e-4 |
| DPO | 5.0e-7 | 5.0e-6 |
| GRPO | 1.0e-6 | 1.0e-5 |

The playground's `sft-qwen1.5b-lora.yaml` uses 2.0e-4 and `dpo-qwen1.5b-lora.yaml` uses 5.0e-6, which matches this table.

## modules_to_save
Layers that must be trained in full (for example a new classification head, or embeddings after adding tokens) go in `modules_to_save`. They are trained and saved with the adapter.

## Exam traps
- Changing r without changing alpha also changes the effective learning rate through alpha/r.
- `"all-linear"` doesn't include `lm_head`.
- A full fine-tuning learning rate (2e-5) on a LoRA SFT run often looks like "nothing happened".
- Adding new special tokens needs trainable embeddings (`modules_to_save`). Adapters on linear layers can't learn a new token's embedding.

## Recap
- r = capacity. alpha/r = scale (alpha/√r with rsLoRA).
- `all-linear` = attention + MLP, not the output layer.
- LoRA learning rates are about 10× full fine-tuning: SFT 2e-4, DPO 5e-6, GRPO 1e-5.
