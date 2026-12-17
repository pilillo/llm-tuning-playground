# SFT in practice: steps, schedules, packing and overfitting

**Why it matters:** the same data can give a great model or a broken one depending on how long and how hard you train. These are the settings and signals to read.

## Steps, epochs and batches
- **Effective batch** = `batch_size × grad_accum` (× GPUs). The playground's `sft-qwen1.5b-lora.yaml` uses 4 × 4 = 16.
- **Steps per epoch** = examples ÷ effective batch. 1,800 training examples at an effective batch of 16 is about 113 optimizer steps.
- `train.max_steps > 0` **overrides** `epochs`. Smoke configs use `max_steps` to cap a run at a few dozen steps.

## Learning-rate schedule
The playground defaults to a **cosine** schedule with **warmup_ratio 0.03**: the learning rate climbs over the first 3% of steps, then decays along a cosine to near zero. TRL's own SFTConfig defaults differ (learning rate 2e-5, a linear schedule, no warmup). Know which defaults you're running.

## How long to train
For LoRA SFT, **1–3 epochs** is typical. Signs of **overfitting**:
- training loss keeps falling while **eval loss rises**,
- generations copy training answers verbatim, or lose general ability (the model only ever answers in your format, even off-task).

Fixes: fewer epochs or steps, a lower learning rate, more diverse data, or keeping the best checkpoint (`train.save_steps`).

## Packing
**Packing** (`packing=True`) concatenates several short examples into one row of `max_length` tokens to cut padding. That's efficient for large corpora of short texts. TRL's default strategy, `"bfd"` (best-fit decreasing), packs whole examples and discards overflow tokens. The playground runs SFT with **packing off**, which keeps one example per row and the loss mask simple.

## Truncation
`max_length` (TRL's default is 1024, the playground's `train.max_seq_len` is 1024) truncates longer sequences, keeping the start (`truncation_mode="keep_start"`). For SFT that means the **end of the completion is cut**, including the end-of-turn token. Check the length distribution before you choose.

## Overriding settings
Every config value can be changed from the command line:

```
uv run pg-sft configs/sft-qwen1.5b-lora.yaml --set dataset.name=gsm8k --set train.max_steps=200
```

Unknown keys are rejected (they catch typos). TRL options the playground doesn't expose go into `train.extra_args`, which is passed straight to `SFTConfig`/`DPOConfig`. Each run saves the fully resolved config as `runs/<name>/playground.yaml` for reproducibility.

## Catastrophic forgetting
Fine-tuning narrows the model. LoRA forgets less than full fine-tuning because the base weights are frozen, but a long, high-learning-rate run still erodes general skills. Mixing some general instruction data into a narrow dataset helps.

## Exam traps
- Doubling `grad_accum` at a fixed dataset size **halves** the number of optimizer steps per epoch.
- `max_steps: 40` with `epochs: 3`: the run stops after 40 steps.
- Truncation silently drops the end-of-turn token, and the model learns not to stop.
- Packing with the `"wrapped"` strategy can cut examples mid-sequence and mix unrelated ones.

## Recap
- Steps per epoch = examples ÷ effective batch. `max_steps` overrides epochs.
- Watch eval loss vs train loss for overfitting. 1–3 epochs is typical for LoRA SFT.
- Packing cuts padding. Truncation keeps the start and can drop the end of answers.
