# Out of memory? The OOM ladder

**Why it matters:** an OOM error says nothing about *which* memory overflowed. The ladder below lists the fixes in an order that keeps your results comparable.

<div class="dia"><svg viewBox="0 0 640 230" role="img" aria-label="A ladder of fixes, cheapest first: lower batch size and raise gradient accumulation; enable gradient checkpointing; lower max sequence length; use 16-bit precision; use 4-bit QLoRA; use a smaller model."><rect class="y" x="10" y="10" width="620" height="30"/><text x="20" y="31" class="ty">1. batch_size ↓, grad_accum ↑ (same effective batch)</text><rect class="b" x="10" y="45" width="620" height="30"/><text x="20" y="66">2. gradient_checkpointing: true (recompute activations)</text><rect class="b" x="10" y="80" width="620" height="30"/><text x="20" y="101">3. max_seq_len ↓ (check how much data gets truncated)</text><rect class="b" x="10" y="115" width="620" height="30"/><text x="20" y="136">4. 16-bit precision instead of fp32</text><rect class="b" x="10" y="150" width="620" height="30"/><text x="20" y="171">5. quantization: 4bit (QLoRA, CUDA)</text><rect class="o" x="10" y="185" width="620" height="30"/><text x="20" y="206">6. a smaller model</text></svg></div>

## 1. Smaller micro-batches, same effective batch
**Effective batch = per-device batch size × gradient accumulation steps × number of GPUs.** Gradient accumulation runs several small forward/backward passes, sums their gradients, and then takes **one** optimizer step. Example: batch 8 × accumulation 4 = an effective batch of 32. Halve `train.batch_size` and double `train.grad_accum`, and the update is (nearly) the same while activation memory halves. It isn't faster than a true large batch: use it only because the large batch doesn't fit.

## 2. Gradient checkpointing
Normally every layer's activations are kept for the backward pass. **Gradient checkpointing** keeps only some and **recomputes** the rest during backward. You get much less activation memory, but training is typically slower because the backward pass recomputes discarded activations. Turn it on with `train.gradient_checkpointing: true`. The playground's larger configs already do.

## 3. Shorter sequences
`train.max_seq_len` truncates long examples. Too small, and you cut off the very answers you want to train on (truncation keeps the start, so the *end* is lost). Too large, and padding plus activations eat memory. Look at your data's length distribution first.

## 4. Precision
fp32 → bf16/fp16 halves weights and activations. On GPUs where `precision: auto` picks fp32, `--set precision=fp16` is a big saver.

## 5. 4-bit
`quantization: 4bit` stores the frozen base in about 0.5 bytes per parameter. It helps most when the **weights** dominate (large models), not when activations do.

## 6. A smaller model
Any Hugging Face causal LM id works as `model`. A 0.5B–1.5B model is often enough to validate a recipe before scaling up.

## Method-specific levers
- **DPO**: lower `max_seq_len`. Each example is two sequences (chosen + rejected).
- **GRPO**: lower `grpo.num_generations` (keep `batch_size × grad_accum` divisible by it) or `grpo.max_completion_length`.

## Exam traps
- Lowering the batch size *without* raising accumulation changes the effective batch, and with it the training dynamics (and how many steps an epoch takes).
- Gradient checkpointing saves activation memory, not weight memory, and it costs time.
- With accumulation, `logging_steps` and `max_steps` count **optimizer steps**, not micro-batches.

## Recap
- Effective batch = batch × accumulation (× GPUs). Trade one for the other to fit.
- Then checkpointing, shorter sequences, 16-bit, 4-bit, a smaller model.
- For DPO shorten the sequences. For GRPO cut generations or completion length.
