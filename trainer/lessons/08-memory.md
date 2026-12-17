# Where GPU memory goes during training

**Why it matters:** "will it fit?" is the first question of every run. A back-of-the-envelope count of bytes per parameter answers it before you hit an out-of-memory error.

<div class="dia"><svg viewBox="0 0 640 200" role="img" aria-label="Bytes per parameter. Full fine-tune in mixed precision with Adam: 6 for weights, 8 for optimizer states, 4 for gradients, 18 in total, plus activations. LoRA: about 2 bytes per frozen 16-bit weight, plus a small trainable adapter. QLoRA: about half a byte per frozen 4-bit weight."><text x="10" y="35">Full FT</text><rect class="b" x="110" y="18" width="120" height="26"/><text x="118" y="37">weights 6</text><rect class="b" x="230" y="18" width="160" height="26"/><text x="238" y="37">Adam states 8</text><rect class="b" x="390" y="18" width="80" height="26"/><text x="398" y="37">grads 4</text><text x="480" y="37">= 18 B/param</text><text x="10" y="95">LoRA</text><rect class="y" x="110" y="78" width="40" height="26"/><text x="160" y="97">≈ 2 B/param frozen (16-bit) + small adapter</text><text x="10" y="155">QLoRA</text><rect class="y" x="110" y="138" width="10" height="26"/><text x="130" y="157">≈ 0.5 B/param frozen (4-bit) + small adapter</text><text x="10" y="192" class="m">+ activations in every case: they grow with batch × sequence length</text></svg></div>

## The four big consumers
1. **Weights.** In mixed-precision training there are two copies: a 16-bit copy for forward/backward and an fp32 master copy for stable updates. That's **6 bytes per parameter**.
2. **Optimizer states.** Adam keeps a momentum and a variance per *trainable* parameter, both fp32: **8 bytes per parameter**. 8-bit optimizers from bitsandbytes cut this to 2.
3. **Gradients.** One per trainable parameter, in fp32: **4 bytes per parameter**.
4. **Activations.** Saved during the forward pass for the backward pass. They scale with **batch size × sequence length × depth × hidden size**. This is why a run can go out of memory even though the model "fits".

Add them up for a full fine-tune with Adam in mixed precision: 6 + 8 + 4 = **18 bytes per parameter**, plus activations. A 7B model needs about 126 GB before activations. That's multi-GPU territory.

## Why LoRA and QLoRA change the picture
Optimizer states and gradients exist only for **trainable** parameters. With LoRA that's under 1% of the model, so items 2 and 3 almost vanish. What remains is the **frozen base**:
- LoRA on a 16-bit base: about **2 bytes per parameter**. A 1.5B model is about 3 GB, a 7B model about 14 GB.
- QLoRA on a 4-bit base: about **0.5 bytes per parameter**. A 7B model is about 3.5 GB, plus the embeddings and lm_head kept at higher precision.

Activations are still there, and at long sequences they dominate.

## Method-specific extras
- **DPO** runs the policy on **chosen and rejected** and also needs **reference** log-probabilities. With LoRA, the reference is the same model with adapters disabled, so there's no second copy of the weights.
- **GRPO** generates `num_generations` completions per prompt up to `max_completion_length` tokens. That means a KV cache during generation, then activations for all those tokens in the backward pass. With `beta: 0.0` (the TRL default), no reference model is loaded at all.

## Reading the playground's guidance
The configs' memory notes are rough ranges: SFT 1.5B LoRA about 8–12 GB, DPO 1.5B about 10–16 GB, GRPO 1.5B about 12–20 GB, SFT 7B QLoRA about 12–20 GB. They're guidance, not guarantees.

## Exam traps
- Holding the batch fixed, activations grow linearly with sequence length (and attention scores quadratically unless the attention kernel avoids them).
- Freezing weights saves gradient and optimizer memory, not weight memory.
- "Model is 3 GB, GPU is 8 GB, why OOM?": look at activations (batch × seq_len), DPO's two sequences per example, or GRPO's group of generations.

## Recap
- Full fine-tune with Adam in mixed precision: about 18 bytes per parameter + activations.
- LoRA: about 2 bytes per frozen parameter. QLoRA: about 0.5. Adapter states are tiny.
- Activations scale with batch × sequence length and often cause the OOM.
