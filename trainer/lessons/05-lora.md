# LoRA: training a small low-rank update

**Why it matters:** LoRA is why you can fine-tune a billion-parameter model on one consumer GPU, and why a "fine-tuned model" can be a file of a few megabytes.

<div class="dia"><svg viewBox="0 0 640 210" role="img" aria-label="LoRA: the input x goes through the frozen weight W, d by k, and in parallel through A (r by k) then B (d by r). The two outputs are added; the update is scaled by alpha over r. B starts at zero so the adapter starts as a no-op."><text x="10" y="105">x</text><line class="ln" x1="25" y1="100" x2="80" y2="60"/><line class="ln" x1="25" y1="100" x2="80" y2="150"/><rect class="b" x="80" y="30" width="200" height="60"/><text x="95" y="58">W (frozen) d×k</text><text x="95" y="80" class="m">pre-trained weights</text><rect class="y" x="80" y="120" width="90" height="60"/><text x="92" y="155" class="ty">A  r×k</text><rect class="y" x="190" y="120" width="90" height="60"/><text x="202" y="155" class="ty">B  d×r</text><line class="ln" x1="170" y1="150" x2="190" y2="150"/><line class="ln" x1="280" y1="60" x2="360" y2="100"/><line class="ln" x1="280" y1="150" x2="360" y2="110"/><circle class="b" cx="375" cy="105" r="15"/><text x="368" y="111">+</text><line class="ln" x1="390" y1="105" x2="430" y2="105"/><text x="440" y="100">h = Wx + (α/r)·BAx</text><text x="440" y="125" class="m">B = 0 at start → no-op</text><text x="80" y="205" class="m">trainable: r·(d+k) instead of d·k</text></svg></div>

## The idea
Full fine-tuning updates every weight matrix **W** (d×k). **LoRA** (Low-Rank Adaptation) freezes the pre-trained weights and learns the *update* as a product of two thin matrices, **B** (d×r) and **A** (r×k), with a small **rank** r:

`h = W·x + (alpha / r) · B·A·x`

Only A and B are trained. For a 4096×4096 projection at r = 16, that's 16 × (4096 + 4096) = 131,072 trainable parameters instead of 16.8 million, under 1%.

## Why it works
The weight change that fine-tuning needs tends to have low "intrinsic rank": a few directions carry most of it. The LoRA paper reports that, compared with GPT-3 175B fine-tuned with Adam, LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times, with quality on par with full fine-tuning on the models tested.

## Starts as a no-op
PEFT's default initialisation sets **B to zero** (A gets Kaiming-uniform), so B·A = 0. Before training, the adapted model behaves exactly like the base. Training moves away from the base model smoothly.

## Adapters are separate files
The frozen base stays untouched, so you save only the **adapter** (`adapter_config.json` plus the A/B weights). You can keep many small adapters for one base model, switch them at load time, or **merge** one into the base weights (`W' = W + (alpha/r)·B·A`). A merged model has **no extra inference latency**.

## Why the memory drops
Gradients and optimizer states (Adam keeps two extra values per parameter) exist only for **trainable** parameters. With LoRA they cover the adapter, not the base model. The frozen base still has to sit in memory, and activations still grow with batch × sequence length.

## In this playground
`lora.enabled: true` is the default. `enabled: false` is a full fine-tune, which is only sensible for small models. Training prints `trainable params: … || all params: …` at the start.

## Exam traps
- LoRA doesn't make the **forward pass** cheaper: the full base model still runs. Savings come from gradients and optimizer states.
- A LoRA adapter only works on the base model it was trained on (same architecture *and* weights).
- Unmerged, there's a small extra matmul per adapted layer. Merged, there's none.
- `init_lora_weights=False` (random A *and* B) is a debugging option, not a better init.

## Recap
- W stays frozen. Learn B·A with rank r, scaled by alpha/r.
- B = 0 at init, so training starts exactly from the base model.
- Tiny adapter files, mergeable into the base for zero added latency.
