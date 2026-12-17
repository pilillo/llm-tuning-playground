# QLoRA: LoRA on a 4-bit base model

**Why it matters:** QLoRA lets a 7B model train in about the memory a 1.5B model needs in 16-bit. It also comes with a few traps about what is and isn't quantized.

<div class="dia"><svg viewBox="0 0 640 170" role="img" aria-label="QLoRA: the frozen base transformer layers are stored in 4-bit NF4 and dequantized to the compute dtype, bf16, for each matmul. LoRA adapters train in 16-bit. Embeddings and the output layer stay at training precision."><rect class="b" x="10" y="20" width="260" height="50"/><text x="22" y="42">frozen layers: 4-bit NF4</text><text x="22" y="62" class="m">+ double quantization</text><line class="ln" x1="270" y1="45" x2="330" y2="45"/><text x="275" y="38" class="m">dequant</text><rect class="y" x="330" y="20" width="140" height="50"/><text x="342" y="50" class="ty">matmul in bf16</text><rect class="b" x="490" y="20" width="140" height="50"/><text x="502" y="50">LoRA (16-bit)</text><rect class="o" x="10" y="100" width="620" height="50"/><text x="22" y="130">embeddings + lm_head: NOT 4-bit, they stay at training precision</text></svg></div>

## What QLoRA does
**QLoRA** backpropagates gradients through a **frozen, 4-bit quantized** base model into LoRA adapters. The paper fine-tuned a 65B model on a single 48 GB GPU while preserving full 16-bit fine-tuning performance. It introduced three pieces:
- **NF4 (4-bit NormalFloat)**: a 4-bit data type designed for normally distributed weights. Use it (`bnb_4bit_quant_type="nf4"`) for training.
- **Double quantization**: the quantization constants are quantized too, saving about **0.4 bits per parameter** more.
- **Paged optimizers**: these absorb memory spikes.

## The compute dtype
The stored weights are 4-bit, but matmuls can't run in 4-bit. Each weight block is **dequantized** to the **compute dtype** on the fly. The bitsandbytes default compute dtype is float32. Set `bnb_4bit_compute_dtype=torch.bfloat16` (or fp16) for speed. The playground sets it to the run's training precision.

```python
BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                   bnb_4bit_use_double_quant=True,
                   bnb_4bit_compute_dtype=torch.bfloat16)
```

## Memory arithmetic
16-bit weights take 2 bytes per parameter. 4-bit takes about 0.5. A 7B model therefore drops from about 14 GB to about 3.5–4 GB of transformer weights. But not everything is quantized: the **embedding** and **output (lm_head)** layers stay at the training precision. With a large vocabulary they are big. For a 7B Qwen they add up to about **1.1B parameters**. If `precision: auto` picked fp32 on your GPU, those take 4 bytes each, and `--set precision=fp16` halves them.

## Limits to remember
- Quantized weights are **frozen**: "8 and 4-bit training is only supported for training extra parameters". QLoRA always means 4-bit base + LoRA. The playground refuses `quantization: 4bit` with `lora.enabled: false`.
- **bitsandbytes on CUDA** is the usual setup. In this playground, `quantization: 4bit` needs a CUDA GPU and `uv sync --extra quant`. Otherwise it **falls back to plain LoRA with a warning**.
- You can't merge a LoRA adapter *into* 4-bit weights cleanly. The playground's `pg-merge` merges into an **unquantized** copy of the base on CPU.
- When a 4-bit run starts from an SFT adapter (`init_adapter`), the playground keeps training that same adapter instead of merging it into the quantized weights.

## Exam traps
- QLoRA trains in 4-bit? No. The **base** is stored in 4-bit, the **adapters** train in 16-bit, and compute happens in the compute dtype.
- Leaving the compute dtype at its float32 default works, but it's slower.
- Out of memory with 4-bit? Activations, the embeddings/lm_head and the optimizer for the adapters are still there.

## Recap
- QLoRA = frozen 4-bit NF4 base + double quantization + 16-bit LoRA adapters.
- Weights are dequantized to the compute dtype (set it to bf16 or fp16) for each matmul.
- Embeddings and lm_head stay at training precision. Merge into an unquantized base.
