# Devices and precision: CUDA, MPS, CPU and bf16/fp16/fp32

**Why it matters:** the same config should run on a laptop and on a data-centre GPU. Picking the device and number format at runtime is what makes that work, and a wrong choice is slow or numerically broken.

## Picking the device
The playground's `device: auto` picks **CUDA, then MPS (Apple Silicon), then CPU**, whichever is available first. Force one with `--set device=cpu`. If a requested device isn't available, it warns and falls back to CPU.

## The three number formats
| Format | Bytes | Range | Notes |
|---|---|---|---|
| fp32 | 4 | wide | safe and slow, double the memory of 16-bit |
| fp16 | 2 | **narrow** | fast on tensor cores. Gradients can overflow or underflow, so it needs loss scaling |
| bf16 | 2 | **same exponent range as fp32** | almost never overflows. Needs Ampere (compute capability 8.0) or newer |

**Mixed precision** runs the forward and backward matmuls in fp16/bf16 and keeps an **fp32 master copy** of the weights for the optimizer update. For fp16 it also scales the loss so small gradients don't underflow to zero (GradScaler).

## How `precision: auto` decides
In this playground:
- **CUDA, compute capability ≥ 8.0 with bf16 support** (Ampere and newer): **bf16**.
- **CUDA, compute capability 7.x** (Volta/Turing tensor cores) **or 6.0** (P100): **fp16**.
- **Other CUDA GPUs** (for example consumer Pascal, GTX 10xx): **fp32**. Their fp16 runs at a small fraction of fp32 speed.
- **MPS and CPU**: **fp32**, because half-precision training there is slow or numerically fragile.

Override with `--set precision=fp16` (or `bf16`/`fp32`), for example to halve weight memory at some cost in speed.

## Platform gotchas
- **Older NVIDIA GPUs.** Current PyPI PyTorch wheels target a recent CUDA toolkit that has dropped old architectures such as Pascal. Symptoms: `torch.cuda.is_available()` is false, or "no kernel image is available". The fix is to install a PyTorch build for an older CUDA from pytorch.org.
- **Hub kernels.** Recent `transformers` versions download optimized kernels built for newer GPUs. The playground turns them off below compute capability 7.0. Elsewhere `USE_HUB_KERNELS=NO` falls back to PyTorch's own kernels.
- **MPS errors** (Metal shader compilation, unsupported ops): rerun with `--set device=cpu`.
- **4-bit** (bitsandbytes) in this playground is CUDA-only. On MPS/CPU it falls back to plain LoRA.
- **Multi-GPU**: `uv run accelerate launch -m playground.train_sft configs/...` gives data parallelism. The **effective batch** is multiplied by the number of GPUs.

## Exam traps
- bf16 isn't "more precise" than fp16. It has **fewer** mantissa bits but a much wider range, which is why it's stable without loss scaling.
- Loading the weights directly in bf16 or fp16 leaves no fp32 master copy. That saves memory, but it isn't classic mixed precision.
- "Training on Apple Silicon is slow in fp32": expected. MPS defaults to fp32 for stability.

## Recap
- Device: CUDA, then MPS, then CPU. Precision: bf16 on Ampere+, fp16 on Volta/Turing/P100, fp32 elsewhere and on MPS/CPU.
- bf16 has fp32's range, fp16 needs loss scaling. Both halve weight and activation memory.
- Old GPUs may need a PyTorch build for an older CUDA. MPS problems: try CPU.
