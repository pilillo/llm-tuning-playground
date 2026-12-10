"""Runtime hardware detection. Nothing here assumes a particular machine."""

from __future__ import annotations

import importlib.util
import logging

import torch

log = logging.getLogger(__name__)


def resolve_device(preference: str = "auto") -> str:
    """Return 'cuda', 'mps' or 'cpu'. With 'auto', pick the best available."""
    preference = (preference or "auto").lower()
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available(),
        "cpu": True,
    }
    if preference == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if available[d])
    if preference not in available:
        raise ValueError(f"Unknown device {preference!r}; use auto, cuda, mps or cpu")
    if not available[preference]:
        log.warning("Requested device %r is not available; falling back to cpu", preference)
        return "cpu"
    return preference


PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def pick_dtype(device: str, preference: str = "auto") -> torch.dtype:
    """Precision used to load model weights and train.

    auto, CUDA: bf16 on GPUs with native bf16 (compute capability 8.0+, Ampere and newer);
      fp16 where it is fast (7.x tensor cores, and 6.0); otherwise fp32 (e.g. consumer Pascal
      cards run fp16 at a small fraction of fp32 speed).
    auto, MPS/CPU: fp32 - half precision training there is slow or numerically fragile.
    Set `precision: fp16` (or bf16/fp32) in a config to override, e.g. to fit a model in less memory.
    """
    preference = (preference or "auto").lower()
    if preference != "auto":
        if preference not in PRECISIONS:
            raise ValueError(f"Unknown precision {preference!r}; use auto, bf16, fp16 or fp32")
        return PRECISIONS[preference]
    if device == "cuda":
        major, minor = torch.cuda.get_device_capability()
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if major == 7 or (major, minor) == (6, 0):
            return torch.float16
    return torch.float32


def mixed_precision_flags(dtype: torch.dtype) -> dict:
    return {"bf16": dtype == torch.bfloat16, "fp16": dtype == torch.float16}


def quantization_available(device: str) -> bool:
    return device == "cuda" and importlib.util.find_spec("bitsandbytes") is not None


def resolve_quantization(requested: str, device: str) -> str:
    requested = (requested or "none").lower()
    if requested not in ("none", "4bit"):
        raise ValueError(f"Unknown quantization {requested!r}; use none or 4bit")
    if requested == "4bit" and not quantization_available(device):
        log.warning(
            "4-bit quantization needs a CUDA GPU and `bitsandbytes` (install with `uv sync --extra quant`). "
            "Falling back to unquantized LoRA on %s.", device,
        )
        return "none"
    return requested


def describe(device: str, dtype: torch.dtype, quantization: str) -> str:
    extra = ""
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        extra = f" ({props.name}, {props.total_memory / 2**30:.0f} GiB)"
    return f"device={device}{extra} dtype={str(dtype).replace('torch.', '')} quantization={quantization}"
