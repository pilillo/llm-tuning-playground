"""Merge a run's LoRA adapter into its base model and save a standalone Hugging Face model.

    pg-merge runs/smoke-sft                     # -> runs/smoke-sft/merged
    pg-merge runs/smoke-sft --out exported/my-model

The result loads with plain `AutoModelForCausalLM.from_pretrained(path)` and can be converted
for llama.cpp / Ollama (see README).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from .config import load_run_config
from .device import pick_dtype, resolve_device
from .model import Runtime, apply_stack, is_adapter_dir, load_base_model, load_tokenizer
from .runs import setup_logging

log = logging.getLogger("playground")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge a LoRA run into a standalone model.")
    parser.add_argument("run_dir")
    parser.add_argument("--out", help="output directory (default: <run_dir>/merged)")
    parser.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto")
    args = parser.parse_args(argv)
    setup_logging()

    run_dir = Path(args.run_dir)
    if not is_adapter_dir(run_dir):
        raise SystemExit(f"{run_dir} has no LoRA adapter (full fine-tunes are already standalone models)")
    cfg = load_run_config(run_dir)
    dtype = pick_dtype(resolve_device("auto")) if args.dtype == "auto" else getattr(torch, args.dtype)
    # Always merge unquantized on CPU: merging into 4-bit weights is lossy, and CPU avoids GPU memory limits.
    rt = Runtime(device="cpu", dtype=dtype, quantization="none")

    model = apply_stack(load_base_model(cfg.model, rt), [*cfg.base_stack, str(run_dir)])
    out = Path(args.out) if args.out else run_dir / "merged"
    model.save_pretrained(str(out))
    load_tokenizer(str(run_dir)).save_pretrained(str(out))
    log.info("Merged model saved to %s", out)


if __name__ == "__main__":
    main()
