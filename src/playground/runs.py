"""Shared helpers for training entrypoints: logging setup, saving a finished run."""

from __future__ import annotations

import json
import logging

from .config import RunConfig, save_config


def setup_logging() -> None:
    # Our own progress messages at INFO; third-party libraries (HTTP clients, hub, ...) only warnings and up.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("playground").setLevel(logging.INFO)


def save_run(trainer, tokenizer, cfg: RunConfig) -> None:
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))  # adapter only when training LoRA; full weights otherwise
    tokenizer.save_pretrained(str(out))
    save_config(cfg, out / "playground.yaml")
    with open(out / "train_log.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    logging.getLogger("playground").info("Saved run to %s  (next: pg-eval %s)", out, out)


OOM_HELP = """Out of memory. Options, roughly from least to most impact on results:
  --set train.batch_size=1 --set train.grad_accum=16   (same effective batch, less memory)
  --set train.gradient_checkpointing=true              (recompute activations, ~30% slower)
  --set train.max_seq_len=512                          (truncate long examples)
  --set quantization=4bit                              (QLoRA; CUDA + `uv sync --extra quant`)
  --set precision=fp16                                 (half the memory of fp32, if auto chose fp32)
  --set model=<a smaller model>"""


def run_training(run_fn, cfg) -> None:
    """Run a training entrypoint, turning out-of-memory crashes into actionable advice."""
    import torch

    try:
        run_fn(cfg)
    except torch.OutOfMemoryError:
        logging.getLogger("playground").error(OOM_HELP)
        raise SystemExit(1) from None
