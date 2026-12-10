"""Builds TRL config objects while tolerating API differences between TRL/transformers versions."""

from __future__ import annotations

import dataclasses
import logging

from .config import RunConfig
from .device import mixed_precision_flags
from .model import Runtime

log = logging.getLogger(__name__)


def build_args(config_cls, cfg: RunConfig, rt: Runtime, has_eval: bool, optional: tuple = (), **task_kwargs):
    """Build a TRL config. Keys in `optional` are dropped silently when this TRL version lacks them."""
    t = cfg.train
    kwargs = dict(
        output_dir=str(cfg.run_dir / "checkpoints"),
        run_name=cfg.run_name,
        num_train_epochs=t.epochs,
        max_steps=t.max_steps,
        learning_rate=t.lr,
        per_device_train_batch_size=t.batch_size,
        per_device_eval_batch_size=t.batch_size,
        gradient_accumulation_steps=t.grad_accum,
        lr_scheduler_type=t.scheduler,
        logging_steps=t.logging_steps,
        gradient_checkpointing=t.gradient_checkpointing,
        seed=t.seed,
        report_to="none",
        use_cpu=rt.device == "cpu",
        save_strategy="steps" if t.save_steps else "no",
        **mixed_precision_flags(rt.dtype),
        **({} if "max_length" in task_kwargs or "max_length" in optional else {"max_length": t.max_seq_len}),
        **task_kwargs,
    )
    if t.save_steps:
        kwargs.update(save_steps=t.save_steps, save_total_limit=2)
    if has_eval:
        kwargs.update(eval_strategy="steps" if t.eval_steps else "epoch")
        if t.eval_steps:
            kwargs["eval_steps"] = t.eval_steps
    if t.gradient_checkpointing:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    fields = {f.name for f in dataclasses.fields(config_cls)}
    # transformers 5 folded warmup_ratio into warmup_steps (a float < 1 is a ratio).
    kwargs["warmup_ratio" if "warmup_ratio" in fields else "warmup_steps"] = t.warmup_ratio
    kwargs.update(t.extra_args)

    dropped = sorted(k for k in kwargs if k not in fields and k not in optional)
    if dropped:
        log.warning("Ignoring options not supported by this %s version: %s", config_cls.__name__, dropped)
    return config_cls(**{k: v for k, v in kwargs.items() if k in fields})
