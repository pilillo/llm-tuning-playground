"""Supervised fine-tuning (SFT) with LoRA / QLoRA / full fine-tune.

    pg-sft configs/smoke-sft.yaml
    pg-sft configs/sft-qwen1.5b-lora.yaml --set dataset.name=custom --set dataset.path=data/my.jsonl
"""

from __future__ import annotations

import logging

from .config import RunConfig, train_cli
from .data import load_task_dataset
from .device import describe
from .model import load_base_model, load_tokenizer, lora_config, resolve_runtime
from .runs import run_training, save_run, setup_logging
from .trainer_args import build_args

log = logging.getLogger("playground")


def run(cfg: RunConfig):
    from trl import SFTConfig, SFTTrainer

    cfg.task = "sft"
    rt = resolve_runtime(cfg)
    log.info("SFT %s on %s | %s", cfg.model, cfg.dataset.name, describe(rt.device, rt.dtype, rt.quantization))
    if rt.quantization == "4bit" and not cfg.lora.enabled:
        raise ValueError("4-bit quantization requires LoRA (lora.enabled: true)")

    splits = load_task_dataset(cfg.dataset, "sft")
    has_eval = len(splits["eval"]) > 0
    tokenizer = load_tokenizer(cfg.model)
    model = load_base_model(cfg.model, rt)

    args = build_args(SFTConfig, cfg, rt, has_eval, completion_only_loss=True, packing=False)
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=splits["train"],
        eval_dataset=splits["eval"] if has_eval else None,
        processing_class=tokenizer,
        peft_config=lora_config(cfg),
    )
    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()
    trainer.train()
    save_run(trainer, tokenizer, cfg)
    return trainer


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    run_training(run, train_cli(__doc__.splitlines()[0], argv))


if __name__ == "__main__":
    main()
