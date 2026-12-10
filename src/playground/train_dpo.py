"""Direct Preference Optimization (DPO), optionally starting from an SFT run.

    pg-dpo configs/smoke-dpo.yaml
    pg-dpo configs/dpo-qwen1.5b-lora.yaml --set dpo.init_adapter=runs/sft-qwen1.5b

With `dpo.init_adapter`, the SFT adapter is merged into the base weights and a fresh LoRA adapter is
trained on top, so the DPO reference model is the SFT model (the standard SFT -> DPO recipe).
"""

from __future__ import annotations

import logging

from .config import RunConfig, train_cli
from .data import load_task_dataset
from .device import describe
from .model import load_base_model, load_tokenizer, lora_config, prepare_init_adapter, resolve_runtime, start_from_stack
from .runs import run_training, save_run, setup_logging
from .trainer_args import build_args

log = logging.getLogger("playground")


def run(cfg: RunConfig):
    from trl import DPOConfig, DPOTrainer

    cfg.task = "dpo"
    rt = resolve_runtime(cfg)
    log.info("DPO %s on %s | %s", cfg.model, cfg.dataset.name, describe(rt.device, rt.dtype, rt.quantization))
    if not cfg.lora.enabled:
        raise ValueError("DPO here uses LoRA (the frozen base doubles as the reference model); set lora.enabled: true")

    prepare_init_adapter(cfg, cfg.dpo.init_adapter)
    splits = load_task_dataset(cfg.dataset, "dpo")
    has_eval = len(splits["eval"]) > 0
    tokenizer = load_tokenizer(cfg.dpo.init_adapter or cfg.model)
    model, peft_config = start_from_stack(cfg, rt, load_base_model(cfg.model, rt), lora_config(cfg))

    args = build_args(DPOConfig, cfg, rt, has_eval, beta=cfg.dpo.beta)
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # with LoRA, the model with adapters disabled is the reference
        args=args,
        train_dataset=splits["train"],
        eval_dataset=splits["eval"] if has_eval else None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    save_run(trainer, tokenizer, cfg)
    return trainer


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    run_training(run, train_cli(__doc__.splitlines()[0], argv))


if __name__ == "__main__":
    main()
