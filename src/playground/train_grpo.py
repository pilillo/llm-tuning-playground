"""GRPO with verifiable rewards (RLVR): the model samples several answers per prompt, programs score them,
and it is pushed towards the better-than-average answers in each group.

    pg-grpo configs/smoke-grpo.yaml
    pg-grpo configs/grpo-qwen1.5b-gsm8k.yaml --set grpo.init_adapter=runs/sft-qwen1.5b

Rewards come from `playground.rewards` (or your own "file.py:function"). See the README for details.
"""

from __future__ import annotations

import logging

from .config import RunConfig, train_cli
from .data import load_task_dataset
from .device import describe
from .model import load_base_model, load_tokenizer, lora_config, prepare_init_adapter, resolve_runtime, start_from_stack
from .rewards import resolve_rewards
from .runs import run_training, save_run, setup_logging
from .trainer_args import build_args

log = logging.getLogger("playground")


def check_batch(cfg: RunConfig) -> None:
    g, t = cfg.grpo.num_generations, cfg.train
    if g < 2:
        raise ValueError("grpo.num_generations must be >= 2: GRPO compares answers within a group")
    if (t.batch_size * t.grad_accum) % g:
        raise ValueError(
            f"train.batch_size x train.grad_accum ({t.batch_size} x {t.grad_accum}) must be divisible by "
            f"grpo.num_generations ({g}); each prompt's {g} answers are scored together"
        )


def run(cfg: RunConfig):
    from trl import GRPOConfig, GRPOTrainer

    cfg.task = "grpo"
    check_batch(cfg)
    rt = resolve_runtime(cfg)
    log.info("GRPO %s on %s | %s", cfg.model, cfg.dataset.name, describe(rt.device, rt.dtype, rt.quantization))
    reward_funcs = resolve_rewards(cfg.grpo.rewards, cfg.dataset.name)
    log.info("Rewards: %s", ", ".join(f.__name__ for f in reward_funcs))
    if cfg.grpo.reward_weights and len(cfg.grpo.reward_weights) != len(reward_funcs):
        raise ValueError("grpo.reward_weights needs one weight per reward")

    prepare_init_adapter(cfg, cfg.grpo.init_adapter)
    splits = load_task_dataset(cfg.dataset, "grpo")
    tokenizer = load_tokenizer(cfg.grpo.init_adapter or cfg.model)
    model, peft_config = start_from_stack(cfg, rt, load_base_model(cfg.model, rt), lora_config(cfg))

    g = cfg.grpo
    args = build_args(
        GRPOConfig, cfg, rt,
        has_eval=False,  # in-training eval would sample a whole group per prompt; use pg-eval afterwards
        optional=("max_length", "max_prompt_length"),
        num_generations=g.num_generations,
        max_completion_length=g.max_completion_length,
        max_prompt_length=g.max_prompt_length,
        temperature=g.temperature,
        beta=g.beta,
        reward_weights=g.reward_weights,
        log_completions=False,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=splits["train"],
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
