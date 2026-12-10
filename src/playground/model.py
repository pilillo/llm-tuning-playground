"""Model/tokenizer loading, LoRA setup, and loading finished runs back for inference."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import RunConfig, load_run_config
from .device import pick_dtype, resolve_device, resolve_quantization

log = logging.getLogger(__name__)

# Used only when a model ships without a chat template (e.g. base, non-instruct checkpoints).
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def load_tokenizer(name_or_path: str):
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not tok.chat_template:
        log.warning("%s has no chat template; using a generic ChatML template", name_or_path)
        tok.chat_template = CHATML_TEMPLATE
    return tok


@dataclasses.dataclass
class Runtime:
    device: str
    dtype: torch.dtype
    quantization: str


def resolve_runtime(cfg: RunConfig) -> Runtime:
    device = resolve_device(cfg.device)
    return Runtime(device, pick_dtype(device, cfg.precision), resolve_quantization(cfg.quantization, device))


def load_base_model(name_or_path: str, rt: Runtime):
    kwargs: dict = {"dtype": rt.dtype}
    if rt.quantization == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=rt.dtype,
        )
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    return AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs)


def lora_config(cfg: RunConfig):
    if not cfg.lora.enabled:
        return None
    from peft import LoraConfig

    return LoraConfig(
        task_type="CAUSAL_LM",
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
    )


def apply_stack(model, stack: list[str]):
    """Merge previously trained adapters (e.g. the SFT adapter under a DPO run) into the base weights."""
    from peft import PeftModel

    for adapter_dir in stack:
        log.info("Merging adapter %s into the base model", adapter_dir)
        model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    return model


def is_adapter_dir(path: str | Path) -> bool:
    return (Path(path) / "adapter_config.json").exists()


def load_for_inference(source: str, device_pref: str = "auto"):
    """Load a model for generation.

    `source` is either a run directory (created by pg-sft/pg-dpo) or a model id/path.
    Returns (model, tokenizer, runtime, has_adapter). With an adapter, `model.disable_adapter()`
    gives the "before" model (the base, or the merged SFT model for DPO-from-SFT runs).
    """
    path = Path(source)
    if path.is_dir() and (path / "playground.yaml").exists():
        cfg = load_run_config(path)
        cfg.device = device_pref if device_pref != "auto" else cfg.device
        rt = resolve_runtime(cfg)
        tok = load_tokenizer(str(path))
        has_adapter = is_adapter_dir(path)
        if has_adapter:
            from peft import PeftModel

            model = apply_stack(load_base_model(cfg.model, rt), cfg.base_stack)
            model = PeftModel.from_pretrained(model, str(path))
        else:  # full fine-tune: the run dir holds full weights; there is no "before" model to compare
            model = load_base_model(str(path), rt)
    else:
        rt = resolve_runtime(RunConfig(device=device_pref))
        model, tok, has_adapter = load_base_model(source, rt), load_tokenizer(source), False
    if rt.quantization != "4bit":
        model = model.to(rt.device)
    model.eval()
    return model, tok, rt, has_adapter


def prepare_init_adapter(cfg: RunConfig, init_adapter: str | None) -> None:
    """Record that this run starts from an earlier run (e.g. SFT): adopt its base model and adapter stack."""
    if not init_adapter:
        return
    prev = load_run_config(init_adapter)
    if prev.model != cfg.model:
        log.warning("init_adapter was trained on %s; using that base model instead of %s", prev.model, cfg.model)
        cfg.model = prev.model
    cfg.base_stack = [*prev.base_stack, str(init_adapter)]


def start_from_stack(cfg: RunConfig, rt: Runtime, model, peft_config):
    """Apply cfg.base_stack to a freshly loaded base model.

    Unquantized: merge the earlier adapters, then train a fresh LoRA on top (the reference model,
    if any, is then the earlier run's model). 4-bit: merging isn't possible, so keep training the
    earlier adapter itself. Returns (model, peft_config) to hand to the trainer.
    """
    if not cfg.base_stack:
        return model, peft_config
    if rt.quantization != "4bit":
        return apply_stack(model, cfg.base_stack), peft_config
    from peft import PeftModel

    *merge, last = cfg.base_stack
    if merge:
        raise ValueError("4-bit runs can start from a single earlier adapter only")
    log.warning("4-bit: continuing training of %s (cannot merge into quantized weights)", last)
    cfg.base_stack = []
    return PeftModel.from_pretrained(model, last, is_trainable=True), None
