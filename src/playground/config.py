"""Run configuration: YAML file -> dataclasses, with `--set key=value` CLI overrides."""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DatasetConfig:
    name: str = "toy-json"  # registry name, see `playground.data.REGISTRY`
    path: str | None = None  # JSONL/JSON file (for `custom`) or HF dataset id (for `hf`)
    subset: str | None = None  # HF dataset config name (for `hf`)
    split: str = "train"
    limit: int | None = 2000  # cap on examples loaded (before the eval split); null = all
    eval_ratio: float = 0.1
    eval_limit: int | None = 200  # cap on eval examples
    seed: int = 42
    system_prompt: str | None = None  # replaces/adds the system message of every example


@dataclass
class LoraSettings:
    enabled: bool = True  # false = full fine-tune (only sensible for small models)
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: Any = "all-linear"  # "all-linear" or a list like [q_proj, v_proj]


@dataclass
class TrainSettings:
    epochs: float = 1
    max_steps: int = -1  # >0 overrides epochs
    lr: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 4
    max_seq_len: int = 1024
    warmup_ratio: float = 0.03
    scheduler: str = "cosine"
    logging_steps: int = 10
    eval_steps: int | None = None  # null = evaluate once per epoch / at the end
    save_steps: int | None = None  # null = save only the final adapter
    gradient_checkpointing: bool = False
    seed: int = 42
    extra_args: dict = field(default_factory=dict)  # passed straight to SFTConfig/DPOConfig


@dataclass
class DPOSettings:
    beta: float = 0.1
    init_adapter: str | None = None  # path to an SFT run dir to start from


@dataclass
class GRPOSettings:
    rewards: list | None = None  # reward names or "file.py:function"; null = the dataset's defaults
    reward_weights: list | None = None  # one weight per reward; null = all 1.0
    num_generations: int = 4  # answers sampled per prompt (the "group" in GRPO)
    max_completion_length: int = 256
    max_prompt_length: int = 512  # honoured by TRL versions that support it
    temperature: float = 1.0
    beta: float = 0.0  # KL penalty towards the starting model (0 = none, the current common default)
    init_adapter: str | None = None  # path to an SFT run dir to start from


@dataclass
class EvalSettings:
    num_samples: int = 20  # prompts to generate on for the before/after comparison
    max_new_tokens: int = 256
    show_samples: int = 5  # how many generations to write into eval.md


@dataclass
class RunConfig:
    run_name: str = "run"
    task: str = "sft"  # sft | dpo | grpo
    model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    output_dir: str = "runs"
    device: str = "auto"  # auto | cuda | mps | cpu
    quantization: str = "none"  # none | 4bit
    precision: str = "auto"  # auto | bf16 | fp16 | fp32 (auto picks per device, see device.pick_dtype)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    train: TrainSettings = field(default_factory=TrainSettings)
    dpo: DPOSettings = field(default_factory=DPOSettings)
    grpo: GRPOSettings = field(default_factory=GRPOSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)
    # Adapters merged into the base model before this run's adapter (filled in by DPO-from-SFT).
    base_stack: list = field(default_factory=list)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, data: dict, where: str):
    """Recursively build a dataclass from a dict, rejecting unknown keys (catches typos)."""
    data = data or {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"Unknown config key(s) in {where or 'root'}: {sorted(unknown)}. Valid: {sorted(fields)}")
    kwargs = {}
    for name, value in data.items():
        default = fields[name].default_factory() if fields[name].default_factory is not dataclasses.MISSING else None
        if dataclasses.is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), value, f"{where}.{name}".strip("."))
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _apply_override(data: dict, assignment: str) -> None:
    if "=" not in assignment:
        raise ValueError(f"Override must look like key=value, got {assignment!r}")
    key, raw = assignment.split("=", 1)
    node = data
    parts = key.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(raw)


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> RunConfig:
    data: dict = {}
    if path:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    for assignment in overrides or []:
        _apply_override(data, assignment)
    return _build(RunConfig, data, "")


def load_run_config(run_dir: str | Path) -> RunConfig:
    """Load the resolved config that a training run saved next to its adapter."""
    path = Path(run_dir) / "playground.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - is {run_dir} a run directory created by pg-sft/pg-dpo?")
    return load_config(path)


def save_config(cfg: RunConfig, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)


def train_cli(description: str, argv: list[str] | None = None) -> RunConfig:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", help="YAML config file (see configs/)")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="Override a config value, e.g. --set train.max_steps=20 --set dataset.limit=100 (repeatable)",
    )
    args = parser.parse_args(argv)
    return load_config(args.config, args.overrides)
