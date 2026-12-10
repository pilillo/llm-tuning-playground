"""Dataset registry and normalizers.

Every dataset is normalized to TRL's *conversational* formats:

- SFT: {"prompt": [messages...], "completion": [{"role": "assistant", ...}]}
  (loss is computed on the completion only)
- DPO: {"prompt": [messages...], "chosen": [assistant msg], "rejected": [assistant msg]}

Run `pg-data <config.yaml>` to preview what a config will train on.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from datasets import Dataset, DatasetDict, load_dataset

from . import toy
from .config import DatasetConfig, load_config

ROLE_ALIASES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
                "model": "assistant", "system": "system"}


class DataFormatError(ValueError):
    pass


# --------------------------------------------------------------------------- normalizers


def _messages(value, default_role: str) -> list[dict]:
    """Accept a string, a single message dict, or a list of messages (OpenAI or ShareGPT style)."""
    if value is None:
        raise DataFormatError("missing value")
    if isinstance(value, str):
        return [{"role": default_role, "content": value}]
    if isinstance(value, dict):
        value = [value]
    out = []
    for m in value:
        if not isinstance(m, dict):
            raise DataFormatError(f"message must be a dict, got {type(m).__name__}")
        role = m.get("role", m.get("from"))
        content = m.get("content", m.get("value"))
        if role is None or content is None:
            raise DataFormatError(f"message needs role/content (or from/value): {m}")
        role = ROLE_ALIASES.get(str(role).lower())
        if role is None:
            raise DataFormatError(f"unknown role in message: {m}")
        out.append({"role": role, "content": str(content)})
    return out


def _with_system(prompt: list[dict], row: dict) -> list[dict]:
    system = row.get("system")
    if system and not (prompt and prompt[0]["role"] == "system"):
        return [{"role": "system", "content": str(system)}] + prompt
    return prompt


def _split_conversation(msgs: list[dict]) -> tuple[list[dict], list[dict]]:
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        raise DataFormatError("a conversation must end with an assistant message and have at least one turn before it")
    return msgs[:-1], msgs[-1:]


def to_sft(row: dict) -> dict:
    """Normalize one row to {"prompt", "completion"}. Supported input shapes:

    - {"messages": [...]} or {"conversations": [...]}  (last assistant turn becomes the completion)
    - {"prompt": ..., "completion": ...}               (strings or message lists)
    - {"instruction": ..., "input": ..., "output": ...} (Alpaca)
    - {"question": ..., "answer": ...}
    Any shape may carry an optional "system" string.
    """
    if row.get("messages") is not None or row.get("conversations") is not None:
        prompt, completion = _split_conversation(_messages(row.get("messages") or row.get("conversations"), "user"))
    elif row.get("prompt") is not None and row.get("completion") is not None:
        prompt, completion = _messages(row["prompt"], "user"), _messages(row["completion"], "assistant")
    elif row.get("instruction") is not None and row.get("output") is not None:
        text = str(row["instruction"])
        if row.get("input"):
            text = f"{text}\n\n{row['input']}"
        prompt, completion = [{"role": "user", "content": text}], [{"role": "assistant", "content": str(row["output"])}]
    elif row.get("question") is not None and row.get("answer") is not None:
        prompt = [{"role": "user", "content": str(row["question"])}]
        completion = [{"role": "assistant", "content": str(row["answer"])}]
    else:
        raise DataFormatError(
            f"can't recognise SFT row with keys {sorted(row)}; expected messages | prompt+completion | "
            "instruction+output | question+answer"
        )
    if not completion or completion[-1]["role"] != "assistant":
        raise DataFormatError("completion must be an assistant message")
    return {"prompt": _with_system(prompt, row), "completion": completion}


def to_dpo(row: dict) -> dict:
    """Normalize one row to {"prompt", "chosen", "rejected"}. Supported input shapes:

    - {"prompt": ..., "chosen": ..., "rejected": ...}  (strings or message lists)
    - {"chosen": [...], "rejected": [...]}             (full conversations sharing a prompt)
    """
    if row.get("chosen") is None or row.get("rejected") is None:
        raise DataFormatError(f"DPO rows need 'chosen' and 'rejected', got keys {sorted(row)}")
    if row.get("prompt") is not None:
        prompt = _messages(row["prompt"], "user")
        chosen, rejected = _messages(row["chosen"], "assistant"), _messages(row["rejected"], "assistant")
    else:
        prompt, chosen = _split_conversation(_messages(row["chosen"], "user"))
        prompt_r, rejected = _split_conversation(_messages(row["rejected"], "user"))
        if prompt_r != prompt:
            raise DataFormatError("implicit-prompt DPO row: chosen and rejected conversations have different prompts")
    if chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant":
        raise DataFormatError("chosen/rejected must be assistant messages")
    return {"prompt": _with_system(prompt, row), "chosen": chosen[-1:], "rejected": rejected[-1:]}


def to_grpo(row: dict) -> dict:
    """Normalize one row to {"prompt", "reference"} for GRPO: a prompt plus the answer the rewards check.

    Accepts {"prompt": ..., "reference": "..."} or any SFT shape (its completion becomes the reference).
    """
    if row.get("prompt") is not None and row.get("reference") is not None:
        return {"prompt": _with_system(_messages(row["prompt"], "user"), row), "reference": str(row["reference"])}
    sft = to_sft(row)
    return {"prompt": sft["prompt"], "reference": sft["completion"][-1]["content"]}


NORMALIZERS = {"sft": to_sft, "dpo": to_dpo, "grpo": to_grpo}


def set_system_prompt(row: dict, system_prompt: str) -> dict:
    """Replace (or add) the system message of a normalized row."""
    prompt = [m for m in row["prompt"] if m["role"] != "system"]
    return {**row, "prompt": [{"role": "system", "content": system_prompt}] + prompt}


# --------------------------------------------------------------------------- task metrics


def _gsm8k_number(text: str) -> str | None:
    match = re.search(r"####\s*(-?[\d,\.]+)", text)
    if not match:
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
        if not numbers:
            return None
        value = numbers[-1]
    else:
        value = match.group(1)
    return value.replace(",", "").rstrip(".")


def gsm8k_score(prediction: str, reference: str) -> dict[str, float]:
    pred, ref = _gsm8k_number(prediction), _gsm8k_number(reference)
    return {"answer_accuracy": float(pred is not None and pred == ref)}


# --------------------------------------------------------------------------- registry


@dataclass
class DatasetSpec:
    kind: str  # "sft" | "dpo" | "any"  (GRPO can use any SFT dataset: completions become references)
    description: str
    load: Callable[[DatasetConfig, str], Dataset]
    metric: Callable[[str, str], dict[str, float]] | None = None


def _hub(path: str, subset: str | None = None):
    return lambda cfg, task: load_dataset(path, subset, split=cfg.split)


def _load_toy(cfg: DatasetConfig, task: str) -> Dataset:
    return Dataset.from_list(toy.generate(cfg.limit or 2000, seed=cfg.seed))


def _load_toy_pref(cfg: DatasetConfig, task: str) -> Dataset:
    return Dataset.from_list(toy.generate_preferences(cfg.limit or 2000, seed=cfg.seed))


def read_records(path_pattern: str) -> list[dict]:
    """Read .jsonl / .json files (glob patterns allowed) without Arrow's per-column type inference,
    so a file may mix plain strings and message lists in the same field."""
    paths = sorted(glob.glob(path_pattern)) or [path_pattern]
    rows: list[dict] = []
    for path in paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"dataset.path {path!r} does not exist")
        text = Path(path).read_text(encoding="utf-8")
        if path.endswith(".json") and text.lstrip().startswith("["):
            rows.extend(json.loads(text))
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise DataFormatError(f"{path}:{lineno}: invalid JSON ({e.msg})") from None
    return rows


def _load_custom(cfg: DatasetConfig, task: str) -> Dataset:
    if not cfg.path:
        raise ValueError("dataset.name=custom needs dataset.path pointing to a .jsonl/.json file (or a glob)")
    fn = NORMALIZERS[task]
    normalized = []
    for i, row in enumerate(read_records(cfg.path), 1):
        try:
            normalized.append(fn(row))
        except DataFormatError as e:
            raise DataFormatError(f"{cfg.path} record {i}: {e}") from None
    return Dataset.from_list(normalized)


def _load_hf(cfg: DatasetConfig, task: str) -> Dataset:
    if not cfg.path:
        raise ValueError("dataset.name=hf needs dataset.path set to a Hugging Face dataset id")
    return load_dataset(cfg.path, cfg.subset, split=cfg.split)


REGISTRY: dict[str, DatasetSpec] = {
    "toy-json": DatasetSpec("sft", "Synthetic: extract person details as JSON (generated locally)", _load_toy, toy.score),
    "toy-json-pref": DatasetSpec("dpo", "Synthetic preference pairs for toy-json: exact JSON vs near-misses", _load_toy_pref),
    "alpaca": DatasetSpec("sft", "yahma/alpaca-cleaned - classic instruction following", _hub("yahma/alpaca-cleaned")),
    "no-robots": DatasetSpec("sft", "HuggingFaceH4/no_robots - human-written chat", _hub("HuggingFaceH4/no_robots")),
    "gsm8k": DatasetSpec("sft", "openai/gsm8k - grade-school math with worked answers", _hub("openai/gsm8k", "main"), gsm8k_score),
    "ultrafeedback": DatasetSpec("dpo", "trl-lib/ultrafeedback_binarized - preference pairs", _hub("trl-lib/ultrafeedback_binarized")),
    "custom": DatasetSpec("any", "Your own JSONL/JSON file (dataset.path)", _load_custom),
    "hf": DatasetSpec("any", "Any Hugging Face dataset (dataset.path, dataset.subset, dataset.split)", _load_hf),
}


def get_spec(name: str) -> DatasetSpec:
    if name not in REGISTRY:
        raise ValueError(f"Unknown dataset {name!r}. Available: {', '.join(REGISTRY)}")
    return REGISTRY[name]


def _normalize(ds: Dataset, task: str) -> Dataset:
    fn = NORMALIZERS[task]
    for i, row in enumerate(ds.select(range(min(len(ds), 5)))):  # fail fast with a readable message
        try:
            fn(row)
        except DataFormatError as e:
            raise DataFormatError(f"row {i}: {e}") from None
    return ds.map(fn, remove_columns=ds.column_names, desc=f"normalizing ({task})")


def load_task_dataset(cfg: DatasetConfig, task: str) -> DatasetDict:
    """Load, cap, normalize and split a dataset into {"train", "eval"} - deterministic given the seed."""
    spec = get_spec(cfg.name)
    if spec.kind not in ("any", task) and not (task == "grpo" and spec.kind == "sft"):
        raise ValueError(f"Dataset {cfg.name!r} is a {spec.kind.upper()} dataset but this is a {task.upper()} run")
    ds = spec.load(cfg, task)
    ds = ds.shuffle(seed=cfg.seed)
    if cfg.limit:
        ds = ds.select(range(min(cfg.limit, len(ds))))
    ds = _normalize(ds, task)
    if cfg.system_prompt:
        ds = ds.map(set_system_prompt, fn_kwargs={"system_prompt": cfg.system_prompt}, desc="system prompt")
    n_eval = max(1, int(len(ds) * cfg.eval_ratio)) if cfg.eval_ratio > 0 else 0
    if cfg.eval_limit is not None:
        n_eval = min(n_eval, cfg.eval_limit)
    if n_eval == 0 or n_eval >= len(ds):
        return DatasetDict(train=ds, eval=ds.select([]))
    return DatasetDict(train=ds.select(range(n_eval, len(ds))), eval=ds.select(range(n_eval)))


def get_metric(name: str):
    return get_spec(name).metric


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preview the dataset a config will train on (or list datasets).")
    parser.add_argument("config", nargs="?", help="YAML config; omit to list registered datasets")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("-n", type=int, default=2, help="examples to print")
    args = parser.parse_args(argv)
    if not args.config:
        for name, spec in REGISTRY.items():
            print(f"{name:<14} [{spec.kind}] {spec.description}")
        return
    cfg = load_config(args.config, args.overrides)
    splits = load_task_dataset(cfg.dataset, cfg.task)
    print(f"{cfg.dataset.name}: {len(splits['train'])} train / {len(splits['eval'])} eval examples ({cfg.task})")
    for row in splits["train"].select(range(min(args.n, len(splits["train"])))):
        print(json.dumps(row, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
