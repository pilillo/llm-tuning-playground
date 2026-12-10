"""Verifiable reward functions for GRPO (RLVR): programs that score an answer, no reward model needed.

Every reward has the TRL signature `fn(completions, reference, **kwargs) -> list[float]`:
- `completions`: the sampled answers (message lists for chat data, or strings)
- `reference`: the dataset's reference answer for each completion's prompt

Built-in rewards are listed in REWARDS. Your own: write a function with the same signature in any .py
file and reference it in the config as "path/to/file.py:function_name" (or "package.module:function").
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Callable

from . import toy
from .data import _gsm8k_number


def text_of(completion) -> str:
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return str(completion)


def json_exact(completions, reference, **kwargs) -> list[float]:
    """1 if the reply is exactly the reference JSON (nothing else), else 0."""
    return [toy.score(text_of(c), r)["json_strict"] for c, r in zip(completions, reference)]


def json_partial(completions, reference, **kwargs) -> list[float]:
    """Partial credit, which gives a learning signal before exact answers appear:
    0.2 for a reply that is a JSON object and nothing else, plus 0.8 x the fraction of fields that are correct."""
    scores = []
    for c, r in zip(completions, reference):
        text, ref = text_of(c).strip(), json.loads(r)
        pred = toy.parse_json(text)
        if not isinstance(pred, dict):
            scores.append(0.0)
            continue
        only_json = text.startswith("{") and text.endswith("}")
        correct = sum(pred.get(k) == v for k, v in ref.items()) / len(ref)
        scores.append(0.2 * only_json + 0.8 * correct)
    return scores


def gsm8k_answer(completions, reference, **kwargs) -> list[float]:
    """1 if the final number in the reply equals the reference answer."""
    out = []
    for c, r in zip(completions, reference):
        pred, ref = _gsm8k_number(text_of(c)), _gsm8k_number(r)
        out.append(float(pred is not None and pred == ref))
    return out


def gsm8k_format(completions, **kwargs) -> list[float]:
    """0.5 if the reply ends with a '#### <number>' line, as GSM8K expects."""
    return [0.5 * bool(re.search(r"####\s*-?[\d,\.]+\s*$", text_of(c).strip())) for c in completions]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).strip(" .!")


def exact_match(completions, reference, **kwargs) -> list[float]:
    """1 if the reply equals the reference, ignoring case, surrounding whitespace and final punctuation."""
    return [float(_norm(text_of(c)) == _norm(r)) for c, r in zip(completions, reference)]


def contains_reference(completions, reference, **kwargs) -> list[float]:
    """1 if the reference appears anywhere in the reply (case-insensitive). Useful for short factual answers."""
    return [float(_norm(r) in _norm(text_of(c))) for c, r in zip(completions, reference)]


REWARDS: dict[str, Callable] = {
    "json_exact": json_exact,
    "json_partial": json_partial,
    "gsm8k_answer": gsm8k_answer,
    "gsm8k_format": gsm8k_format,
    "exact_match": exact_match,
    "contains_reference": contains_reference,
}

# Used when the config doesn't list rewards.
DEFAULT_REWARDS: dict[str, list[str]] = {
    "toy-json": ["json_exact", "json_partial"],
    "gsm8k": ["gsm8k_answer", "gsm8k_format"],
}


def load_reward(spec: str) -> Callable:
    if spec in REWARDS:
        return REWARDS[spec]
    if ":" not in spec:
        raise ValueError(f"Unknown reward {spec!r}. Built-in: {', '.join(REWARDS)}; or use 'file.py:function'")
    target, func_name = spec.rsplit(":", 1)
    if target.endswith(".py"):
        path = Path(target)
        if not path.exists():
            raise FileNotFoundError(f"Reward file {target} not found")
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise ValueError(f"{spec}: no function named {func_name!r}")
    return fn


def resolve_rewards(names: list[str] | None, dataset_name: str) -> list[Callable]:
    names = names or DEFAULT_REWARDS.get(dataset_name)
    if not names:
        raise ValueError(
            f"No default rewards for dataset {dataset_name!r}; set grpo.rewards, e.g. [exact_match] or "
            "['my_rewards.py:score']"
        )
    return [load_reward(n) for n in names]
