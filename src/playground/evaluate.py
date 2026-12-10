"""Compare a trained run against its starting point on the run's held-out eval split.

    pg-eval runs/smoke-sft
    pg-eval runs/my-run --num-samples 50

Reports, for "before" (base / reference model) and "after" (with the trained adapter):
- completion loss and perplexity on the eval split (SFT runs)
- preference accuracy and mean reward margin, i.e. how often chosen beats rejected (DPO runs)
- the mean of each training reward on greedy answers (GRPO runs)
- the dataset's task metric when it has one (JSON exact match, GSM8K answer accuracy)
Writes a markdown report with side-by-side samples to <run>/eval.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import torch

from .config import load_run_config
from .data import get_metric, load_task_dataset
from .model import load_for_inference
from .rewards import resolve_rewards
from .runs import setup_logging

log = logging.getLogger("playground")


def _ids(tok, messages, add_generation_prompt: bool) -> list[int]:
    out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if isinstance(out, dict) or hasattr(out, "keys"):  # some versions return a BatchEncoding
        out = out["input_ids"]
    return list(out)


@torch.no_grad()
def completion_logprob(model, tok, prompt, completion, device) -> tuple[float, int]:
    """Sum of log-probs of the completion tokens given the prompt, and the token count."""
    prompt_ids = _ids(tok, prompt, add_generation_prompt=True)
    full_ids = _ids(tok, prompt + completion, add_generation_prompt=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:  # template not prefix-stable: fall back to concatenation
        full_ids = prompt_ids + tok(completion[-1]["content"], add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([full_ids], device=device)
    logits = model(input_ids=input_ids).logits[0, :-1].float()
    targets = input_ids[0, 1:]
    logprobs = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None])[:, 0]
    comp = logprobs[len(prompt_ids) - 1 :]
    return comp.sum().item(), comp.numel()


@torch.no_grad()
def generate(model, tok, prompt, device, max_new_tokens: int) -> str:
    ids = torch.tensor([_ids(tok, prompt, add_generation_prompt=True)], device=device)
    out = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
        do_sample=False, pad_token_id=tok.pad_token_id,
    )
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def reference_text(row, task: str) -> str:
    if task == "grpo":
        return row["reference"]
    return (row["completion"] if task == "sft" else row["chosen"])[-1]["content"]


def evaluate(model, tok, rows, task, metric, device, num_samples, max_new_tokens, rewards=()) -> tuple[dict, list[str]]:
    scores: dict[str, float] = {}
    if task == "sft":
        total_lp, total_tokens = 0.0, 0
        for row in rows:
            lp, n = completion_logprob(model, tok, row["prompt"], row["completion"], device)
            total_lp, total_tokens = total_lp + lp, total_tokens + n
        nll = -total_lp / max(total_tokens, 1)
        scores.update(completion_loss=nll, perplexity=math.exp(min(nll, 50)))
    elif task == "dpo":  # implicit preference = does the model assign more probability to chosen than rejected?
        wins, margins = 0, []
        for row in rows:
            chosen, _ = completion_logprob(model, tok, row["prompt"], row["chosen"], device)
            rejected, _ = completion_logprob(model, tok, row["prompt"], row["rejected"], device)
            wins += chosen > rejected
            margins.append(chosen - rejected)
        scores.update(preference_accuracy=wins / max(len(rows), 1), mean_logprob_margin=sum(margins) / max(len(margins), 1))

    # grpo: no likelihood metric - the model is rewarded for correct answers, not for matching the reference text

    sample = rows.select(range(min(num_samples, len(rows))))
    outputs, metric_totals = [], {}
    for row in sample:
        text = generate(model, tok, row["prompt"], device, max_new_tokens)
        outputs.append(text)
        if metric and task in ("sft", "grpo"):
            for k, v in metric(text, reference_text(row, task)).items():
                metric_totals[k] = metric_totals.get(k, 0.0) + v
    for k, v in metric_totals.items():
        scores[k] = v / max(len(outputs), 1)
    refs = [reference_text(row, task) for row in sample]
    for fn in rewards:  # greedy answers scored by the same rewards used in training
        values = fn(completions=[[{"role": "assistant", "content": o}] for o in outputs], reference=refs,
                    prompts=list(sample["prompt"]))
        scores[f"reward/{fn.__name__}"] = sum(values) / max(len(values), 1)
    return scores, outputs


def _fmt(v: float) -> str:
    return f"{v:.3f}" if abs(v) < 1000 else f"{v:.3g}"


def write_report(path: Path, cfg, before, after, rows, outs_before, outs_after, show: int) -> str:
    lines = [f"# Evaluation: {cfg.run_name}", "",
             f"- model: `{cfg.model}`" + (f" (+ merged: {', '.join(cfg.base_stack)})" if cfg.base_stack else ""),
             f"- task: {cfg.task}, dataset: `{cfg.dataset.name}`, eval examples: {len(rows)}", "",
             "| metric | before | after |", "|---|---|---|"]
    for k in after:
        lines.append(f"| {k} | {_fmt(before[k]) if before else '-'} | {_fmt(after[k])} |")
    lines += ["", "Lower is better for loss/perplexity; higher is better for everything else.", "", "## Samples", ""]
    for i in range(min(show, len(outs_after))):
        row = rows[i]
        lines += [f"### Example {i + 1}", "", "**Prompt:**", "", "```", row["prompt"][-1]["content"], "```", ""]
        lines += ["**Reference:**", "", "```", reference_text(row, cfg.task), "```", ""]
        if outs_before:
            lines += ["**Before:**", "", "```", outs_before[i], "```", ""]
        lines += ["**After:**", "", "```", outs_after[i], "```", ""]
    text = "\n".join(lines)
    path.write_text(text)
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a run against its starting model.")
    parser.add_argument("run_dir")
    parser.add_argument("--num-samples", type=int, help="prompts to generate on (default from config)")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    setup_logging()

    cfg = load_run_config(args.run_dir)
    num_samples = args.num_samples or cfg.eval.num_samples
    max_new = args.max_new_tokens or cfg.eval.max_new_tokens
    rows = load_task_dataset(cfg.dataset, cfg.task)["eval"]
    if len(rows) == 0:
        raise SystemExit("This run has no eval split (dataset.eval_ratio was 0).")
    metric = get_metric(cfg.dataset.name)
    rewards = resolve_rewards(cfg.grpo.rewards, cfg.dataset.name) if cfg.task == "grpo" else ()
    model, tok, rt, has_adapter = load_for_inference(args.run_dir, args.device)

    before, outs_before = {}, []
    if has_adapter:
        log.info("Evaluating BEFORE (adapter disabled) on %d examples", len(rows))
        with model.disable_adapter():
            before, outs_before = evaluate(model, tok, rows, cfg.task, metric, rt.device, num_samples, max_new, rewards)
    else:
        log.info("Full fine-tune run: no 'before' model to compare against (evaluate the base with pg-chat)")
    log.info("Evaluating AFTER on %d examples", len(rows))
    after, outs_after = evaluate(model, tok, rows, cfg.task, metric, rt.device, num_samples, max_new, rewards)

    run_dir = Path(args.run_dir)
    (run_dir / "eval.json").write_text(json.dumps({"before": before, "after": after}, indent=2))
    report = write_report(run_dir / "eval.md", cfg, before, after, rows, outs_before, outs_after, cfg.eval.show_samples)
    print("\n".join(report.splitlines()[:12 + len(after)]))
    print(f"\nFull report with samples: {run_dir / 'eval.md'}")


if __name__ == "__main__":
    main()
