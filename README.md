# LLM Tuning Playground

A small, hardware-agnostic playground for fine-tuning LLMs: **SFT** (supervised fine-tuning), **DPO**
(preference tuning) and **GRPO** (reinforcement learning with verifiable rewards, RLVR), with
**LoRA / QLoRA**, driven by YAML configs. The same commands run on a CUDA GPU,
Apple Silicon (MPS) or a plain CPU. The device and precision are detected at runtime.

Built on PyTorch + Hugging Face `transformers`, `trl`, `peft`, `datasets` and `accelerate`.

**Study the concepts:** [trainer/](trainer/) is an interactive study trainer built from this material, with 19 short
lessons, 156 quiz questions with explanations, spaced repetition and a mixed exam. New to PyTorch? Start with
[PyTorch Starter](https://github.com/pilillo/pytorch-starter) and the
[PyTorch sprint trainer](https://pilillo.github.io/pytorch-sprint-trainer/).

## Quickstart

```bash
uv sync                                   # install (add --extra quant for 4-bit QLoRA on CUDA)
uv run pytest                             # fast checks, no downloads

uv run pg-sft configs/smoke-sft.yaml      # tiny model, ~40 steps, minutes on any device
uv run pg-eval runs/smoke-sft             # before vs. after, report in runs/smoke-sft/eval.md
uv run pg-chat runs/smoke-sft --compare   # chat, showing base and tuned answers side by side
```

The smoke run teaches a 135M model to extract a person's details as exact JSON. A typical result:

| metric | before | after |
|---|---|---|
| completion_loss | 0.280 | 0.008 |
| json_strict (exact JSON reply) | 0.00 | 1.00 |

## The workflow

```
pg-data  config.yaml   preview what you'll train on (no args: list datasets)
pg-sft   config.yaml   supervised fine-tuning      -> runs/<run_name>/
pg-dpo   config.yaml   preference tuning (DPO)     -> runs/<run_name>/
pg-grpo  config.yaml   RL with verifiable rewards  -> runs/<run_name>/
pg-eval  runs/<name>   before/after metrics + samples -> eval.md, eval.json
pg-chat  runs/<name>   interactive chat (--compare, --prompt "...", --system "...")
pg-merge runs/<name>   merge LoRA into a standalone model -> runs/<name>/merged
```

Any config value can be overridden from the command line with `--set`:

```bash
uv run pg-sft configs/sft-qwen1.5b-lora.yaml --set dataset.name=gsm8k --set train.max_steps=200
```

Each run directory contains the adapter, the tokenizer, `playground.yaml` (the fully resolved config, so
runs are reproducible), `train_log.json`, and the evaluation report once `pg-eval` has run.

## Configs

| config | what | rough memory |
|---|---|---|
| `smoke-sft.yaml` / `smoke-dpo.yaml` | SmolLM2-135M, toy task, a few dozen steps | runs anywhere (DPO is noticeably slower on CPU) |
| `sft-qwen1.5b-lora.yaml` | Qwen2.5-1.5B, LoRA | ~8–12 GB |
| `sft-qwen7b-qlora.yaml` | Qwen2.5-7B, 4-bit QLoRA (CUDA + `--extra quant`) | ~12–20 GB |
| `dpo-qwen1.5b-lora.yaml` | Qwen2.5-1.5B, DPO on UltraFeedback | ~10–16 GB |
| `smoke-grpo.yaml` | SmolLM2-135M, GRPO on the toy task | runs anywhere, but slow on CPU |
| `grpo-qwen1.5b-gsm8k.yaml` | Qwen2.5-1.5B, GRPO on GSM8K math | ~12–20 GB |

Memory figures are guidance only. If a run runs out of memory, lower `train.batch_size` (and raise
`train.grad_accum` to keep the effective batch), lower `train.max_seq_len`, set
`train.gradient_checkpointing: true`, or switch to a smaller `model`. Any Hugging Face causal LM id works
as `model`.

Key settings (see [config.py](src/playground/config.py) for all of them):

```yaml
model: Qwen/Qwen2.5-1.5B-Instruct
device: auto            # auto | cuda | mps | cpu
quantization: none      # none | 4bit (falls back to plain LoRA with a warning if unsupported)
precision: auto         # auto | bf16 | fp16 | fp32
lora: {enabled: true, r: 16, alpha: 32, target_modules: all-linear}   # enabled: false = full fine-tune
train: {epochs: 1, max_steps: -1, lr: 2.0e-4, batch_size: 4, grad_accum: 4, max_seq_len: 1024,
        extra_args: {}}  # extra_args go straight to TRL's SFTConfig / DPOConfig
dpo: {beta: 0.1, init_adapter: null}
grpo: {rewards: [gsm8k_answer, gsm8k_format], num_generations: 8, max_completion_length: 512, init_adapter: null}
dataset: {system_prompt: null}   # replace/add the system message of every example (any task)
```

## Datasets

| name | type | source |
|---|---|---|
| `toy-json` | SFT | generated locally: extract person details as JSON (scored by exact match) |
| `toy-json-pref` | DPO | generated locally: exact JSON (chosen) vs. near-misses (rejected) |
| `alpaca` | SFT | `yahma/alpaca-cleaned` |
| `no-robots` | SFT | `HuggingFaceH4/no_robots` |
| `gsm8k` | SFT | `openai/gsm8k` (scored by final-answer accuracy) |
| `ultrafeedback` | DPO | `trl-lib/ultrafeedback_binarized` |
| `hf` | any | any Hub dataset: `dataset.path`, `dataset.subset`, `dataset.split` |
| `custom` | any | your own file(s): `dataset.path` |

GRPO can use any SFT dataset: the completion becomes the reference that rewards check against.

`dataset.limit` caps how many examples are loaded, and `dataset.eval_ratio` holds some out for evaluation.
The split is deterministic, so `pg-eval` scores exactly the examples the model didn't train on.

### Your own data

Point `dataset.path` at a `.jsonl` file (one JSON object per line), a `.json` array, or a glob such as
`data/*.jsonl`. Run `pg-data` first to check that it parses. Errors name the offending record.

**SFT.** Any of these shapes, mixed freely within one file:

```jsonl
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"prompt": "...", "completion": "..."}
{"instruction": "...", "input": "...", "output": "..."}
{"question": "...", "answer": "..."}
```

Multi-turn conversations train on the final assistant turn. ShareGPT-style `conversations` /
`from` / `value` also work. Any row may carry a `"system"` string.

**DPO.** One preferred and one dispreferred answer per prompt:

```jsonl
{"prompt": "...", "chosen": "...", "rejected": "..."}
```

Values can be strings or message lists. See [data/custom/](data/custom/) for working examples:

```bash
uv run pg-data configs/sft-qwen1.5b-lora.yaml --set dataset.name=custom --set dataset.path=data/custom/sft_example.jsonl
```

## SFT, then DPO

The standard recipe is to teach the format and behaviour with SFT first, then refine it with preferences:

```bash
uv run pg-sft configs/sft-qwen1.5b-lora.yaml
uv run pg-dpo configs/dpo-qwen1.5b-lora.yaml --set dpo.init_adapter=runs/sft-qwen1.5b
uv run pg-eval runs/dpo-qwen1.5b
```

With `init_adapter`, the SFT adapter is merged into the base weights and a fresh LoRA adapter is trained
on top, so the DPO reference model is the SFT model. In `pg-eval`, "before" then means the SFT model.
For DPO runs, `pg-eval` reports **preference accuracy**: how often the model assigns higher likelihood
to the chosen answer than to the rejected one.

(With 4-bit quantization the SFT weights can't be merged, so the SFT adapter itself keeps training.)

## Which method when?

| method | learns from | what it needs | good for |
|---|---|---|---|
| **SFT** | example answers | prompt → ideal answer pairs | teaching a format, style, domain or task |
| **DPO** | preferences | prompt + better/worse answer pairs | nudging tone, helpfulness, avoiding failure modes |
| **GRPO (RLVR)** | rewards computed by code | prompts + a way to check answers | tasks with checkable answers: math, extraction, code, formats |

**About RLHF.** Classic RLHF trains a reward model on human preferences and then optimises against it with
PPO. DPO reaches a similar goal from the same preference data without the reward model or the RL loop,
which is why it's the common choice today. **RLVR** replaces the learned reward model with a program
that checks answers. GRPO, its usual algorithm, samples a *group* of answers per prompt, scores them, and
pushes the model towards the answers that beat the group's average. It needs no reference answers to
imitate, only a verifier.

## RL with verifiable rewards (GRPO)

```bash
uv run pg-grpo configs/smoke-grpo.yaml          # toy JSON task: rewards for exact / partially correct JSON
uv run pg-eval runs/smoke-grpo                  # mean reward + task accuracy, before vs. after

uv run pg-grpo configs/grpo-qwen1.5b-gsm8k.yaml # math: reward = final answer is correct (+ format bonus)
```

GRPO generates `num_generations` answers per prompt at every step, so it costs much more than SFT or DPO.
Use a GPU for anything beyond the smoke test. `train.batch_size × train.grad_accum` must be divisible by
`grpo.num_generations`.

Built-in rewards ([rewards.py](src/playground/rewards.py)):

| reward | scores |
|---|---|
| `json_exact` | 1 if the reply is exactly the reference JSON |
| `json_partial` | partial credit: 0.2 for JSON-only replies + 0.8 × fraction of correct fields |
| `gsm8k_answer` | 1 if the final number matches |
| `gsm8k_format` | 0.5 if the reply ends with `#### <number>` |
| `exact_match` | 1 if the reply equals the reference (case/whitespace-insensitive) |
| `contains_reference` | 1 if the reference appears in the reply |

`toy-json` and `gsm8k` have default rewards. For other data, list rewards in `grpo.rewards`.

**Your own task.** Write prompts plus reference answers as JSONL (`{"prompt": ..., "reference": ...}`; any
SFT format also works, and its answer becomes the reference). Then write a verifier with the TRL reward
signature:

```python
def my_reward(completions, reference, **kwargs) -> list[float]:
    return [1.0 if check(c[-1]["content"], r) else 0.0 for c, r in zip(completions, reference)]
```

```bash
uv run pg-grpo configs/grpo-qwen1.5b-gsm8k.yaml --set dataset.name=custom \
  --set dataset.path=data/custom/grpo_example.jsonl --set dataset.system_prompt=null \
  --set "grpo.rewards=[data/custom/my_rewards.py:capital_city]"
```

See [data/custom/my_rewards.py](data/custom/my_rewards.py). Several rewards can be combined, with
`grpo.reward_weights` setting their relative weight. Like DPO, `grpo.init_adapter=runs/<sft-run>` starts
from an SFT run. A short SFT first often helps a small model produce the right format before RL.

Reward design tips: give partial credit so early answers aren't all zero (if every answer in a group
gets the same reward, there's nothing to learn from), keep rewards hard to game, and watch the
`reward` and `completions/mean_length` logs.

## Using the result elsewhere

```bash
uv run pg-merge runs/sft-qwen1.5b --out exported/my-model
```

This produces a regular Hugging Face model directory. To run it with llama.cpp or Ollama, convert it
with llama.cpp's `convert_hf_to_gguf.py exported/my-model`.

## Notebook

[notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb) runs the same steps interactively, locally
(`uv sync --extra notebook && uv run jupyter lab`) or in Colab (the first cell installs the project).

## Hardware notes and troubleshooting

- **Device selection.** `device: auto` picks CUDA, then MPS, then CPU. Force one with `--set device=cpu`.
- **Precision.** `precision: auto` uses bf16 on GPUs with native support (Ampere and newer), fp16 where it
  is fast (Volta/Turing), and fp32 otherwise, including MPS/CPU and older consumer GPUs whose fp16 is very slow.
  Override with `--set precision=fp16` (or `bf16`/`fp32`), e.g. to halve memory at some cost in speed.
- **Multi-GPU.** `uv run accelerate launch -m playground.train_sft configs/...` uses Accelerate's data parallelism.
- **MPS errors** (e.g. Metal shader compilation failures, unsupported ops). Some PyTorch builds have
  incomplete MPS support. Rerun with `--set device=cpu`.
- **Older NVIDIA GPUs.** The default PyPI build of PyTorch targets a recent CUDA toolkit, which has dropped
  older architectures (e.g. Pascal / GTX 10xx). If `torch.cuda.is_available()` is false, or you see
  "no kernel image is available", install a PyTorch build for an older CUDA from
  [pytorch.org](https://pytorch.org/get-started/locally/) into the environment, then install the project on top:
  ```bash
  uv venv --python 3.12
  uv pip install torch --index-url https://download.pytorch.org/whl/cu126
  uv pip install -e ".[quant]" pytest
  uv run --no-sync pg-sft configs/smoke-sft.yaml   # --no-sync keeps that PyTorch build
  ```
- **4-bit still out of memory?** QLoRA quantizes the transformer layers, but the embedding and output layers
  stay at the training precision. For models with large vocabularies they are big (about 1.1B parameters
  for a 7B Qwen). If `precision: auto` chose fp32 on your GPU, `--set precision=fp16` halves them.
- **"Kernel ... does not support the current device".** Recent `transformers` downloads optimized "hub
  kernels" built for newer GPUs. The playground turns them off automatically on GPUs below compute
  capability 7.0. Elsewhere, set `USE_HUB_KERNELS=NO` to fall back to PyTorch's own kernels.
- **Intel macOS.** PyTorch stopped shipping wheels after 2.2, so `pyproject.toml` pins compatible older
  `transformers`/`trl`/`peft` versions for that platform only. Every other platform gets current releases.
- **Gated models** (e.g. Llama). Run `huggingface-cli login` first.
- **Offline use.** After the first download, set `HF_HUB_OFFLINE=1`.

## Layout

```
configs/            YAML run configs
data/custom/        example JSONL files for your own data
src/playground/     config, device, data, toy, rewards, model, train_sft/dpo/grpo, evaluate, chat, merge
notebooks/          walkthrough notebook
tests/              fast tests (no model downloads)
runs/               training outputs (created on first run)
trainer/            interactive study trainer (lessons, quizzes, mixed exam), see trainer/README.md
```
