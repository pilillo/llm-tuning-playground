# GRPO in practice: batch shape, sampling and cost

**Why it matters:** most GRPO errors and stalls come from the batch shape, the sampling settings or the completion length, not from the algorithm.

## Batch shape: count completions, not prompts
In TRL's GRPO, the batch is made of **completions**. Each prompt's `num_generations` completions must be scored together, so the **effective batch** (`batch_size × grad_accum × GPUs`) **must be divisible by `num_generations`**. The playground checks `train.batch_size × train.grad_accum` before it starts.

The GSM8K config: `batch_size: 8`, `grad_accum: 4`, so **32 completions per step = 4 prompts × 8 answers**. With `num_generations: 6` the same batch would fail (32 isn't divisible by 6).

## Sampling settings
- `num_generations` (G): more samples give a better baseline and more chances of a correct answer, at more cost. TRL's default is 8. The playground's GSM8K config uses 8, and its smoke config uses 4.
- `temperature`: diversity within a group. If it's too low, all G answers are identical and rewards are equal, so there's no signal. If it's too high, you get gibberish. TRL defaults to 1.0. The GSM8K config uses 0.9.
- `max_completion_length`: the cap on generated tokens (TRL's default is 512). **Too short a cap truncates answers and zeroes their reward.** The smoke config notes that the base model writes indented JSON, so 96 tokens are needed.

## Learning rate
TRL's guidance with LoRA is about **1e-5** (1e-6 for full fine-tuning). The playground's GSM8K config uses 2.0e-5 for 300 steps.

## Logs to watch
| Log | Healthy | Worrying |
|---|---|---|
| `reward` | trending up | flat at 0, or flat at max from step 1 |
| `reward_std` | > 0 | ≈ 0 (no signal) |
| `frac_reward_zero_std` | falling or moderate | near 1 |
| `completions/mean_length` | stable or a sensible trend | exploding (reward hacking with length) or collapsing |
| `completions/clipped_ratio` | low | high (answers cut off by `max_completion_length`) |

## Cost
GRPO generates `num_generations` answers per prompt at **every step**, so it costs far more than SFT or DPO. Use a GPU for anything beyond the smoke test. Levers: fewer generations, shorter completions, fewer steps, vLLM generation.

## Starting from SFT
`--set grpo.init_adapter=runs/<sft-run>` starts GRPO from an SFT model, as in DPO. A short SFT often helps a small model produce the expected format before RL, which turns all-zero groups into mixed ones.

## No in-training eval here
The playground runs GRPO without an in-training eval split, because evaluating would sample a whole group per prompt. Run `pg-eval` afterwards. It reports the mean of each training reward on greedy answers, plus the task metric.

## Exam traps
- `batch_size: 4, grad_accum: 1, num_generations: 8` fails the divisibility check (4 isn't divisible by 8).
- A rising mean length together with a rising reward can be **reward hacking** if the reward correlates with length.
- If `clipped_ratio` is high, raise `max_completion_length` before you blame the learning rate.

## Recap
- `batch_size × grad_accum` must be divisible by `num_generations`. The batch counts completions.
- Temperature gives a group diversity. `max_completion_length` must fit a full answer.
- Watch `reward`, `reward_std`, `frac_reward_zero_std`, `completions/mean_length` and `completions/clipped_ratio`.
