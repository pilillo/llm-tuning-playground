# Designing verifiable rewards

**Why it matters:** in RLVR, the reward function *is* the specification. The model optimises exactly what you wrote, loopholes included.

## The signature
A TRL reward function receives keyword arguments and returns **one float per completion**:

```python
def my_reward(completions, reference, **kwargs) -> list[float]:
    return [1.0 if check(c[-1]["content"], r) else 0.0
            for c, r in zip(completions, reference)]
```

- `completions`: for **conversational** data, each is a list of messages (take `c[-1]["content"]`). For standard data, each is a string.
- Every **dataset column** (other than `prompt`) arrives as a keyword argument with the same name. That's how `reference` gets there. `prompts` and other extras also arrive, so always accept `**kwargs`.
- Several rewards can be combined. They are summed, weighted by `reward_weights` (default 1.0 each).

In this playground, list rewards in `grpo.rewards` by name or as `"path/to/file.py:function"`, with `grpo.reward_weights` for their relative weights.

## The playground's built-in rewards
| Reward | Scores |
|---|---|
| `json_exact` | 1 if the reply is exactly the reference JSON |
| `json_partial` | 0.2 for a JSON-only reply + 0.8 × the fraction of correct fields |
| `gsm8k_answer` | 1 if the final number matches |
| `gsm8k_format` | 0.5 if the reply ends with `#### <number>` |
| `exact_match` | 1 if equal, ignoring case, surrounding whitespace and final punctuation |
| `contains_reference` | 1 if the reference appears anywhere in the reply |

`toy-json` defaults to `json_exact` + `json_partial`, and `gsm8k` to `gsm8k_answer` + `gsm8k_format`. Other datasets need `grpo.rewards` set.

## Principles
1. **Give partial credit early.** If no sample can earn any reward yet, every group has zero variance and there's nothing to learn. `json_partial` rewards correct fields before the whole answer is exact. The example `capital_city` gives 1.0 for exactly the city and 0.5 for the right city with extra words.
2. **Make it hard to game.** `contains_reference` is easy to hack: a reply listing ten cities "contains" the right one. Prefer exact checks for the final answer, and shape with format rewards.
3. **Separate correctness from format.** A small format bonus (like `gsm8k_format`'s 0.5) teaches the structure. Correctness should dominate.
4. **Check the checker.** Run your reward on known-good and known-bad answers before training. A reward that crashes or returns the wrong length breaks the run, and one that is silently wrong trains the wrong thing.
5. **Watch for hacking.** Rising reward with stranger outputs (longer, repetitive, odd formatting) means the model found a loophole. Read samples, not just curves.

## Exam traps
- Rewards must return a **list of floats, one per completion**, not a single number for the batch.
- For chat data, `completion` is a message list. Comparing it to a string always fails, so every reward is 0.
- A format reward that is larger than the correctness reward teaches well-formatted wrong answers.
- Normalising answers (case, whitespace, final punctuation, thousands separators like "1,000") avoids rejecting right answers.

## Recap
- `fn(completions, reference, **kwargs) -> list[float]`. Dataset columns arrive as kwargs.
- Partial credit gives early signal. Exact final checks resist gaming. Format bonuses stay small.
- Test the reward on known answers. Read samples to catch reward hacking.
