# Dataset formats: messages, prompt–completion and preferences

**Why it matters:** most failed fine-tunes are data bugs, such as the wrong field, the wrong role, or training on the prompt. Knowing the formats lets you spot them before you spend GPU time.

<div class="dia"><svg viewBox="0 0 640 200" role="img" aria-label="Three dataset shapes. SFT: prompt plus completion. DPO: prompt plus chosen plus rejected. GRPO: prompt only, plus a reference the reward function checks."><text x="10" y="30">SFT</text><rect class="b" x="80" y="10" width="250" height="32"/><text x="92" y="32">prompt (system, user …)</text><rect class="y" x="340" y="10" width="200" height="32"/><text x="352" y="32" class="ty">completion</text><text x="10" y="90">DPO</text><rect class="b" x="80" y="70" width="250" height="32"/><text x="92" y="92">prompt</text><rect class="g" x="340" y="60" width="200" height="26"/><text x="352" y="79" class="ty">chosen</text><rect class="r" x="340" y="92" width="200" height="26"/><text x="352" y="111" class="ty">rejected</text><text x="10" y="160">GRPO</text><rect class="b" x="80" y="140" width="250" height="32"/><text x="92" y="162">prompt</text><rect class="o" x="340" y="140" width="200" height="32"/><text x="352" y="162">reference (for checker)</text></svg></div>

## Standard vs conversational
TRL accepts two **formats**:
- **Standard**: plain strings, for example `{"prompt": "The sky is", "completion": " blue."}`.
- **Conversational**: lists of `{"role", "content"}` messages. The trainer applies the model's **chat template** for you.

For chat or instruct models, use the conversational format, so training text looks exactly like what the model sees at inference.

## Types: what each trainer expects
| Type | Keys | Used by |
|---|---|---|
| Language modeling | `text` or `messages` | SFT (loss on the whole sequence) |
| Prompt–completion | `prompt`, `completion` | SFT (loss on the completion) |
| Preference | `prompt`, `chosen`, `rejected` | DPO (explicit prompt recommended) |
| Prompt-only | `prompt` | GRPO |

A preference row can also have an **implicit prompt**: `chosen` and `rejected` are two full conversations that share the same opening turns.

## In this playground
Every dataset is normalised to the conversational types:
- **SFT** accepts `messages`, `prompt`+`completion`, Alpaca `instruction`+`input`+`output`, or `question`+`answer`, mixed freely in one file. With `messages`, the **last assistant turn** becomes the completion and everything before it is the prompt.
- **DPO** needs `chosen` and `rejected`, with or without an explicit `prompt`.
- **GRPO** accepts `{"prompt", "reference"}` or **any SFT row**: its answer becomes the reference that rewards check.
- Any row may carry a `"system"` string. `dataset.system_prompt` replaces or adds the system message of every example.
- `pg-data config.yaml` previews the normalised rows. Format errors name the offending record.

## Holding out an eval split
`dataset.eval_ratio` holds examples out of training. The split is **deterministic** (shuffled with `dataset.seed`), so `pg-eval` later scores exactly the examples the model never trained on. `dataset.limit` caps how many examples are loaded *before* the split. `dataset.eval_limit` caps the eval set.

## Exam traps
- A `messages` conversation that ends with a **user** turn can't be SFT data: there's no answer to learn.
- In DPO, `chosen` and `rejected` must answer the **same** prompt. With an implicit prompt, the shared turns must be identical.
- GRPO doesn't imitate the reference. Only the reward functions read it.
- Mixing up `chosen` and `rejected` teaches the opposite behaviour, and nothing crashes.

## Recap
- Conversational format for chat models. The trainer applies the chat template.
- SFT: prompt + completion. DPO: prompt + chosen + rejected. GRPO: prompt (+ reference).
- Deterministic eval split, so before/after scores use unseen examples.
