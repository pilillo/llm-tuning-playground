# Evaluating a fine-tune: before vs after

**Why it matters:** a falling training loss proves only that the model fits its training data. You need held-out numbers *and* real generations, compared against the starting point.

<div class="dia"><svg viewBox="0 0 640 170" role="img" aria-label="Before and after: the same held-out examples are scored twice, with the adapter disabled (before) and enabled (after). Reports show likelihood metrics, task metrics and sample generations side by side."><rect class="b" x="10" y="55" width="140" height="50"/><text x="22" y="85">held-out split</text><line class="ln" x1="150" y1="80" x2="200" y2="40"/><line class="ln" x1="150" y1="80" x2="200" y2="120"/><rect class="b" x="200" y="20" width="200" height="40"/><text x="212" y="45">adapter OFF = before</text><rect class="y" x="200" y="100" width="200" height="40"/><text x="212" y="125" class="ty">adapter ON = after</text><rect class="o" x="440" y="55" width="190" height="50"/><text x="452" y="78">eval.md / eval.json</text><text x="452" y="98" class="m">metrics + samples</text><line class="ln" x1="400" y1="40" x2="440" y2="70"/><line class="ln" x1="400" y1="120" x2="440" y2="90"/></svg></div>

## Same examples, two models
`pg-eval runs/<name>` loads the run's **held-out split**: the same deterministic split training used, so none of these examples were trained on. It scores them twice: with the adapter **disabled** ("before", the base model, or the SFT model for runs started from one) and **enabled** ("after"). It writes `eval.md` (a table plus side-by-side samples) and `eval.json`.

## Metrics by method
| Run | Likelihood metric | Generation metrics |
|---|---|---|
| SFT | **completion loss** and **perplexity** on the reference answers | task metric (e.g. `json_strict`, `answer_accuracy`) |
| DPO | **preference accuracy** (how often chosen gets a higher log-likelihood than rejected) and the mean log-prob margin | samples |
| GRPO | none (it isn't trained to match reference text) | **mean of each training reward**, plus the task metric |

Generations use **greedy decoding**, so before/after comparisons aren't luck of the sampler. Lower is better for loss and perplexity. Higher is better for everything else.

## Task metrics beat loss
Loss measures probability over the reference tokens. Users care about outputs. The toy task shows the gap: `json_strict` (the whole reply is exactly the JSON) vs `json_lenient` (a JSON object *somewhere* in the reply has the right values). A model can have decent loss and still score 0 on strict, by wrapping correct JSON in prose.

## Read the samples
Always read some generations, before and after:
- format right but content wrong (overfitting to the template),
- the model never stops, or repeats itself (an EOS problem),
- the model now answers *everything* in the fine-tuned format (it has forgotten its general behaviour),
- for GRPO, strange outputs that score well (reward hacking).

## Other sanity checks
- Is "before" actually bad? If the base already scores 0.95, there's little to gain.
- Is the eval set big enough? 12 examples give a very noisy accuracy (each one is worth about 8 percentage points).
- Does the gain hold on a few hand-written prompts unlike the training data? `pg-chat runs/<name> --compare` shows base and tuned answers side by side.

## Full fine-tunes
A full fine-tune has no adapter to disable, so `pg-eval` has no "before" model to compare against. Evaluate the base separately (for example with `pg-chat`).

## Exam traps
- Evaluating on training examples inflates every metric. Use the held-out split.
- DPO's preference accuracy is likelihood-based. It doesn't prove that the generated answers are better.
- Perplexity can't be compared across tokenizers (different models).
- A higher GRPO reward with worse-looking outputs means the reward is being gamed.

## Recap
- Same held-out examples, adapter off vs on, greedy decoding.
- SFT: completion loss/perplexity. DPO: preference accuracy. GRPO: mean rewards. Plus task metrics.
- Read samples. Numbers miss non-stopping, forgetting and reward hacking.
