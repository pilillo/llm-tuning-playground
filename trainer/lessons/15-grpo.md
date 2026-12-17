# GRPO: groups, advantages and no critic

**Why it matters:** GRPO is the algorithm behind much recent reasoning RL. Its central idea fits in one line, and that line explains when it learns and when it stalls.

<div class="dia"><svg viewBox="0 0 640 210" role="img" aria-label="GRPO step: one prompt, a group of G sampled answers, each scored by reward functions. Advantage is the reward minus the group mean, divided by the group standard deviation. Answers above the mean are reinforced, below the mean discouraged."><rect class="b" x="10" y="80" width="90" height="40"/><text x="22" y="105">prompt</text><line class="ln" x1="100" y1="100" x2="140" y2="30"/><line class="ln" x1="100" y1="100" x2="140" y2="80"/><line class="ln" x1="100" y1="100" x2="140" y2="130"/><line class="ln" x1="100" y1="100" x2="140" y2="180"/><rect class="g" x="140" y="15" width="120" height="30"/><text x="150" y="36" class="ty">answer 1: r=1</text><rect class="r" x="140" y="65" width="120" height="30"/><text x="150" y="86" class="ty">answer 2: r=0</text><rect class="g" x="140" y="115" width="120" height="30"/><text x="150" y="136" class="ty">answer 3: r=1</text><rect class="r" x="140" y="165" width="120" height="30"/><text x="150" y="186" class="ty">answer 4: r=0</text><text x="290" y="60">mean = 0.5, std = 0.5</text><rect class="y" x="290" y="85" width="340" height="40"/><text x="300" y="110" class="ty">A = (r − mean) / std → +1, −1, +1, −1</text><text x="290" y="160" class="m">all four r equal → std 0 → A = 0 → no signal</text></svg></div>

## The step
For each prompt, GRPO (Group Relative Policy Optimization):
1. **Samples a group** of G completions (`num_generations`) from the current model.
2. **Scores** each completion with the reward function(s).
3. Computes each completion's **advantage relative to its group**: `A = (r − mean(r)) / std(r)`.
4. Takes a policy-gradient step that raises the probability of positive-advantage completions and lowers negative ones.

## No value model
**PPO** estimates advantages with a learned **value function** (a critic), usually another model about as large as the policy, which costs a lot of memory and compute. GRPO removes it: it uses the **average reward of the other samples for the same prompt** as the baseline. That's why GRPO needs a group. In this playground, `num_generations` must be **at least 2**.

## When the signal vanishes
If every completion in a group gets the **same reward** (all right or all wrong), every advantage is 0 and that prompt teaches nothing. TRL logs `frac_reward_zero_std`, the fraction of prompts where this happened. A high value early on means the task is too hard (or the reward too strict) for the starting model. That's why **partial-credit rewards** and a short SFT warm-up help.

## Online and on-policy
GRPO is **online**: it learns from completions the model itself generates during training. Generation dominates the cost. With 8 generations of up to 512 tokens, each step decodes thousands of tokens before any gradient. TRL can offload generation to **vLLM** (`use_vllm`) to speed this up.

## The KL term
The original GRPO adds a **KL penalty** toward a reference model, weighted by `beta`. TRL now defaults to **beta = 0.0**: no KL term, and the reference model isn't even loaded, which saves memory and time. The playground's GRPO configs also use `beta: 0.0`. DeepSeek-R1 used a small value (0.001).

## Loss normalisation
TRL's default `loss_type` is `"dapo"`, which normalises token-level losses over all tokens in the batch. The original per-sequence `"grpo"` normalisation has a **length bias**: it tends to prefer shorter correct answers and longer wrong ones. You mostly need to know that the variants exist and why.

## Exam traps
- GRPO doesn't need reference answers to *imitate*. It needs a way to **score** samples.
- A group of size 1 has no baseline. In this playground, `num_generations: 1` is an error.
- Reward 1.0 for every sample isn't "perfect training". It's zero advantage and no learning.
- `beta: 0.0` doesn't mean "no learning rate". It means no KL penalty (and no reference model).

## Recap
- Sample G answers per prompt, score them, advantage = (r − group mean) / group std.
- No critic: the group mean is the baseline. Equal rewards in a group mean no signal.
- Online, so generation is the main cost. TRL defaults: beta 0.0, loss "dapo", 8 generations.
