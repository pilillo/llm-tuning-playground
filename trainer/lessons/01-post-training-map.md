# The post-training map: from base model to tuned model

**Why it matters:** every fine-tuning decision starts with "what signal do I have?" Example answers, preferences and checkable answers each lead to a different method.

> **New to PyTorch or Hugging Face?** This trainer assumes you know what a tensor, a loss and a training loop are. For that background, see the [PyTorch Starter](https://github.com/pilillo/pytorch-starter) pocket course and its [PyTorch sprint trainer](https://pilillo.github.io/pytorch-sprint-trainer/).

<div class="dia"><svg viewBox="0 0 640 190" role="img" aria-label="Pipeline: pre-training on raw text gives a base model; SFT on example answers gives an instruct model; then either preference tuning with DPO on chosen and rejected pairs, or RL with verifiable rewards using GRPO, refines it."><rect class="b" x="10" y="20" width="130" height="50"/><text x="22" y="50">Pre-training</text><rect class="y" x="170" y="20" width="130" height="50"/><text x="210" y="50" class="ty">SFT</text><rect class="b" x="340" y="10" width="290" height="44"/><text x="352" y="37">DPO: chosen vs rejected</text><rect class="b" x="340" y="70" width="290" height="44"/><text x="352" y="97">GRPO: rewards from code</text><line class="ln" x1="140" y1="45" x2="170" y2="45"/><line class="ln" x1="300" y1="45" x2="340" y2="32"/><line class="ln" x1="300" y1="45" x2="340" y2="92"/><text x="10" y="100" class="m">raw text → base model</text><text x="10" y="150" class="m">SFT imitates answers · DPO learns which of two answers is better</text><text x="10" y="175" class="m">GRPO samples answers, scores them with code, reinforces the better ones</text></svg></div>

## Base models continue text
**Pre-training** teaches a model to predict the next token over a huge text corpus. The result is a **base model**: it continues whatever you give it. It doesn't reliably answer questions, follow a format, or stop when it's done. Everything after this step is **post-training**.

## Three kinds of signal, three methods
| Method | Learns from | Data row |
|---|---|---|
| **SFT** | example answers | prompt → ideal answer |
| **DPO** | preferences | prompt + chosen + rejected |
| **GRPO (RLVR)** | rewards computed by code | prompt (+ a reference the checker uses) |

- **SFT (supervised fine-tuning)** minimises the negative log-likelihood of the target answer. The model imitates the examples: their format, style and content.
- **DPO (Direct Preference Optimization)** sees two answers to the same prompt and widens the gap between the preferred one and the dispreferred one, relative to a frozen reference model.
- **GRPO (Group Relative Policy Optimization)** is reinforcement learning. The model samples a *group* of answers per prompt, a reward function scores them, and answers that beat the group's average are reinforced. With rewards from a program that checks answers, this is **RLVR** (RL with verifiable rewards).

## Where classic RLHF fits
Classic **RLHF** trains a **reward model** on human preference pairs, then optimises the language model against it with **PPO**, while a KL penalty keeps it close to the starting model. DPO reaches the same goal from the same preference data in closed form, *without* a separate reward model or an RL sampling loop. That's why DPO became the common default for preference tuning.

## The usual order
**SFT first, then DPO or GRPO.** SFT teaches the format and the behaviour. Preference tuning or RL then refines it. A model that can't yet produce the right format gives DPO weak contrasts and gives GRPO all-zero rewards.

## Exam traps
- DPO is **not** RL in the sampling sense: it trains offline on fixed pairs and doesn't generate during training. GRPO does generate (it is **online**).
- RLVR doesn't need a learned reward model: the "reward model" is a program (a checker).
- "Instruct" or "chat" models are themselves the product of post-training. Fine-tuning them is post-training on top of post-training.

## Recap
- Base model = next-token predictor. Post-training shapes behaviour.
- SFT imitates answers. DPO prefers one answer over another. GRPO reinforces answers that score above their group.
- Usual recipe: SFT, then DPO or GRPO.
