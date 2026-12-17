# DPO: learning from preference pairs

**Why it matters:** DPO is the most common way to tune a model on "this answer is better than that one". To debug it, you need to know what its loss and metrics measure.

<div class="dia"><svg viewBox="0 0 640 190" role="img" aria-label="DPO: for a prompt, the policy and the frozen reference each score the chosen and the rejected answer. The implicit reward is beta times the log ratio of policy to reference. The loss pushes the chosen reward above the rejected one."><rect class="b" x="10" y="20" width="110" height="40"/><text x="25" y="45">prompt x</text><rect class="g" x="160" y="10" width="140" height="30"/><text x="172" y="31" class="ty">chosen y⁺</text><rect class="r" x="160" y="45" width="140" height="30"/><text x="172" y="66" class="ty">rejected y⁻</text><rect class="y" x="340" y="10" width="290" height="30"/><text x="350" y="31" class="ty">r⁺ = β·log πθ(y⁺|x)/πref(y⁺|x)</text><rect class="y" x="340" y="45" width="290" height="30"/><text x="350" y="66" class="ty">r⁻ = β·log πθ(y⁻|x)/πref(y⁻|x)</text><text x="10" y="120">loss = −log σ(r⁺ − r⁻)</text><text x="10" y="150" class="m">πref: frozen copy of the starting model (with LoRA: adapters disabled)</text><text x="10" y="178" class="m">no reward model, no sampling during training</text></svg></div>

## From RLHF to a classification loss
RLHF fits a reward model to preferences, then runs RL against it while a KL penalty keeps the model near a reference. The DPO paper shows that this objective has a closed-form optimal policy, so you can optimise the preferences **directly** with a simple classification loss, without a reward model or sampling during training:

`loss = −log σ( β·[log πθ(y⁺|x)/πref(y⁺|x) − log πθ(y⁻|x)/πref(y⁻|x)] )`

## The implicit reward
`β · log(πθ(y|x) / πref(y|x))` is DPO's **implicit reward**: how much more likely the policy makes an answer than the reference does. The loss pushes the chosen answer's implicit reward above the rejected one's. Each step needs four log-probabilities: policy and reference, on chosen and rejected.

## The reference model
The **reference** πref is the model at the start of DPO, kept frozen. In TRL, `ref_model=None` means "use the initial policy". With LoRA there's no second copy: the reference is the **same model with adapters disabled**. That's why this playground requires LoRA for DPO.

## Logged metrics
| Metric | Meaning |
|---|---|
| `rewards/chosen`, `rewards/rejected` | mean implicit reward of each |
| `rewards/margins` | mean (chosen − rejected) |
| `rewards/accuracies` | share of pairs where chosen's implicit reward is higher |
| `logps/chosen`, `logps/rejected` | mean log-probability of each answer |

At step 0 the policy equals the reference, so both rewards are 0 and the loss is `−log σ(0) = log 2 ≈ 0.693`.

## A surprising but normal pattern
DPO mostly works by **pushing the rejected answer's likelihood down**, not by pushing the chosen one up. Seeing `logps/chosen` *fall* while margins and accuracies rise is common. It isn't automatically a bug. If chosen log-probs collapse a lot, quality can suffer. Then lower the learning rate, raise β, or train for fewer steps.

## Exam traps
- DPO doesn't generate text during training, so it's cheap compared with GRPO, though about twice an SFT forward because of the two answers.
- `rewards/accuracies` of 1.0 early on, on easy synthetic pairs, says little. Check generations.
- The reference is the model *before DPO*, not the original base, when you start from an SFT model.

## Recap
- DPO = classification loss on (chosen, rejected) with implicit rewards β·log(πθ/πref).
- Reference = the frozen starting model (adapters off, with LoRA). Initial loss ≈ 0.693.
- Watch margins and accuracies. Chosen log-probs may drop, and that alone isn't a bug.
