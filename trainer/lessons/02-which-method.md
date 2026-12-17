# Which method when? Choosing SFT, DPO or GRPO

**Why it matters:** the wrong method wastes GPU hours. DPO with no good pairs, or GRPO with no way to check answers, learns little.

## Start from the data you can get
Ask three questions, in this order:

1. **Can I write (or collect) the ideal answer?** Use **SFT**. This covers teaching a format (JSON, a house style), a domain, a task, a persona, or turning a base model into a chat model.
2. **Can I only say which of two answers is better?** Use **DPO**. This covers tone, helpfulness, refusing less (or more), and avoiding a specific failure mode. It's easier for people to *compare* than to *write* a perfect answer.
3. **Can a program check whether an answer is right?** Use **GRPO (RLVR)**. This covers math with a final number, extraction into exact fields, code that must pass tests, and strict formats.

## Comparing the costs
| | SFT | DPO | GRPO |
|---|---|---|---|
| Generates during training? | no | no | **yes, a group per prompt** |
| Forward passes per example | 1 | chosen + rejected, plus a reference pass | G samples, then scoring and a gradient step |
| Needs reference answers? | yes | pairs | no, only a checker |
| Relative cost | lowest | medium | highest |

GRPO is by far the most expensive because generation is slow. A step with 8 generations per prompt runs 8 full decodes before any learning happens.

## What each method can and can't do
- **SFT** can only be as good as its examples. It imitates mistakes too. It can't learn "this answer is worse than that one".
- **DPO** can push a model away from a failure it *already* makes (a rejected example that looks like its typical output is most useful). It can't teach a skill the model never shows.
- **GRPO** can discover answers better than any example you have, but only if the model already gets *some* answers right. If every sample in a group fails, all rewards are equal and there's nothing to learn.

## Combining them
- **SFT → DPO**: the standard alignment recipe. DPO's reference model is then the SFT model.
- **SFT → GRPO**: a short SFT teaches a small model the answer format (for example GSM8K's `#### <number>` final line), so GRPO's rewards aren't all zero at the start.
- In this playground both chains use `init_adapter`: `--set dpo.init_adapter=runs/<sft-run>` or `--set grpo.init_adapter=runs/<sft-run>`.

## Exam traps
- "We have thousands of support chats with good agent replies": that's **SFT** data, not DPO data.
- "Labellers can rank two drafts but can't write the perfect one": that's **DPO**.
- "Math word problems with known final answers, no worked solutions": that's **GRPO**. The final answer is the reference a reward function checks.
- More training signal isn't always better: DPO on pairs where both answers are bad teaches only "less bad".

## Recap
- Ideal answers → SFT. Pairwise judgements → DPO. A checker → GRPO.
- Cost: SFT < DPO < GRPO, because GRPO generates during training.
- Chain them: SFT first, then DPO or GRPO starting from the SFT model.
