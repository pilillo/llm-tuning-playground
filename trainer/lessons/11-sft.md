# SFT: next-token loss on the answer

**Why it matters:** SFT is the workhorse. It's the cheapest method, the most common one, and the first step of most recipes. Knowing exactly what its loss measures explains most of its behaviour.

<div class="dia"><svg viewBox="0 0 640 160" role="img" aria-label="SFT loss: tokens shifted by one; at each completion position the model predicts the next token and pays minus log probability of the true token; prompt and padding positions are ignored."><rect class="b" x="10" y="20" width="60" height="34"/><text x="22" y="42">How</text><rect class="b" x="72" y="20" width="60" height="34"/><text x="84" y="42">old</text><rect class="b" x="134" y="20" width="60" height="34"/><text x="146" y="42">?</text><rect class="y" x="210" y="20" width="60" height="34"/><text x="222" y="42" class="ty">I'm</text><rect class="y" x="272" y="20" width="60" height="34"/><text x="284" y="42" class="ty">42</text><rect class="y" x="334" y="20" width="70" height="34"/><text x="340" y="42" class="ty">&lt;eos&gt;</text><text x="10" y="80" class="m">prompt: label -100</text><text x="210" y="80">completion: −log p(next token)</text><text x="10" y="120">loss = mean over completion tokens of −log p(yₜ | y&lt;ₜ, prompt)</text><text x="10" y="148" class="m">perplexity = exp(loss)</text></svg></div>

## The objective
SFT minimises the **negative log-likelihood** of the target tokens: the token-level **cross-entropy** loss, `−Σ log p(yₜ | y<ₜ)`. Labels are the input **shifted by one**: position t predicts token t+1. Padding is masked with the **ignore index -100**. With a prompt–completion dataset, TRL also masks the prompt by default, so only the completion is learned.

**Perplexity** is `exp(loss)`. A completion loss of 0.28 is a perplexity of about 1.32. A loss of 0.008 means the model gives the reference answer almost all of its probability.

## What SFT is good at
- **Format**: exact JSON, a fixed answer structure, a final line such as `#### 42`.
- **Style and persona**: concise support replies, a house tone.
- **Instruction following**: turning a base model into a chat model.
- **Domain vocabulary**, to some degree. Facts the base never saw are learned only shallowly and hallucination-prone.

## What SFT learns too
Everything in the examples, including **mistakes**, sloppy formatting and inconsistent answers. 1,000 clean, consistent examples usually beat 50,000 noisy ones.

## The playground's toy task
`toy-json` asks the model to extract `name`, `age`, `city` and `occupation` as JSON only. A small instruct model gets the idea but wraps the JSON in prose or code fences, uses wrong keys, or writes age as a string. After a short SFT, exact-match accuracy jumps. A typical smoke run takes completion loss from 0.280 to 0.008 and `json_strict` from 0.00 to 1.00.

```
uv run pg-sft configs/smoke-sft.yaml
uv run pg-eval runs/smoke-sft
```

## Logged metrics to watch
TRL logs `loss` (cross-entropy over non-masked tokens), `mean_token_accuracy` (the share of non-masked tokens where the top-1 prediction matches), `entropy`, `learning_rate` and `grad_norm`. With a held-out split it also logs `eval_loss`.

## Exam traps
- Low training loss isn't success: check **held-out** loss and real generations.
- SFT can't use "answer A is better than answer B". That's DPO's signal.
- Loss on the prompt inflates "progress": prompt tokens (system prompts repeat in every row) are easy to predict.
- `mean_token_accuracy` near 1.0 with a rising eval loss means overfitting.

## Recap
- SFT = next-token cross-entropy on the completion, with labels shifted by one and -100 masking.
- Perplexity = exp(loss). Watch held-out loss and generations.
- It learns format, style and behaviour, including the errors in your data.
