# Chat templates, special tokens and the loss mask

**Why it matters:** the model only ever sees one token stream. If training and inference format it differently, a "well-trained" model answers badly or never stops.

<div class="dia"><svg viewBox="0 0 640 150" role="img" aria-label="A ChatML conversation as one token stream. The system and user turns are masked out of the loss (grey); only the assistant reply and its end-of-turn token are trained (yellow)."><rect class="b" x="10" y="20" width="190" height="40"/><text x="20" y="45">&lt;|im_start|&gt;system …</text><rect class="b" x="205" y="20" width="170" height="40"/><text x="215" y="45">&lt;|im_start|&gt;user …</text><rect class="y" x="380" y="20" width="250" height="40"/><text x="390" y="45" class="ty">assistant reply &lt;|im_end|&gt;</text><text x="10" y="90" class="m">labels = -100 (ignored)</text><text x="380" y="90">labels = token ids (trained)</text><text x="10" y="130" class="m">The prompt part is context, not something to learn. The loss covers the completion only.</text></svg></div>

## A chat is just a token sequence
Causal LMs continue a sequence of tokens, chat models included. A **chat template** (a Jinja template stored with the tokenizer) turns a list of messages into that sequence, with control tokens marking roles and turn ends. ChatML, used by Qwen, looks like this:

```
<|im_start|>user
Hi there!<|im_end|>
<|im_start|>assistant
```

Different model families use different control tokens. With the wrong ones, a model performs drastically worse. Use `tokenizer.apply_chat_template(...)` rather than formatting by hand.

## add_generation_prompt
`add_generation_prompt=True` appends the tokens that open an assistant turn (`<|im_start|>assistant` in ChatML). Use it at **inference**, so the model replies instead of continuing the user's message. During **training**, leave it off: the assistant turn is already in the data.

## Special tokens: don't add them twice
Chat templates already contain the special tokens a model needs. If you format with `tokenize=False` and tokenize later, pass `add_special_tokens=False`, or you get duplicated BOS/EOS tokens. Calling `apply_chat_template(tokenize=True)` avoids this.

## Masking the loss to the answer
Positions you don't want to train on get the label **-100**, the ignore index, so the cross-entropy skips them. Padding is always masked. With a **prompt–completion** dataset, TRL's SFT trainer computes the loss on the **completion only by default** (`completion_only_loss`). For a conversational `messages` dataset, `assistant_only_loss=True` restricts the loss to assistant turns, but the chat template must contain `{% generation %}` markers.

## Teaching the model to stop
The completion must end with the template's **end-of-turn token** (`<|im_end|>` for Qwen) and that token must be **trained**. If it's masked out or missing, the model learns the answer but not when to stop, and it rambles on until `max_new_tokens`. A common bug is setting the pad token equal to EOS and masking all pad positions, which then also masks the real EOS.

## In this playground
`load_tokenizer` sets `pad_token = eos_token` when a tokenizer has none, and falls back to a generic **ChatML** template for models that ship without a chat template (typically base checkpoints). SFT runs with `completion_only_loss=True`.

## Exam traps
- Training on prompt tokens isn't fatal, but the model then spends capacity learning to *write prompts* (system text, questions).
- `add_generation_prompt` at training time inserts an empty assistant header before the real one.
- A model that "never stops" after SFT usually has an EOS/end-of-turn problem, not a learning-rate problem.

## Recap
- The chat template turns messages into the exact token stream. Same template for training and inference.
- Label -100 masks positions. SFT on prompt–completion trains the completion only by default.
- The end-of-turn token must be in the completion and trained, so the model learns to stop.
