# Merging adapters and exporting the model

**Why it matters:** a LoRA run produces an adapter, not a model. To serve it with standard tools (Transformers, vLLM, llama.cpp, Ollama), you usually merge it into the base and convert the result.

## What a run directory holds
`runs/<name>/` contains the **adapter** (`adapter_config.json` plus weights), the **tokenizer**, `playground.yaml` (the fully resolved config), `train_log.json`, and the evaluation report once `pg-eval` has run. A full fine-tune (`lora.enabled: false`) saves full model weights instead.

## Merging
Merging computes `W' = W + (alpha/r)·B·A` for every adapted layer and drops the adapter modules. In PEFT:

```python
model = PeftModel.from_pretrained(base, "runs/sft-qwen1.5b")
model = model.merge_and_unload()   # returns the merged model
```

- `merge_and_unload()` is **not in-place**: assign and use its return value.
- `merge_adapter()` / `unmerge_adapter()` keep the PEFT wrapper, so you can switch back later.
- Once merged, there is **no extra inference latency** and no PEFT dependency.

## The playground's pg-merge
```
uv run pg-merge runs/sft-qwen1.5b --out exported/my-model
```

- It merges into an **unquantized** copy of the base, **on CPU**. Merging into 4-bit weights is lossy, and CPU avoids GPU memory limits.
- It merges the whole **adapter stack**: for a DPO run started from SFT, the SFT adapter first, then the DPO adapter.
- The output is a regular Hugging Face model directory that loads with `AutoModelForCausalLM.from_pretrained(path)`. Without `--out` it goes to `runs/<name>/merged`.
- A full fine-tune has no adapter to merge. It's already standalone.

## Merge or keep the adapter?
| Keep adapters separate | Merge |
|---|---|
| many tasks on one base, swapped per request | one model to ship |
| tiny files to share | standard loading everywhere |
| serving engines with multi-LoRA support | no adapter overhead per request |

## Converting for local runtimes
llama.cpp and Ollama use **GGUF**. Convert the merged directory with llama.cpp's `convert_hf_to_gguf.py exported/my-model`, then optionally quantize the GGUF file for a smaller download.

## Practical notes
- Ship the **tokenizer** (and its chat template) with the model. The playground saves it in the run directory and in the merged output.
- Gated models (e.g. Llama) need `huggingface-cli login`. After the first download, `HF_HUB_OFFLINE=1` lets you work offline.

## Exam traps
- `model.merge_and_unload()` without assigning the result leaves you using the old object.
- Merging into a 4-bit base and re-quantizing loses precision. Merge into the 16-bit (or fp32) base.
- An adapter trained on `Qwen2.5-1.5B-Instruct` can't be merged into `Qwen2.5-1.5B` (the base checkpoint) and give the same results.

## Recap
- Adapter + base → `merge_and_unload()` → a standalone model with no added latency.
- `pg-merge` merges the whole adapter stack, unquantized, on CPU.
- For llama.cpp or Ollama, convert the merged model to GGUF.
