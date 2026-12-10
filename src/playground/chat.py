"""Chat with a base model or a trained run.

    pg-chat runs/smoke-sft                     # interactive, with the adapter
    pg-chat runs/smoke-sft --compare           # show before/after for every message
    pg-chat HuggingFaceTB/SmolLM2-135M-Instruct --prompt "Hi!"   # one-shot, any model id
In interactive mode: /reset clears history, /quit exits.
"""

from __future__ import annotations

import argparse

import torch
from transformers import TextStreamer

from .model import load_for_inference
from .runs import setup_logging


def reply(model, tok, messages, device, max_new_tokens, temperature, stream: bool) -> str:
    out = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    ids = (out["input_ids"] if hasattr(out, "keys") else out).to(device)
    sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature > 0 else {"do_sample": False}
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None
    with torch.no_grad():
        gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id, streamer=streamer, **sampling)
    return tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chat with a model or a trained run.")
    parser.add_argument("source", help="run directory (runs/<name>) or a model id/path")
    parser.add_argument("--compare", action="store_true", help="answer with and without the adapter (single-turn)")
    parser.add_argument("--prompt", help="ask one question and exit")
    parser.add_argument("--system", help="optional system prompt")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    setup_logging()

    model, tok, rt, has_adapter = load_for_inference(args.source, args.device)
    if args.compare and not has_adapter:
        raise SystemExit("--compare needs a LoRA run directory")
    system = [{"role": "system", "content": args.system}] if args.system else []

    def answer(history):
        if args.compare:
            with model.disable_adapter():
                print("\n[before] ", end="", flush=True)
                reply(model, tok, history, rt.device, args.max_new_tokens, args.temperature, stream=True)
            print("[after]  ", end="", flush=True)
        else:
            print()
        return reply(model, tok, history, rt.device, args.max_new_tokens, args.temperature, stream=True)

    if args.prompt:
        answer(system + [{"role": "user", "content": args.prompt}])
        return

    print(f"Chatting with {args.source} on {rt.device}. /reset clears history, /quit exits.")
    history = list(system)
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text in ("/quit", "/exit"):
            break
        if text == "/reset":
            history = list(system)
            print("(history cleared)")
            continue
        if not text:
            continue
        turn = [*system, {"role": "user", "content": text}] if args.compare else [*history, {"role": "user", "content": text}]
        out = answer(turn)
        if not args.compare:
            history = turn + [{"role": "assistant", "content": out}]


if __name__ == "__main__":
    main()
