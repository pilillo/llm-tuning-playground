# LLM fine-tuning sprint trainer

A free, single-page study tool for learning LLM fine-tuning (SFT, DPO, GRPO, LoRA and QLoRA) in short sessions. It follows the material in this repository, the [LLM Tuning Playground](../README.md), so you can read a lesson, quiz yourself, and then run the same thing with `pg-sft`, `pg-dpo` or `pg-grpo`.

New to PyTorch or Hugging Face? Start with [PyTorch Starter](https://github.com/pilillo/pytorch-starter) and its [PyTorch sprint trainer](https://pilillo.github.io/pytorch-sprint-trainer/). This trainer assumes you know what a tensor, a loss and a training loop are.

## How it works

- **Learn first.** 19 illustrated micro-lessons (3–5 minutes each) in four domains: Foundations, Efficient training, Methods (SFT, DPO, GRPO) and Evaluate & ship. Each has the key ideas, a table of what to remember, common traps and a recap, and ends with a quiz on the same topic. The lessons are plain Markdown in [`lessons/`](lessons/), so you can also read them here on GitHub.
- **10-question sprints** with instant feedback: every answer comes with a short explanation of why it's right and why the tempting wrong one is wrong.
- **Spaced repetition.** Questions you get right come back after a few days, then less and less often. Misses come back the same day.
- **Topic drills and mastery** for 11 topics. Click a topic to drill only that topic.
- **Cheat sheets.** One short card per topic.
- **Mixed exam.** 30 questions in 40 minutes, weighted by domain (20 / 30 / 35 / 15), with no feedback until the end, then a score per domain and topic. Aim for 80%. It's a self-check, not a certification.
- **Exam-style questions.** Mostly scenarios, configs and code to read, plus "choose two" questions. The right answer isn't given away by being the longest option.
- Progress is saved in your browser only (localStorage). There are no accounts and no tracking.

The bank has 156 original questions (11 choose-two, 6 with code to read).

| Domain | Weight | Topics | Lessons |
|---|---|---|---|
| Foundations | 20% | Which method when, Data & chat templates | 01–04 |
| Efficient training | 30% | LoRA, QLoRA & quantization, Hardware, precision & memory | 05–10 |
| Methods | 35% | SFT, DPO, GRPO (RLVR), Reward design | 11–17 |
| Evaluate & ship | 15% | Evaluation, Merge & export | 18–19 |

## Run it locally

Lessons load with `fetch`, so serve the folder instead of opening the file directly:

```sh
cd trainer
python3 -m http.server
# then open http://localhost:8000
```

## Facts are checked against the official docs

Every checkable fact (defaults, API behaviour, config values, playground behaviour) is listed in [`facts.json`](facts.json) with a quote from its source and the exact course wording that states it. Sources are the official TRL, PEFT, Transformers and bitsandbytes docs, the PyTorch docs, the LoRA, QLoRA, DPO and DeepSeekMath (GRPO) papers, and this repository's own code on `main`. The downloaded pages are kept in [`sources/`](sources/) as evidence.

```sh
python3 tools/check_facts.py .            # check against the saved sources
python3 tools/check_facts.py . --fetch    # download the sources again first
```

A GitHub Action runs this, rebuilds the page and drives the app in a headless DOM on every change to `trainer/`. Every Monday it downloads the docs again and fails if a source changed what it says. TRL and PEFT change quickly, and this is how the trainer finds out.

## Contributing

Found a wrong answer, an outdated default or a confusing explanation? Open an issue or a pull request.

- Questions, topics, cheat sheets and exam settings are in [`course.json`](course.json). Each question is `[topic, question, [correct, wrong, wrong, wrong], explanation]`, and options are shuffled on screen. For "choose two", list both correct options first, use 5 options and add `2` as a fifth field. Put code between triple backticks in the question text.
- Lessons are Markdown files in `lessons/`, listed in reading order in `lessons/index.json`.
- Keep the correct option about as long as the wrong ones. Don't reword a question's text unless it's wrong, because progress is keyed by it.
- If you state a default, a number or an API behaviour, add it to `facts.json`.

Then rebuild and check:

```sh
python3 tools/build.py . --template tools/template.html
python3 tools/check_facts.py .
npm install --prefix /tmp/t jsdom marked@12.0.2 && NODE_PATH=/tmp/t/node_modules node tools/smoke_test.js .
```

## Disclaimer

Not affiliated with, endorsed by, or sponsored by Hugging Face, PyTorch or the Linux Foundation. All questions are original practice material.
