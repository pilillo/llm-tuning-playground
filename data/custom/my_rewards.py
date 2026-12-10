"""Example custom verifier for GRPO. Use it with:  grpo.rewards: ["data/custom/my_rewards.py:capital_city"]

A reward function receives the sampled `completions` (message lists) and the dataset's `reference`
answers (plus any other dataset columns as keyword arguments) and returns one float per completion.
"""

import unicodedata


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text.strip().strip(".!").lower()


def capital_city(completions, reference, **kwargs):
    scores = []
    for completion, ref in zip(completions, reference):
        answer = completion[-1]["content"] if isinstance(completion, list) else completion
        if _plain(answer) == _plain(ref):
            scores.append(1.0)  # exactly the city
        elif _plain(ref) in _plain(answer):
            scores.append(0.5)  # right city, but extra words
        else:
            scores.append(0.0)
    return scores
