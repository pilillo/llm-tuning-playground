"""A synthetic task whose improvement is visible in minutes: extract a person's details as JSON.

Small instruct models usually get the *idea* but not the exact format (extra prose, wrong keys,
age as a string...). After a short fine-tune they produce the exact JSON, so exact-match accuracy
jumps - a clear signal that training worked.
"""

from __future__ import annotations

import json
import random
import re

SYSTEM_PROMPT = (
    "Extract the person's details from the text. Reply with JSON only, using exactly the keys "
    '"name" (string), "age" (integer), "city" (string) and "occupation" (string).'
)

FIRST = ["Alice", "Bruno", "Chen", "Dara", "Elif", "Farid", "Greta", "Hiro", "Ines", "Jonas", "Kofi", "Lena",
         "Mateo", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tara", "Umar", "Vera", "Wei", "Yara", "Zoe"]
LAST = ["Rossi", "Okafor", "Nakamura", "Schmidt", "Silva", "Kowalski", "Haddad", "Larsen", "Dubois", "Moreau",
        "Novak", "Petrov", "Garcia", "Kim", "Singh", "Andersen", "Costa", "Ibrahim", "Fischer", "Yilmaz"]
CITIES = ["Lisbon", "Nairobi", "Osaka", "Berlin", "Toronto", "Lima", "Hanoi", "Oslo", "Turin", "Cairo",
          "Melbourne", "Krakow", "Austin", "Seoul", "Accra", "Dublin", "Bogota", "Pune", "Lyon", "Tbilisi"]
JOBS = ["nurse", "carpenter", "data analyst", "chef", "pilot", "librarian", "teacher", "architect", "baker",
        "software engineer", "photographer", "electrician", "pharmacist", "journalist", "farmer", "dentist"]
TEMPLATES = [
    "{name} is a {age}-year-old {job} living in {city}.",
    "Meet {name}: {age} years old, works as a {job}, based in {city}.",
    "After years of moving around, {name} settled in {city}, where the {age} year old now works as a {job}.",
    "Our new {job}, {name}, just turned {age} and commutes every day across {city}.",
    "{city} resident {name} ({age}) has been a {job} for most of their career.",
    "Name: {name}. Lives in {city}. Job: {job}. Age: {age}.",
    "I spoke with {name} yesterday - a {job} from {city}, aged {age} - about the new project.",
    "At {age}, {name} is one of the youngest people in {city} to work as a {job}.",
]


def make_example(rng: random.Random) -> dict:
    person = {
        "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
        "age": rng.randint(19, 78),
        "city": rng.choice(CITIES),
        "occupation": rng.choice(JOBS),
    }
    text = rng.choice(TEMPLATES).format(name=person["name"], age=person["age"], city=person["city"], job=person["occupation"])
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        "completion": [{"role": "assistant", "content": json.dumps(person)}],
    }


def generate(n: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    return [make_example(rng) for _ in range(n)]


def _corrupt(person: dict, rng: random.Random) -> str:
    """Typical ways a model gets this task almost right."""
    p = dict(person)
    kind = rng.randrange(5)
    if kind == 0:
        return f"Sure! Here is the extracted information:\n```json\n{json.dumps(p, indent=2)}\n```"
    if kind == 1:
        p["age"] = str(p["age"])
        return json.dumps(p)
    if kind == 2:
        p["job"] = p.pop("occupation")
        return json.dumps(p)
    if kind == 3:
        p["occupation"] = p["occupation"].title()
        return "JSON: " + json.dumps(p)
    return f"{p['name']} is {p['age']} years old, lives in {p['city']} and works as a {p['occupation']}."


def generate_preferences(n: int, seed: int = 42) -> list[dict]:
    """DPO pairs for the same task: chosen = exact JSON, rejected = a plausible near-miss."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        ex = make_example(rng)
        chosen = ex["completion"][0]["content"]
        rows.append({
            "prompt": ex["prompt"],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": _corrupt(json.loads(chosen), rng)}],
        })
    return rows


def parse_json(text: str):
    """Leniently pull the first JSON object out of a model reply."""
    text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except (json.JSONDecodeError, ValueError):
                return None
    return None


def score(prediction: str, reference: str) -> dict[str, float]:
    """Two scores: `strict` = the whole reply is exactly the JSON (no prose, no code fences);
    `lenient` = a JSON object somewhere in the reply has the right values (key order ignored)."""
    ref = json.loads(reference)
    try:
        strict = json.loads(prediction.strip()) == ref
    except (json.JSONDecodeError, ValueError):
        strict = False
    return {"json_strict": float(strict), "json_lenient": float(parse_json(prediction) == ref)}
