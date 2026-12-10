"""Fast tests: data normalization, metrics, config parsing. No model downloads."""

import json

import pytest

from playground import toy
from playground.config import load_config
from playground.data import DataFormatError, gsm8k_score, load_task_dataset, to_dpo, to_sft
from playground.config import DatasetConfig

U = {"role": "user", "content": "hi"}
A = {"role": "assistant", "content": "hello"}


@pytest.mark.parametrize("row", [
    {"messages": [U, A]},
    {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]},
    {"prompt": "hi", "completion": "hello"},
    {"prompt": [U], "completion": [A]},
    {"instruction": "hi", "input": "", "output": "hello"},
    {"question": "hi", "answer": "hello"},
])
def test_sft_shapes_normalize_identically(row):
    assert to_sft(row) == {"prompt": [U], "completion": [A]}


def test_sft_alpaca_input_and_system():
    out = to_sft({"instruction": "Translate", "input": "ciao", "output": "hello", "system": "Be brief."})
    assert out["prompt"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Translate\n\nciao"}]


def test_sft_multiturn_keeps_history():
    msgs = [U, A, {"role": "user", "content": "again"}, {"role": "assistant", "content": "hello again"}]
    out = to_sft({"messages": msgs})
    assert out["prompt"] == msgs[:3] and out["completion"] == msgs[3:]


@pytest.mark.parametrize("row", [
    {"text": "raw"},
    {"messages": [U]},  # no assistant turn
    {"messages": [A, U]},  # does not end with assistant
    {"messages": [{"role": "alien", "content": "x"}, A]},
])
def test_sft_bad_rows_raise(row):
    with pytest.raises(DataFormatError):
        to_sft(row)


def test_dpo_explicit_and_implicit_prompt():
    explicit = to_dpo({"prompt": "hi", "chosen": "good", "rejected": "bad"})
    implicit = to_dpo({"chosen": [U, {"role": "assistant", "content": "good"}],
                       "rejected": [U, {"role": "assistant", "content": "bad"}]})
    assert explicit == implicit == {
        "prompt": [U],
        "chosen": [{"role": "assistant", "content": "good"}],
        "rejected": [{"role": "assistant", "content": "bad"}],
    }


def test_dpo_mismatched_implicit_prompts_raise():
    with pytest.raises(DataFormatError):
        to_dpo({"chosen": [U, A], "rejected": [{"role": "user", "content": "other"}, A]})


def test_toy_dataset_is_deterministic_and_scoreable():
    a, b = toy.generate(5, seed=1), toy.generate(5, seed=1)
    assert a == b
    ref = a[0]["completion"][0]["content"]
    assert toy.score(ref, ref) == {"json_strict": 1.0, "json_lenient": 1.0}
    fenced = f"Here you go:\n```json\n{ref}\n```"
    assert toy.score(fenced, ref) == {"json_strict": 0.0, "json_lenient": 1.0}
    wrong = json.loads(ref) | {"age": str(json.loads(ref)["age"])}
    assert toy.score(json.dumps(wrong), ref)["json_strict"] == 0.0


def test_toy_preferences_differ():
    for row in toy.generate_preferences(20, seed=3):
        assert row["chosen"] != row["rejected"]
        assert to_dpo(row) == row


def test_gsm8k_metric():
    assert gsm8k_score("... so she has 1,234 left.\n#### 1234", "#### 1234")["answer_accuracy"] == 1.0
    assert gsm8k_score("The answer is 12.", "#### 1234")["answer_accuracy"] == 0.0


def test_split_and_custom_jsonl(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) for i in range(20)))
    splits = load_task_dataset(DatasetConfig(name="custom", path=str(path), limit=None, eval_ratio=0.25), "sft")
    assert (len(splits["train"]), len(splits["eval"])) == (15, 5)
    with pytest.raises(ValueError, match="SFT dataset"):
        load_task_dataset(DatasetConfig(name="toy-json", limit=10), "dpo")


def test_shipped_custom_examples_parse():
    assert len(load_task_dataset(DatasetConfig(name="custom", path="data/custom/sft_example.jsonl", limit=None, eval_ratio=0), "sft")["train"]) == 5
    assert len(load_task_dataset(DatasetConfig(name="custom", path="data/custom/dpo_example.jsonl", limit=None, eval_ratio=0), "dpo")["train"]) == 3


def test_config_overrides_and_typos(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("run_name: x\ntrain: {lr: 0.1}\n")
    cfg = load_config(p, ["train.max_steps=7", "dataset.name=gsm8k", "lora.target_modules=[q_proj, v_proj]"])
    assert (cfg.train.max_steps, cfg.train.lr, cfg.dataset.name) == (7, 0.1, "gsm8k")
    assert cfg.lora.target_modules == ["q_proj", "v_proj"]
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(p, ["train.learning_rate=1"])


@pytest.mark.parametrize("path", ["configs/smoke-sft.yaml", "configs/smoke-dpo.yaml", "configs/sft-qwen1.5b-lora.yaml",
                                  "configs/sft-qwen7b-qlora.yaml", "configs/dpo-qwen1.5b-lora.yaml",
                                  "configs/smoke-grpo.yaml", "configs/grpo-qwen1.5b-gsm8k.yaml"])
def test_shipped_configs_load(path):
    load_config(path)


# ---------------------------------------------------------------- GRPO / rewards

from playground import rewards as R  # noqa: E402
from playground.data import set_system_prompt, to_grpo  # noqa: E402


def _c(text):
    return [{"role": "assistant", "content": text}]


def test_to_grpo_shapes():
    assert to_grpo({"prompt": "q", "reference": "a"}) == {"prompt": [{"role": "user", "content": "q"}], "reference": "a"}
    assert to_grpo({"question": "q", "answer": "a"}) == {"prompt": [{"role": "user", "content": "q"}], "reference": "a"}
    assert to_grpo({"messages": [U, A]})["reference"] == "hello"


def test_system_prompt_replaces_existing():
    row = {"prompt": [{"role": "system", "content": "old"}, U], "reference": "a"}
    assert set_system_prompt(row, "new")["prompt"] == [{"role": "system", "content": "new"}, U]


def test_grpo_accepts_sft_datasets_only():
    assert len(load_task_dataset(DatasetConfig(name="toy-json", limit=10, eval_ratio=0), "grpo")["train"]) == 10
    with pytest.raises(ValueError):
        load_task_dataset(DatasetConfig(name="toy-json-pref", limit=10), "grpo")


def test_json_rewards():
    ref = '{"name": "A B", "age": 30, "city": "Oslo", "occupation": "chef"}'
    assert R.json_exact([_c(ref)], [ref]) == [1.0]
    assert R.json_partial([_c(ref)], [ref]) == [1.0]
    half = '{"name": "A B", "age": "30", "city": "Oslo", "occupation": "Chef"}'
    assert R.json_partial([_c(half)], [ref]) == [pytest.approx(0.6)]  # 0.2 format + 0.8 * 2/4 fields
    assert R.json_partial([_c("JSON: " + ref)], [ref]) == [pytest.approx(0.8)]  # right values, extra prose
    assert R.json_partial([_c("no idea")], [ref]) == [0.0]


def test_gsm8k_rewards():
    good = "3 + 4 = 7\n#### 7"
    assert R.gsm8k_answer([_c(good), _c("it is 8")], ["... #### 7", "#### 7"]) == [1.0, 0.0]
    assert R.gsm8k_format([_c(good), _c("the answer is 7")]) == [0.5, 0.0]


def test_text_rewards_and_strings():
    assert R.exact_match(["  Canberra. "], ["canberra"]) == [1.0]
    assert R.contains_reference([_c("I think it is Ottawa")], ["Ottawa"]) == [1.0]


def test_custom_reward_from_file():
    fn = R.load_reward("data/custom/my_rewards.py:capital_city")
    assert fn([_c("Brasilia"), _c("It is Bern"), _c("Paris")], ["Brasília", "Bern", "Rome"]) == [1.0, 0.5, 0.0]
    with pytest.raises(ValueError):
        R.load_reward("nope")


def test_default_rewards_and_batch_check():
    assert [f.__name__ for f in R.resolve_rewards(None, "gsm8k")] == ["gsm8k_answer", "gsm8k_format"]
    with pytest.raises(ValueError, match="No default rewards"):
        R.resolve_rewards(None, "alpaca")
    from playground.train_grpo import check_batch
    check_batch(load_config("configs/grpo-qwen1.5b-gsm8k.yaml"))
    with pytest.raises(ValueError, match="divisible"):
        check_batch(load_config("configs/smoke-grpo.yaml", ["train.batch_size=3"]))
