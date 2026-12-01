import copy
import os

import numpy as np

import iit
from iit import interpret, judge, validate_interpretation as vi
from tests.fakes import FakeWriter, OverlapJudge

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "data")


class PositionOnly:
    """Prefers slot 1 or option A regardless of content."""
    def label_logprobs(self, prompt, labels):
        z = np.zeros(len(labels))
        z[0] = 2.0
        return z - np.logaddexp.reduce(z)


def test_pairwise_removes_position_bias():
    r = judge.pairwise(PositionOnly(), lambda a, b: f"1. {a}\n2. {b}", "x", "y")
    assert abs(r["target_adv"]) < 1e-12 and abs(r["p_target"] - .5) < 1e-12
    assert r["position_effect"] > 0


def test_rotated_choice_removes_position_bias():
    opts = [("A", "red"), ("B", "blue"), ("C", "green"), ("D", "gold")]
    res = judge.rotated_choice(PositionOnly(), lambda o: str(o), opts)
    assert np.allclose(list(res["probs"].values()), .25)


def test_extract_json():
    assert interpret.extract_json('Sure!\n```json\n{"skills": "x"}\n``` ok') == {"skills": "x"}
    assert interpret.extract_json("no json here") is None


def test_interpret_and_validate_end_to_end(tmp_path):
    items = iit.load_items(os.path.join(DATA, "items.json"))
    failed = interpret.generate_interpretations(items, FakeWriter(), "fake", "ELA",
                                                out_path=str(tmp_path / "fake.json"))
    assert not failed and all(it["interpretations"]["fake"] for it in items.values())

    # A rerun loads every item from the cache
    items2 = iit.load_items(os.path.join(DATA, "items.json"))
    assert interpret.generate_interpretations(items2, FakeWriter(), "fake", "ELA",
                                              out_path=str(tmp_path / "fake.json")) == []

    j = OverlapJudge()
    df = vi.item_pairwise(items, j, "ELA", sources=["fake"], n_matched=2, n_unmatched=2)
    assert df["target_wins"].mean() > .7
    df = vi.option_pairwise(items, j, "ELA", sources=["fake", "human"], n_within=1,
                            n_matched=1, n_unmatched=1, out_path=str(tmp_path / "opt.csv"))
    assert (tmp_path / "opt.csv").exists()
    assert df.loc[df.comparison == "within_item", "target_wins"].mean() > .5
    vi.item_agreement(items, j, "ELA", source="fake", n_matched=2, n_unmatched=2)
    vi.option_agreement(items, j, "ELA", source="fake", n_within=1, n_matched=1, n_unmatched=1)


def test_attach_interpretations():
    items = iit.load_items(os.path.join(DATA, "items.json"))
    interpret.generate_interpretations(items, FakeWriter(), "fake", "ELA")
    students = iit.load_students(os.path.join(DATA, "students.json"))
    iit.attach_interpretations(students, items, "fake")
    entry = students["S01"]["item_groups"]["set1"]["items"][0]
    assert entry["interp_chosen"].startswith("Correctly answering")
    assert len(entry["interp_others"]) == 3


def test_api_label_logprobs_parsing():
    from types import SimpleNamespace as NS
    llm = iit.APILLM.__new__(iit.APILLM)
    llm.model_id, llm.top_logprobs, llm.logprobs = "m", 20, None
    top = [NS(token="1", logprob=-0.2), NS(token=" 2", logprob=-1.9), NS(token="The", logprob=-4.0)]
    llm._chat = lambda prompt, n, **kw: NS(choices=[NS(logprobs=NS(content=[NS(top_logprobs=top)]))])
    lp = llm.label_logprobs("x", ["1", "2"])
    assert abs((lp[0] - lp[1]) - 1.7) < 1e-9
    lp = llm.label_logprobs("x", ["1", "3"])                 # "3" missing, floor = -5.0
    assert abs((lp[0] - lp[1]) - 4.8) < 1e-9


def test_parse_label():
    from iit.llm import parse_label
    assert parse_label("2", ["1", "2"]) == "2"
    assert parse_label("**1**. Because", ["1", "2"]) == "1"
    assert parse_label("The answer is 2.", ["1", "2"]) == "2"
    assert parse_label("C: green", list("ABCD")) == "C"
    assert parse_label("unsure", ["1", "2"]) is None


def _api(answer_fn):
    """An APILLM whose API refuses log-probabilities and answers with answer_fn(prompt)."""
    from types import SimpleNamespace as NS
    llm = iit.APILLM.__new__(iit.APILLM)
    llm.model_id, llm.logprobs, llm.text_orders = "m", None, "separate"

    def chat(prompt, n, **kw):
        if kw.get("logprobs"):
            raise RuntimeError("logprobs not supported")
        return NS(choices=[NS(message=NS(content=answer_fn(prompt)))])
    llm._chat = chat
    return llm


def test_text_mode_separate_and_random_orders(capsys):
    import random
    build = lambda a, b: f"1. {a}\n2. {b}"
    llm = _api(lambda p: "1" if p.startswith("1. right") else "2")      # always picks "right"
    r = judge.pairwise(llm, build, "right", "wrong", rng=random.Random(0))
    out = capsys.readouterr().out
    assert "Log-probabilities could not be read" in out and 'text_orders="separate"' in out
    rows = judge.expand({"pair": 7}, r)                                    # default: one row per order
    assert [x["order_used"] for x in rows] == [1, 2] and all(x["pair"] == 7 for x in rows)
    assert all(x["target_wins"] == 1.0 and x["orders_agree"] == 1 for x in rows)
    assert rows[0]["answer_1"] == "1" and rows[0]["answer_2"] == "2"

    pos = _api(lambda p: "1")                                            # position only
    rows = judge.expand({}, judge.pairwise(pos, build, "right", "wrong"))
    assert [x["target_wins"] for x in rows] == [1.0, 0.0] and rows[0]["orders_agree"] == 0

    pos.text_orders = "random"                                           # one random order per pair
    wins = [judge.pairwise(pos, build, "right", "wrong", rng=random.Random(s))["target_wins"]
            for s in range(40)]
    assert set(wins) == {0.0, 1.0} and 0.2 < np.mean(wins) < 0.8
    a = judge.pairwise(pos, build, "right", "wrong", rng=random.Random(0))
    b = judge.pairwise(pos, build, "right", "wrong", rng=random.Random(0))
    assert a["order_used"] == b["order_used"] and len(judge.expand({}, a)) == 1

    opts = [("A", "x"), ("B", "y"), ("C", "z"), ("D", "w")]
    letters = _api(lambda p: "A")
    res = judge.rotated_choice(letters, str, opts)
    parts = res["separate_rows"]
    assert len(parts) == 4 and sorted(p["rotation_used"] for p in parts) == [0, 1, 2, 3]
    assert sorted(max(p["probs"], key=p["probs"].get) for p in parts) == ["A", "B", "C", "D"]
    letters.text_orders = "random"
    res = judge.rotated_choice(letters, str, opts, rng=random.Random(1))
    assert sorted(res["probs"].values()) == [0, 0, 0, 1] and res["rotations_agree"] == 0


def test_debias_off_runs_one_order(capsys):
    import random
    calls = []

    class Counting(PositionOnly):
        def label_logprobs(self, prompt, labels):
            calls.append(prompt)
            return super().label_logprobs(prompt, labels)
    judge.start_run(Counting(), debias=False, seed=7)
    assert "Debiasing is off" in capsys.readouterr().out
    r = judge.pairwise(Counting(), lambda a, b: f"{a}|{b}", "x", "y", debias=False,
                       rng=random.Random(7))
    assert len(calls) == 1 and r["order_used"] in (1, 2) and r["debiased"] == 0


def test_api_single_token_logprobs_fall_back_to_text():
    import random
    from types import SimpleNamespace as NS
    llm = iit.APILLM.__new__(iit.APILLM)
    llm.model_id, llm.logprobs, llm.top_logprobs, llm.text_orders = "m", None, 5, "separate"

    def chat(prompt, n, **kw):
        ans = "1" if prompt.startswith("1. right") else "2"
        if kw.get("logprobs"):
            top = [NS(token=ans, logprob=0.0)]                          # only the chosen token
            return NS(choices=[NS(logprobs=NS(content=[NS(top_logprobs=top)]))])
        return NS(choices=[NS(message=NS(content=ans))])
    llm._chat = chat
    r = judge.pairwise(llm, lambda a, b: f"1. {a}\n2. {b}", "right", "wrong", rng=random.Random(0))
    rows = judge.expand({}, r)
    assert llm.logprobs is False and all(x["mode"] == "text" and x["target_wins"] == 1.0 for x in rows)


def test_floored_labels_are_counted_and_reported(capsys):
    import pandas as pd
    from types import SimpleNamespace as NS
    llm = iit.APILLM.__new__(iit.APILLM)
    llm.model_id, llm.logprobs, llm.top_logprobs = "m", None, 5
    top = [NS(token=t, logprob=v) for t, v in
           [("1", -0.01), ("The", -5.0), ("**", -6.0), ("One", -7.0), ("I", -8.0)]]   # "2" missing
    llm._chat = lambda prompt, n, **kw: NS(choices=[NS(logprobs=NS(content=[NS(top_logprobs=top)]))])
    r = judge.pairwise(llm, lambda a, b: f"1. {a}\n2. {b}", "x", "y")
    assert r["mode"] == "logprobs" and r["labels_floored"] == 2 and r["position_effect"] > 0
    judge.order_report(pd.DataFrame([r]))
    assert "not among" in capsys.readouterr().out


def test_validation_without_human_interpretations(capsys):
    items = iit.load_items(os.path.join(DATA, "items.json"))
    for it in items.values():                                  # no human interpretations at all
        it.pop("evidence_statement", None)
        for o in it["options"]:
            o.pop("rationale", None)
    interpret.generate_interpretations(items, FakeWriter(), "qwen", "ELA")
    interpret.generate_interpretations(items, FakeWriter(), "gemma", "ELA",
                                       prompt=interpret.prompt_alternate)
    j = OverlapJudge()
    df = vi.item_pairwise(items, j, "ELA", sources=["qwen", "gemma"], n_matched=1, n_unmatched=1)
    assert set(df["comparison"]) == {"same_item_other_source", "cross_item"}
    df = vi.item_agreement(items, j, "ELA", source="qwen", reference="gemma", n_matched=1, n_unmatched=2)
    assert len(df) == 13 * 2 + 6 and df["target_wins"].mean() > .6      # 6 items have a same-cell partner
    df = vi.option_agreement(items, j, "ELA", source="qwen", reference="gemma", n_within=1,
                             n_matched=1, n_unmatched=1)
    assert len(df) > 0 and df["target_wins"].mean() > .6
    capsys.readouterr()
    df = vi.item_agreement(items, j, "ELA", source="qwen", reference="human")
    assert df.empty and "No items have human" in capsys.readouterr().out


def test_missing_local_packages_give_install_instructions():
    import importlib.util
    import pytest
    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ImportError, match=r"iit\[local\]"):
            iit.LocalLLM("any/model")
    if importlib.util.find_spec("bert_score") is None:
        from iit.similarity import BERTScoreJudge
        with pytest.raises(ImportError, match=r"iit\[local\]"):
            BERTScoreJudge()
