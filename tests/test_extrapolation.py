import os
import random

import numpy as np

import iit
from iit import (interpret, predict_responses as pr, score_btl, summarize,
                 validate_generalization as vg)
from iit.utils import is_correct
from tests.fakes import FakeWriter, OverlapJudge
from tests.test_core import _api

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "data")
SUBJ, GRADE = "ELA", "Grade 3"


def _setup(n=6):
    items = iit.load_items(os.path.join(DATA, "items.json"))
    interpret.generate_interpretations(items, FakeWriter(), "fake", SUBJ)
    interpret.generate_interpretations(items, FakeWriter(), "fake2", SUBJ,
                                       prompt=interpret.prompt_alternate)
    students = iit.load_students(os.path.join(DATA, "students.json"))
    students = dict(list(students.items())[:n])
    return items, iit.attach_interpretations(students, items, "fake")


def test_versions_and_agreement(tmp_path):
    items, students = _setup()
    w = FakeWriter()
    summarize.generate_summaries(students, w, SUBJ, GRADE, sort_by_item_id=True)
    summarize.generate_summaries(students, w, SUBJ, GRADE, sort_by_item_id=True,
                                 prompt=summarize.prompt_summary_alternate,
                                 items=items, source="fake2", prefix="gemma_")
    summarize.generate_rewrites(students, w, SUBJ, GRADE, source_key="forward")
    summarize.generate_rewrites(students, w, SUBJ, GRADE, source_key="gemma_forward",
                                wording="alternate")
    v = students["S01"]["summaries"]
    assert set(v) == {"forward", "forward_short", "forward_student", "gemma_forward",
                      "gemma_forward_short", "gemma_forward_student"}
    assert v["forward_short"].startswith("Rewrite.") and "Would you" not in v["forward_short"]

    out = str(tmp_path / "agree.csv")
    xs, abs_ = ["forward", "forward_short"], ["forward", "forward_short", "gemma_forward"]
    df = vg.version_agreement(students, OverlapJudge(), SUBJ, GRADE, xs, abs_, n_b=3, out_path=out)
    assert len(df) == 6 * 3 * 4 and df["target_wins"].mean() > .6
    again = vg.version_agreement(students, OverlapJudge(), SUBJ, GRADE, xs, abs_, n_b=3, out_path=out)
    assert len(again) == len(df)


class LevelJudge:
    """Prefers the summary with more 'good' in it, plus a position bias."""
    model_id = "level-judge"

    def label_logprobs(self, prompt, labels):
        s1, s2 = prompt.split("Summary 1:")[1].split("Summary 2:")
        z = np.array([s1.count("good"), s2.split("Which student")[0].count("good")], float)
        z[0] += .5
        return z - np.logaddexp.reduce(z)


def test_btl_recovers_levels(tmp_path):
    students = iit.load_students(os.path.join(DATA, "students.json"))
    for sid, st in students.items():
        nc = sum(is_correct(e["student_score"]) for g in st["item_groups"].values() for e in g["items"])
        st["summaries"] = {"main": f"Student {sid}. " + "good " * nc,
                           "short": f"{sid} " + "good " * max(nc - 1, 0)}
    out = str(tmp_path / "btl.csv")
    j = score_btl.btl_judgments(students, LevelJudge(), SUBJ, GRADE, versions=("main", "short"),
                                n_within="all", n_between=2, out_path=out)
    n = len(students)
    assert (j["pair_type"] == "within").sum() == 2 * n * (n - 1) // 2
    scores = score_btl.score_btl(j, students, score_key="Theta")
    main = scores[scores.version == "main"]
    assert main["btl"].corr(main["Theta"].astype(float)) > .6
    again = score_btl.btl_judgments(students, LevelJudge(), SUBJ, GRADE, versions=("main", "short"),
                                    n_within="all", n_between=2, out_path=out)
    assert len(again) == len(j)


def test_predict_responses_both_modes(tmp_path):
    items, students = _setup(n=4)
    summarize.generate_summaries(students, FakeWriter(), SUBJ, GRADE)
    out = str(tmp_path / "pred.csv")
    pred, base = pr.predict_responses(students, items, OverlapJudge(), SUBJ, GRADE,
                                      out_path=out, baseline_path=str(tmp_path / "b.csv"))
    assert len(pred) == 4 * 13 and len(base) == 13 and (pred["mode"] == "logprobs").all()
    assert np.allclose(pred["probs"].map(lambda s: sum(__import__("json").loads(s).values())), 1)
    again, _ = pr.predict_responses(students, items, OverlapJudge(), SUBJ, GRADE, baseline=False,
                                    out_path=out)
    assert len(again) == len(pred)

    text = _api(lambda p: "B")                       # text mode, always answers B
    pred, base = pr.predict_responses(students, items, text, SUBJ, GRADE)
    assert len(pred) == 4 * 13 * 4 and len(base) == 13 * 4          # one row per rotation
    assert (pred["mode"] == "text").all() and pred["pred_option"].notna().all()
    assert set(pred["rotations_agree"].dropna()) == {0}
    out2 = str(tmp_path / "pred_text.csv")
    pr.predict_responses(students, items, text, SUBJ, GRADE, baseline=False, out_path=out2)
    again, _ = pr.predict_responses(students, items, text, SUBJ, GRADE, baseline=False, out_path=out2)
    assert len(again) == 4 * 13 * 4                                   # resume keeps every rotation
    text.text_orders = "random"
    pred, _ = pr.predict_responses(students, items, text, SUBJ, GRADE, baseline=False)
    assert len(pred) == 4 * 13


def test_different_numbers_of_options():
    from iit import validate_interpretation as vi
    items, students = _setup(n=3)
    items["103"]["options"] = items["103"]["options"][:3]                      # A-C, key B
    items["106"]["options"].append({"name": "E", "text": "to let sunlight in", "is_correct": False,
                                    "rationale": "This option is incorrect because the passage says nothing about light."})
    items["109"]["options"] = [o for o in items["109"]["options"] if o["name"] in "AC"]  # 2 options
    for it in items.values():
        it["interpretations"] = {}
    interpret.generate_interpretations(items, FakeWriter(), "fake", SUBJ)
    assert len(items["106"]["interpretations"]["fake"]["options"]) == 5
    assert len(items["109"]["interpretations"]["fake"]["options"]) == 2
    for st in students.values():                       # keep responses within each item's options
        for g in st["item_groups"].values():
            for e in g["items"]:
                names = [o["name"] for o in items[e["item_id"]]["options"]]
                if e["student_response"] not in names:
                    e["student_response"] = names[-1]
    iit.attach_interpretations(students, items, "fake")
    vi.option_pairwise(items, OverlapJudge(), SUBJ, sources=["fake"], n_within=2, n_matched=1, n_unmatched=1)
    summarize.generate_summaries(students, FakeWriter(), SUBJ, GRADE)
    pred, base = pr.predict_responses(students, items, OverlapJudge(), SUBJ, GRADE)
    sizes = pred.groupby("item_id")["probs"].first().map(lambda s: len(__import__("json").loads(s)))
    assert sizes["103"] == 3 and sizes["106"] == 5 and sizes["109"] == 2
    text = _api(lambda p: "E")
    pred, _ = pr.predict_responses(students, items, text, SUBJ, GRADE, baseline=False)
    assert pred.set_index("item_id").loc["106", "pred_option"].notna().all()


def test_text_mode_separate_rows_resume_everywhere(tmp_path):
    from iit import aggregation
    items, students = _setup(n=4)
    summarize.generate_summaries(students, FakeWriter(), SUBJ, GRADE)
    summarize.generate_rewrites(students, FakeWriter(), SUBJ, GRADE, kinds=("short",))
    summarize.generate_nested_summaries(students, FakeWriter(), SUBJ, GRADE, n_levels=4, n_reps=1)
    text = _api(lambda p: "1")                       # always answers 1: pure position bias
    runs = [
        lambda o: vg.version_agreement(students, text, SUBJ, GRADE, ["forward"],
                                       ["forward", "forward_short"], n_b=2, out_path=o),
        lambda o: score_btl.btl_judgments(students, text, SUBJ, GRADE, versions=("forward",),
                                          out_path=o),
        lambda o: aggregation.judge_triplets(students, text, SUBJ, GRADE, out_path=o),
    ]
    for i, run in enumerate(runs):
        out = str(tmp_path / f"r{i}.csv")
        first, again = run(out), run(out)
        assert len(again) == len(first) and set(first["order_used"]) == {1, 2}
        assert first["target_wins"].mean() == .5          # position bias cancels across the two rows
    j = score_btl.btl_judgments(students, text, SUBJ, GRADE, versions=("forward",))
    assert np.allclose(score_btl.score_btl(j)["btl"], 0)  # pure position bias carries no information
