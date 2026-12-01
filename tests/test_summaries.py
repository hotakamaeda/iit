import os

import iit
from iit import aggregation, interpret, summarize, validate_summarization as vs
from tests.fakes import FakeWriter, OverlapJudge, OverlapScorer

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "data")
SUBJ, GRADE = "ELA", "Grade 3"


def _setup():
    items = iit.load_items(os.path.join(DATA, "items.json"))
    interpret.generate_interpretations(items, FakeWriter(), "fake", SUBJ)
    students = iit.load_students(os.path.join(DATA, "students.json"))
    return iit.attach_interpretations(students, items, "fake")


class Counting(FakeWriter):
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, **kw):
        self.calls += 1
        return super().generate(prompt, **kw)


def test_summaries_cache_and_order(tmp_path):
    students = _setup()
    cache = str(tmp_path / "cache.json")
    w = Counting()
    summarize.generate_summaries(students, w, SUBJ, GRADE, variants=("forward", "reverse", "combined"),
                                 cache_path=cache, max_students=4)
    assert w.calls == 12 and "combined" in students["S01"]["summaries"]
    assert "summaries" not in students["S05"]                      # max_students
    pos = students["S01"]["positions"]
    assert pos["101"]["forward"] == 0 and pos["101"]["reverse"] == 12

    # Same prompts come from the cache, with no model at all
    s2 = _setup()
    summarize.generate_summaries(s2, None, SUBJ, GRADE, variants=("forward",), cache_path=cache,
                                 cache_model="fake-writer", max_students=4)
    assert s2["S01"]["summaries"]["forward"] == students["S01"]["summaries"]["forward"]

    # Random order differs by student but is reproducible
    a = summarize.response_sequence(students["S01"], True, rng=__import__("random").Random("0|S01"))
    b = summarize.response_sequence(students["S01"], True, rng=__import__("random").Random("0|S01"))
    assert a == b and [i for i, _ in a] != students["S01"]["summary_item_order"]


def test_nested_summaries_share_full_summary(tmp_path):
    students = _setup()
    cache = str(tmp_path / "cache.json")
    w = Counting()
    summarize.generate_nested_summaries(students, w, SUBJ, GRADE, n_levels=4, n_reps=3,
                                        sort_by_item_id=True, cache_path=cache, max_students=2)
    # S(k) is shared by the 3 replications, so at most 1 + 3 * 3 summaries per student
    assert w.calls <= 2 * (1 + 3 * 3)
    agg = students["S01"]["aggregation"]
    assert len(agg["reps"]) == 3 and set(agg["reps"][0]["summaries"]) == {"13", "12", "11", "10"}
    # The sorted full summary is the same prompt as generate_summaries with sorting
    w2 = Counting()
    summarize.generate_summaries(students, w2, SUBJ, GRADE, sort_by_item_id=True,
                                 cache_path=cache, max_students=2)
    assert w2.calls == 0


def test_response_and_student_inference(tmp_path):
    students = _setup()
    summarize.generate_summaries(students, FakeWriter(), SUBJ, GRADE,
                                 variants=("forward", "reverse"), max_students=6)
    df = vs.response_inference(students, OverlapJudge(), SUBJ, GRADE, variants=("forward", "reverse"),
                               n_b=2, out_path=str(tmp_path / "r.csv"))
    assert len(df) == 6 * 13 * 2 * 2 and df["target_wins"].mean() > .6
    df = vs.student_inference(students, OverlapJudge(), SUBJ, GRADE, n_b=5)
    assert len(df) == 6 * 5 and df["target_wins"].mean() > .6
    assert vs._shorten("Correctly answering the item requires identifying X") == "Identifying X"


def test_aggregation_bertscore_and_llm(tmp_path):
    students = _setup()
    summarize.generate_nested_summaries(students, FakeWriter(), SUBJ, GRADE, n_levels=5, n_reps=2,
                                        max_students=8)
    df = aggregation.score_triplets(students, OverlapScorer())
    assert len(df) == 8 * 2 * 10 and df["target_wins"].mean() > .6
    fit = aggregation.fit_stability(df, n_boot=20)
    assert fit["beta"] > 0 and 0 < fit["table"]["stability"].iloc[0] < 1

    out = str(tmp_path / "llm.csv")
    small = dict(list(students.items())[:2])
    d1 = aggregation.judge_triplets(small, OverlapJudge(), SUBJ, GRADE, out_path=out)
    d2 = aggregation.judge_triplets(small, OverlapJudge(), SUBJ, GRADE, out_path=out)  # resumes
    assert len(d1) == len(d2) == 2 * 2 * 10
