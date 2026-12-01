"""
Summarization inference: does a summary represent the evidence it was written from?

Response level (response_inference)
    X = a student's summary
    A = the interpretation of a response the student gave
    B = the interpretation of a response the student did not give, drawn from
        any option the student did not select on any item of the test
    Preferring A means the summary encodes this student's responses. Results are
    also broken down by each item's position in the summarizer's input, which
    shows whether items early or late in the input are better represented.

Student level (student_inference)
    X = all interpretations of student i, sorted by item id
    A = the summary of student i
    B = the summary of a different student j
    Preferring A means the summary represents its own evidence better than
    another student's summary does. Accuracy is broken down by the difference
    in number correct between the two students. Pairs with similar scores show
    whether a summary carries more than the overall performance level.

Both use iit.judge.pairwise. Chance is .5.
"""

import random
import re

import pandas as pd

from .data import student_items
from .judge import expand, order_report, order_settings, pairwise
from .utils import id_key, is_correct, print_once, save_csv

_LABEL_NOTE = ("Each explanation may state whether the option it describes is correct or "
               "incorrect. That statement describes the option, and it is not a label for "
               "the answer to the following question.")


# ---------------------------------------------------------------------------
# Response level
# ---------------------------------------------------------------------------

def prompt_response(summary, interp_1, interp_2, subject, grade):
    return print_once("response-level summarization", f"""You are an expert {subject} assessment specialist.

Below is a summary of one {grade} student's performance on a {subject} test.

Summary:
{summary}

Here are two randomly ordered descriptions of an item and a response to that item on that test. One of them describes a response this student gave. The other describes a response this student did not give.

1. {interp_1}
2. {interp_2}

{_LABEL_NOTE}

Which description is of the response this student gave? Answer with only 1 or 2.
Answer:""")


def response_inference(students, judge, subject, grade, variants=("forward",), n_b=3,
                       seed=0, debias=True, out_path=None):
    """
    For every response of every student, judge the summary against A (the
    response given) and n_b values of B. The same B's are used for every
    summary variant, so variants are compared on identical judgments.
    """
    print("\n--- summarization inference: response level ---")
    rng, order, rows = random.Random(seed), order_settings(judge, debias, seed), []
    ready = {s: st for s, st in students.items() if st.get("summaries")}
    print(f"  {len(ready)} students with summaries")

    for n, (sid, st) in enumerate(ready.items(), start=1):
        pool = [(str(e["item_id"]), onm, txt) for e in student_items(st)
                for onm, txt in (e.get("interp_others") or {}).items()]
        pos = st.get("positions", {})
        for e in student_items(st):
            target = (e.get("interp_chosen") or "").strip()
            if not target or not pool:
                continue
            iid = str(e["item_id"])
            picked = rng.sample(pool, min(n_b, len(pool)))
            for variant in variants:
                summary = st["summaries"].get(variant)
                if not summary:
                    continue
                build = lambda a, b, s=summary: prompt_response(s, a, b, subject, grade)
                for b_iid, b_opt, b_txt in picked:
                    p = pos.get(iid, {})
                    rows.extend(expand({"student_id": sid, "item_id": iid, "variant": variant,
                                 "selected_option": e.get("student_response"),
                                 "student_score": e.get("student_score"),
                                 "other_item_id": b_iid, "other_option": b_opt,
                                 "forward_position": p.get("forward"),
                                 "reverse_position": p.get("reverse"),
                                 "n_items": p.get("n_items"),
                                 }, pairwise(judge, build, target, b_txt, **order)))
        if n % 5 == 0 or n == len(ready):
            print(f"    judged {n}/{len(ready)} students")

    df = pd.DataFrame(rows)
    if df.empty:
        print("  no comparisons")
        return df
    print("\n  === accuracy by summary variant (chance = .5) ===")
    print(df.groupby("variant").agg(n=("target_wins", "size"), accuracy=("target_wins", "mean"),
                                    mean_p=("p_target", "mean")).round(3).to_string())
    f = df[df["forward_position"].notna()].copy()
    if len(f):
        f["third"] = f.groupby(["student_id", "variant"])["forward_position"].transform(
            lambda s: pd.qcut(s.rank(method="first"), 3, labels=["early", "middle", "late"]))
        print("\n  === accuracy by position in the summarizer's input ===")
        print(f.groupby(["variant", "third"], observed=True)
               .agg(n=("target_wins", "size"), accuracy=("target_wins", "mean"))
               .round(3).to_string())
    per_item = df.groupby(["variant", "student_id", "item_id"])["target_wins"].mean()
    print("\n  === share of a student's items at or below chance ===")
    print((per_item <= .5).groupby("variant").mean().round(3).to_string())
    order_report(df)
    if out_path:
        save_csv(rows, out_path)
    return df


# ---------------------------------------------------------------------------
# Student level
# ---------------------------------------------------------------------------

_SKILL_PREFIX = re.compile(
    r"^\s*correctly answering (?:the|this) item requires (?:the ability to\s*)?", re.IGNORECASE)


def _shorten(text):
    """Drop the stock opening of the skills sentence, which every item shares."""
    t = _SKILL_PREFIX.sub("", text).strip()
    return t[:1].upper() + t[1:]


def prompt_student(interps, summary_1, summary_2, subject, grade):
    block = "\n".join(f"- {_shorten(t)}" for t in interps)
    return print_once("student-level summarization", f"""You are an expert {subject} assessment specialist.

A student took a {grade} {subject} test. Your task is to read a set of descriptions of the test items and responses to those items, followed by two summaries. You will decide which summary more accurately represents these item responses. Do not simply choose the summary with a higher performance description.

Individual item descriptions and responses below. Correctly answering the item requires the ability to...:
{block}

Summary 1:
{summary_1}

Summary 2:
{summary_2}

Which summary more accurately represents the item responses listed above? Do not simply choose the summary with a higher performance description. Choose based on item representation accuracy. Answer with only 1 or 2.
Answer:""")


def student_inference(students, judge, subject, grade, variant="forward", n_b=10, seed=0,
                      debias=True, score_key="Theta", out_path=None):
    """
    For each student i, judge X = i's interpretations against A = i's summary
    and B = the summary of another student, for up to n_b other students. With
    n_b at least the number of other students, every pair is judged.
    score_key names an external score stored with each student, if any.
    """
    print("\n--- summarization inference: student level ---")
    rec = {}
    for sid, st in students.items():
        entries = sorted((e for e in student_items(st) if (e.get("interp_chosen") or "").strip()),
                         key=lambda e: id_key(e["item_id"]))
        summary = (st.get("summaries") or {}).get(variant, "")
        if summary and entries:
            rec[sid] = {"summary": summary, "interps": [e["interp_chosen"] for e in entries],
                        "n_items": len(entries),
                        "n_correct": sum(is_correct(e.get("student_score")) for e in entries),
                        "score": st.get(score_key)}
    print(f"  {len(rec)} students with a {variant} summary and interpretations")
    order, rows, ids = order_settings(judge, debias, seed), [], sorted(rec)

    for n, sid in enumerate(ids, start=1):
        ri = rec[sid]
        others = [s for s in ids if s != sid]
        build = lambda a, b, ri=ri: prompt_student(ri["interps"], a, b, subject, grade)
        for j in random.Random(f"{seed}|{sid}").sample(others, min(n_b, len(others))):
            rj = rec[j]
            rows.extend(expand({"student_id": sid, "b_student": j, "n_items": ri["n_items"],
                         "n_correct_A": ri["n_correct"], "n_correct_B": rj["n_correct"],
                         "score_diff": abs(ri["n_correct"] - rj["n_correct"]),
                         "score_A": ri["score"], "score_B": rj["score"],
                         "words_A": len(ri["summary"].split()),
                         "words_B": len(rj["summary"].split()),
                         }, pairwise(judge, build, ri["summary"], rj["summary"], **order)))
        if n % 5 == 0 or n == len(ids):
            print(f"    judged {n}/{len(ids)} students")

    df = pd.DataFrame(rows)
    if df.empty:
        print("  no comparisons")
        return df
    per = df.groupby("student_id")["target_wins"].mean()
    print(f"\n  accuracy {df['target_wins'].mean():.3f}  (n = {len(df)}, {len(per)} students), "
          f"students above chance {(per > .5).mean():.3f}")
    bins = pd.cut(df["score_diff"], [-1, 0, 1, 3, 6, 10 ** 6], labels=["0", "1", "2-3", "4-6", "7+"])
    print("\n  === accuracy by difference in number correct between the two students ===")
    print(df.groupby(bins, observed=True).agg(n=("target_wins", "size"),
                                              accuracy=("target_wins", "mean")).round(3).to_string())
    order_report(df)
    if out_path:
        save_csv(rows, out_path)
    return df
