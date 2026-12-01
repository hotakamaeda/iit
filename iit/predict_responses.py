"""
Extrapolation: predicting item responses from a summary.

If a summary retains information about the domain, a judge who reads only the
summary should be able to predict how the student answered each item. The
judge sees one summary and one item, including its passage, and answers as the
student described in the summary.

Options are presented in every cyclic rotation with iit.judge.rotated_choice,
so each option appears once in each position. With log-probabilities, the
rotations are combined into the probability that the student selects each
option. With text answers, one rotation chosen at random gives the prediction.

Comparisons
    own student      the prediction against the response the student gave
    other students   the same prediction against every other student's
                     responses. All students took the same items, so this
                     control needs no extra judgments.
    no summary       each item judged once without a summary (baseline=True),
                     which shows what the judge predicts from the item alone

Language models tend to answer correctly even when asked to answer as a weaker
student. Compare pred_pct_correct with actual_pct_correct. The student-level
correlation of expected and observed number correct is not affected by this
shift.
"""

import json
import os

import numpy as np
import pandas as pd

from .data import student_items
from .judge import order_settings, rotated_choice
from .utils import id_key, is_correct, print_once, save_csv


def _blocks(item, options):
    stim = (item.get("stim") or "").strip()
    passage = f"Passage:\n{stim}\n\n" if stim else ""
    opts = "\n".join(f"{l}: {t}" for l, t in options)
    letters = ", ".join(l for l, _ in options[:-1]) + f", or {options[-1][0]}"
    return passage, opts, letters


def prompt_response(summary, item, options, subject, grade):
    """options is a list of (letter, option_text) in presentation order."""
    passage, opts, letters = _blocks(item, options)
    return print_once("response prediction", f"""You are a {grade} student taking a {subject} test. The summary below describes your performance on this test, including the skills you have and the mistakes you tend to make.

Summary:
{summary}

Answer the following item the way the student described in the summary would answer it. If the summary suggests that this student would answer incorrectly, select the option this student would select.

{passage}Item:
{(item.get('prompt') or '').strip()}

Options:
{opts}

Which option do you select? Answer with only {letters}.
Answer:""")


def prompt_response_baseline(item, options, subject, grade):
    passage, opts, letters = _blocks(item, options)
    return print_once("response prediction baseline", f"""You are a typical {grade} student taking a {subject} test. Answer the following item the way a typical {grade} student would answer it.

{passage}Item:
{(item.get('prompt') or '').strip()}

Options:
{opts}

Which option do you select? Answer with only {letters}.
Answer:""")


def _parts(res):
    """One result per row: every rotation when rotations are saved separately."""
    return res.get("separate_rows") or [res]


def _result(res, item):
    probs, key = res["probs"], item["correct_option"]
    pred = max(probs, key=probs.get) if probs else None
    return {"mode": res["mode"], "debiased": res["debiased"], "correct_option": key,
            "pred_option": pred, "pred_prob": probs[pred] if probs else None,
            "pred_correct": None if pred is None else int(pred == key),
            "p_correct": probs.get(key) if probs else None,
            "probs": json.dumps(probs), "text_orders": res.get("text_orders"),
            "rotation_used": res["rotation_used"],
            "rotations_agree": res.get("rotations_agree"),
            "labels_floored": res.get("labels_floored", 0),
            "by_rotation": json.dumps(res["by_rotation"])}


def predict_responses(students, items, judge, subject, grade, versions=("forward",),
                      baseline=True, seed=0, debias=True, score_key="Theta",
                      out_path=None, baseline_path=None, save_every=100):
    """
    Predict every student's response to every item from each summary version.
    Returns (predictions, baseline) as DataFrames. Rerunning resumes from
    out_path for (student, version, item) combinations already predicted.
    """
    print("\n--- extrapolation: predicting item responses ---")
    order = order_settings(judge, debias, seed)
    order.pop("seed")

    def options(item):
        return [(o["name"], o["text"]) for o in item["options"]]

    base_rows = []
    if baseline:
        ids = sorted({str(e["item_id"]) for st in students.values() for e in student_items(st)},
                     key=id_key)
        for iid in ids:
            item = items[iid]
            res = rotated_choice(judge, lambda o, it=item: prompt_response_baseline(it, o, subject, grade),
                                 options(item), seed=seed, **order)
            base_rows += [{"item_id": iid, **_result(r, item)} for r in _parts(res)]
        if baseline_path:
            save_csv(base_rows, baseline_path)

    prev = {}                                   # all rows of a prediction, one per rotation if separate
    if out_path and os.path.exists(out_path):
        for r in pd.read_csv(out_path, dtype={"student_id": str, "item_id": str}).to_dict("records"):
            prev.setdefault((r["student_id"], r["version"], r["item_id"]), []).append(r)
    rows, n_new = [], 0
    for n_st, (sid, st) in enumerate(students.items(), start=1):
        for v in versions:
            summary = (st.get("summaries") or {}).get(v)
            if not summary:
                continue
            for e in student_items(st):
                iid, actual = str(e["item_id"]), str(e.get("student_response", ""))
                if (sid, v, iid) in prev:
                    rows += prev[(sid, v, iid)]
                    continue
                item = items[iid]
                res = rotated_choice(judge, lambda o, it=item: prompt_response(summary, it, o, subject, grade),
                                     options(item), seed=seed, **order)
                for part in _parts(res):
                    r = _result(part, item)
                    probs = part["probs"] or {}
                    rows.append({"student_id": sid, "version": v, "item_id": iid,
                                 "actual_option": actual,
                                 "actual_correct": int(is_correct(e.get("student_score"))),
                                 **r, "p_actual": probs.get(actual) if probs else None,
                                 "match": None if r["pred_option"] is None else int(r["pred_option"] == actual)})
                n_new += 1
                if out_path and n_new % save_every == 0:
                    save_csv(rows, out_path)
        if n_st % 5 == 0 or n_st == len(students):
            print(f"    {n_st}/{len(students)} students")
    print(f"  {n_new} new predictions")
    pred, base = pd.DataFrame(rows), pd.DataFrame(base_rows)
    if out_path:
        save_csv(rows, out_path)
    summarize_predictions(pred, base, students, score_key)
    return pred, base


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _other_students(d):
    """
    Each prediction scored against the responses of every other student to the
    same item, averaged over predictions.
    """
    actual = d.drop_duplicates(["student_id", "item_id"])[["student_id", "item_id", "actual_option"]]
    counts = actual.groupby(["item_id", "actual_option"]).size().to_dict()
    n_item = actual.groupby("item_id").size().to_dict()
    rates = []
    for r in d.itertuples():
        others = n_item[r.item_id] - 1
        if others > 0:
            same = counts.get((r.item_id, r.pred_option), 0) - int(r.actual_option == r.pred_option)
            rates.append(same / others)
    return float(np.mean(rates)) if rates else float("nan")


def _distractor_match(d):
    """Among wrong responses, how often the most probable wrong option is the one chosen."""
    hits = []
    for r in d[d["actual_correct"] == 0].to_dict("records"):
        probs = json.loads(r["probs"]) if isinstance(r["probs"], str) else None
        if not probs or r["actual_option"] == r["correct_option"]:
            continue
        wrong = {k: v for k, v in probs.items() if k != r["correct_option"]}
        if len(set(wrong.values())) <= 1:              # no preference among distractors
            continue
        hits.append(max(wrong, key=wrong.get) == r["actual_option"])
    return (float(np.mean(hits)) if hits else float("nan")), len(hits)


def summarize_predictions(pred, base, students=None, score_key="Theta"):
    if pred.empty:
        print("  no predictions")
        return
    d = pred.dropna(subset=["pred_option"]).copy()
    d["correct_agree"] = (d["pred_correct"] == d["actual_correct"]).astype(int)
    print("\n  === agreement with the student's actual responses ===")
    rows = []
    for v, g in d.groupby("version"):
        dm, n_dm = _distractor_match(g)
        rows.append({"version": v, "option_match": g["match"].mean(),
                     "option_match_other_students": _other_students(g),
                     "correct_agree": g["correct_agree"].mean(),
                     "pred_pct_correct": g["pred_correct"].mean(),
                     "actual_pct_correct": g["actual_correct"].mean(),
                     "distractor_match": dm, "n_distractor": n_dm})
    print(pd.DataFrame(rows).set_index("version").round(3).to_string())
    k = d["probs"].map(lambda s: len(json.loads(s))).mean()
    print(f"    chance option match about {1 / k:.3f}, chance distractor match about {1 / (k - 1):.3f}")

    if not base.empty:
        b = d.merge(base[["item_id", "pred_option", "probs"]]
                    .rename(columns={"pred_option": "base_option", "probs": "base_probs"}), on="item_id")
        b = b[b["version"] == b["version"].iloc[0]]
        bd = b.assign(probs=b["base_probs"])
        dm, _ = _distractor_match(bd)
        print("\n  === no-summary baseline (the same prediction for every student) ===")
        print(f"    option match {(b['base_option'] == b['actual_option']).mean():.3f}, "
              f"predicted correct on {base['pred_correct'].mean():.3f} of items, "
              f"distractor match {dm:.3f}")

    per = (d.groupby(["version", "student_id", "item_id"])            # rotations of one item averaged
             .agg(p_correct=("p_correct", "mean"), actual_correct=("actual_correct", "first"))
             .groupby(["version", "student_id"])
             .agg(expected=("p_correct", "sum"), observed=("actual_correct", "sum"))
             .reset_index())
    print("\n  === by student: expected number correct (sum of p_correct) ===")
    out = []
    for v, g in per.groupby("version"):
        r = {"version": v, "r_expected_observed": g["expected"].corr(g["observed"]),
             "mean_expected": g["expected"].mean(), "mean_observed": g["observed"].mean()}
        if students is not None:
            ext = g["student_id"].map({s: st.get(score_key) for s, st in students.items()})
            if ext.notna().any():
                r[f"r_expected_{score_key}"] = g["expected"].corr(ext.astype(float))
        out.append(r)
    print(pd.DataFrame(out).set_index("version").round(3).to_string())
    if (d["mode"] == "text").any():
        print("  note: with text answers, p_correct is 0 or 1 per row. With separate rotations, "
              "expected number correct averages the rotations of each item.")
