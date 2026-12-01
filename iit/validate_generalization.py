"""
Generalization: do summaries of the same student agree across writers and versions?

Each student can have several summaries in student["summaries"], for example
a summary from each of two writers and rewrites of each (iit.summarize). For a
reference version x and another version v,

    X = student i's summary in version x
    A = student i's summary in version v
    B = student j's summary in version v

so A and B always share a writer and version and differ only in the student.
The judge picks the summary that describes the same student as X. Accuracy above
.5 means the two versions agree about who the student is. Results form a matrix
of reference version by version of A and B. The same students j are used in
every cell, so cells are paired.
"""

import random

import pandas as pd

from .judge import expand, order_report, order_settings, pairwise
from .utils import print_once, previous_rows, save_csv, text_hash

_KEY = ["x_version", "ab_version", "student_id", "b_student", "texts"]


def prompt_agreement(reference, summary_1, summary_2, subject, grade):
    return print_once("agreement", f"""You are an expert {subject} assessment specialist.

Below is a reference summary of a {grade} student's {subject} performance.

Reference summary:
{reference}

Here are two randomly ordered summaries of {grade} students' {subject} performance. One describes the same student as the reference, and the other describes a different student.

1. {summary_1}
2. {summary_2}

Which of the two summaries describes the same student as the reference summary? Answer with only 1 or 2.
Answer:""")


def version_agreement(students, judge, subject, grade, x_versions, ab_versions, n_b=15,
                      seed=0, debias=True, out_path=None, save_every=200):
    """
    Judge every reference version in x_versions against every other version in
    ab_versions, with n_b partner students j per student. Judgments are saved
    every save_every and a rerun resumes from out_path. A saved judgment is
    reused only if its three summaries are unchanged.
    """
    print("\n--- generalization: agreement across summary versions ---")
    needed = set(x_versions) | set(ab_versions)
    V = {sid: st.get("summaries") or {} for sid, st in students.items()}
    ready = sorted(s for s, v in V.items() if all(v.get(k) for k in needed))
    print(f"  {len(ready)} students with all {len(needed)} versions")

    partners = {s: random.Random(f"{seed}|{s}").sample([o for o in ready if o != s],
                                                        min(n_b, len(ready) - 1))
                for s in ready}
    tasks = []
    for xv in x_versions:
        for av in ab_versions:
            if av == xv:
                continue
            for sid in ready:
                for j in partners[sid]:
                    x, a, b = V[sid][xv], V[sid][av], V[j][av]
                    tasks.append({"x_version": xv, "ab_version": av, "student_id": sid,
                                  "b_student": j, "texts": text_hash(x, a, b),
                                  "X": x, "A": a, "B": b})
    wanted = {tuple(t[c] for c in _KEY) for t in tasks}
    rows = previous_rows(out_path, _KEY, wanted, {"student_id": str, "b_student": str})
    done = {tuple(r[c] for c in _KEY) for r in rows}
    todo = [t for t in tasks if tuple(t[c] for c in _KEY) not in done]
    print(f"  {len(tasks)} judgments, {len(rows)} already made, {len(todo)} to make")

    order = order_settings(judge, debias, seed)
    for n, t in enumerate(todo, start=1):
        build = lambda a, b, x=t["X"]: prompt_agreement(x, a, b, subject, grade)
        rows.extend(expand({**{c: t[c] for c in _KEY},
                     "words_X": len(t["X"].split()), "words_A": len(t["A"].split()),
                     "words_B": len(t["B"].split()),
                     }, pairwise(judge, build, t["A"], t["B"], **order)))
        if out_path and n % save_every == 0:
            save_csv(rows, out_path)
        if n % 200 == 0 or n == len(todo):
            print(f"    judged {n}/{len(todo)}")

    df = pd.DataFrame(rows)
    if df.empty:
        print("  no comparisons")
        return df
    print("\n  === accuracy, rows = reference version, columns = version of A and B ===")
    m = df.pivot_table(index="x_version", columns="ab_version", values="target_wins", aggfunc="mean")
    print(m.reindex(index=[v for v in x_versions if v in m.index],
                    columns=[v for v in ab_versions if v in m.columns]).round(3).to_string())
    order_report(df)
    if out_path:
        save_csv(rows, out_path)
    return df
