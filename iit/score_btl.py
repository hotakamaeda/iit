"""
Extrapolation: scoring summaries with a Bradley-Terry-Luce (BTL) model.

A judge compares two summaries of different students and picks the one that
shows higher performance. A BTL model fit to these comparisons places every
summary on one scale, which can then be related to other measures such as IRT
ability estimates.

Several summary versions (writers and rewrites) can be scored on one scale.
Comparisons within a version pair every student with every other student
(n_within="all"), or draw n_within random rounds. Between-version rounds
(n_between) pair summaries of different versions, which links the versions.
Each round pairs every summary at most once, and a pair is never judged twice.

Comparisons are made with iit.judge.pairwise, with summary a as the target, so
target_wins is 1 when a was judged higher. Judgments are saved every
save_every and a rerun resumes from out_path.
"""

import random

import numpy as np
import pandas as pd

from .judge import expand, order_report, order_settings, pairwise
from .utils import print_once, previous_rows, save_csv, text_hash

_KEY = ["a_id", "b_id", "texts"]


def prompt_btl(summary_1, summary_2, subject, grade):
    focus = f"Judge the students' overall {subject} performance."
    return print_once("btl", f"""You are an expert {subject} assessment specialist.

Below are summaries of two different {grade} students' {subject} performance. {focus}

Summary 1:
{summary_1}

Summary 2:
{summary_2}

{focus}

Which student shows higher overall {subject} performance? Answer with only 1 or 2.
Answer:""")


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

def _entities(students, versions):
    return [{"id": f"{sid}|{v}", "student_id": sid, "version": v, "text": st["summaries"][v]}
            for sid, st in students.items() for v in versions
            if (st.get("summaries") or {}).get(v)]


def _round(pool, rng, ok):
    """Randomly pair the entities in pool, each at most once, where ok(a, b)."""
    pool = list(pool)
    rng.shuffle(pool)
    pairs = []
    while len(pool) >= 2:
        a = pool.pop()
        j = next((i for i in range(len(pool) - 1, -1, -1) if ok(a, pool[i])), None)
        if j is not None:
            pairs.append((a, pool.pop(j)))
    return pairs


def pair_schedule(ents, n_within="all", n_between=5, seed=0):
    """[(pair_type, a, b), ...] of entity indexes, without repeated pairs."""
    stu = [e["student_id"] for e in ents]
    ver = [e["version"] for e in ents]
    by_ver = {}
    for i, v in enumerate(ver):
        by_ver.setdefault(v, []).append(i)
    rng_w, rng_b = random.Random(f"{seed}|within"), random.Random(f"{seed}|between")
    sched = []
    for v in sorted(by_ver):
        idx = by_ver[v]
        if n_within == "all":
            sched += [("within", *((a, b) if rng_w.random() < .5 else (b, a)))
                      for i, a in enumerate(idx) for b in idx[i + 1:] if stu[a] != stu[b]]
        else:
            for _ in range(n_within):
                sched += [("within", a, b) for a, b in _round(idx, rng_w,
                                                              lambda x, y: stu[x] != stu[y])]
    if len(by_ver) > 1:
        for _ in range(n_between):
            sched += [("between", a, b) for a, b in
                      _round(range(len(ents)), rng_b,
                             lambda x, y: stu[x] != stu[y] and ver[x] != ver[y])]
    seen, out = set(), []
    for p in sched:
        k = frozenset(p[1:])
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# Judgments
# ---------------------------------------------------------------------------

def btl_judgments(students, judge, subject, grade, versions=("forward",), n_within="all",
                  n_between=5, seed=0, debias=True, out_path=None, save_every=200):
    """Judge every scheduled pair of summaries. Returns the judgments."""
    print("\n--- extrapolation: BTL comparisons ---")
    ents = _entities(students, versions)
    sched = pair_schedule(ents, n_within, n_between, seed)
    n_w = sum(p[0] == "within" for p in sched)
    print(f"  {len(ents)} summaries, {len(sched)} pairs ({n_w} within version, "
          f"{len(sched) - n_w} between)")
    tasks = []
    for ptype, a, b in sched:
        ea, eb = ents[a], ents[b]
        tasks.append({"pair_type": ptype, "a_id": ea["id"], "b_id": eb["id"],
                      "a_student": ea["student_id"], "b_student": eb["student_id"],
                      "a_version": ea["version"], "b_version": eb["version"],
                      "texts": text_hash(ea["text"], eb["text"]), "A": ea["text"], "B": eb["text"]})
    wanted = {tuple(t[c] for c in _KEY) for t in tasks}
    rows = previous_rows(out_path, _KEY, wanted, {"a_student": str, "b_student": str})
    done = {tuple(r[c] for c in _KEY) for r in rows}
    todo = [t for t in tasks if tuple(t[c] for c in _KEY) not in done]
    print(f"  {len(rows)} already judged, {len(todo)} to judge")

    order = order_settings(judge, debias, seed)
    build = lambda a, b: prompt_btl(a, b, subject, grade)
    for n, t in enumerate(todo, start=1):
        rows.extend(expand({**{c: v for c, v in t.items() if c not in ("A", "B")},
                     }, pairwise(judge, build, t["A"], t["B"], **order)))
        if out_path and n % save_every == 0:
            save_csv(rows, out_path)
        if n % 200 == 0 or n == len(todo):
            print(f"    judged {n}/{len(todo)}")
    df = pd.DataFrame(rows)
    order_report(df)
    if out_path:
        save_csv(rows, out_path)
    return df


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def fit_btl(n, a, b, y, ridge=0.01, iters=100):
    """
    BTL scores by Newton-Raphson for n summaries, where comparison k between
    a[k] and b[k] has outcome y[k], the share of the win that went to a (0 or 1,
    or .5 for a tie). The small ridge penalty keeps a summary that won or lost
    every comparison finite. Scores are centered at 0, and standard errors come
    from the inverse of the information matrix.
    """
    a, b, y = np.asarray(a, int), np.asarray(b, int), np.asarray(y, float)
    s = np.zeros(n)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(s[a] - s[b])))
        g = -ridge * s
        np.add.at(g, a, y - p)
        np.add.at(g, b, -(y - p))
        w = p * (1 - p)
        H = ridge * np.eye(n)
        np.add.at(H, (a, a), w)
        np.add.at(H, (b, b), w)
        np.add.at(H, (a, b), -w)
        np.add.at(H, (b, a), -w)
        step = np.linalg.solve(H, g)
        s += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return s - s.mean(), np.sqrt(np.diag(np.linalg.inv(H)))


def score_btl(judgments, students=None, score_key="Theta", out_path=None):
    """
    Fit one BTL scale to all judgments. Unreadable judgments (NaN) are left
    out. Returns one row per summary with its score, standard error, and number
    of judgments, and prints mean scores by version and, when students carry
    score_key, the correlation with it by version.
    """
    j = judgments.dropna(subset=["target_wins"])
    ids = sorted(set(j["a_id"]) | set(j["b_id"]))
    idx = {e: i for i, e in enumerate(ids)}
    a, b = j["a_id"].map(idx).to_numpy(), j["b_id"].map(idx).to_numpy()
    s, se = fit_btl(len(ids), a, b, j["target_wins"].to_numpy())
    counts = np.bincount(np.concatenate([a, b]), minlength=len(ids))
    scores = pd.DataFrame({"summary_id": ids, "student_id": [e.split("|")[0] for e in ids],
                           "version": [e.split("|", 1)[1] for e in ids],
                           "btl": s, "se": se, "n_judgments": counts})
    print(f"\n  BTL fit to {len(j)} judgments of {len(ids)} summaries")
    print("\n  === mean BTL score by version (one shared scale) ===")
    print(scores.groupby("version")["btl"].agg(["mean", "std"]).round(3).to_string())
    if students is not None:
        ext = {sid: st.get(score_key) for sid, st in students.items()}
        scores[score_key] = scores["student_id"].map(ext)
        if scores[score_key].notna().any():
            print(f"\n  === correlation of BTL score with {score_key}, by version ===")
            print(scores.groupby("version")
                        .apply(lambda d: d["btl"].corr(d[score_key].astype(float)),
                               include_groups=False).round(3).to_string())
    if out_path:
        save_csv(scores.to_dict("records"), out_path)
    return scores
