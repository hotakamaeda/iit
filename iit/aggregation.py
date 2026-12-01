"""
Item aggregation: how much does one item change a summary?

Nested summaries come from iit.summarize.generate_nested_summaries. Within a
replication, any three lengths x > a > b give

    X = S(x),  A = S(a),  B = S(b).

Because the summaries are nested, A lies between X and B and should be judged
closer to X. The detection rate P(A > B | X) is the proportion of triplets in
which it is. Triplets are judged by BERTScore (score_triplets) or by a language
model (judge_triplets).

fit_stability fits a logistic regression without an intercept,

    P(A > B | X) = 1 / (1 + exp(-beta * delta)),  delta = (a - b) / x,

so the detection rate is .5 when delta = 0. A one-item change at test length n
is delta = 1/n, so P_n = 1 / (1 + exp(-beta / n)). The stability index
2 * (1 - P_n) is the proportion of judgments in which a one-item change goes
undetected beyond chance. It runs from 0 (always detected) to 1 (never), and
doubling the test length roughly halves 1 - stability, since
1 - stability is about beta / (2n). Standard errors come from a bootstrap over
students.

Judgment noise pulls detection rates toward .5 and so raises the stability
index. Compare stability only between runs judged the same way.
"""

import hashlib
import itertools
import os

import numpy as np
import pandas as pd

from .judge import order_report, order_settings, pairwise
from .utils import print_once, save_csv

_KEY = ["student_id", "rep", "x", "a", "b"]


def _triplets(students, reps=None):
    out = []
    for sid, st in students.items():
        agg = st.get("aggregation")
        if not agg:
            continue
        k = agg["k"]
        sizes = list(range(k, k - agg["n_levels"], -1))
        for r, rep in enumerate(agg["reps"]):
            if reps is not None and r not in reps:
                continue
            S, W = rep["summaries"], rep["words"]
            for x, a, b in itertools.combinations(sizes, 3):          # x > a > b
                out.append({"student_id": str(sid), "rep": r, "k": k, "x": x, "a": a, "b": b,
                            "X": S[str(x)], "A": S[str(a)], "B": S[str(b)],
                            "words_X": W[str(x)], "words_A": W[str(a)], "words_B": W[str(b)]})
    return out


def _base_row(t):
    return {**{c: t[c] for c in ["student_id", "rep", "k", "x", "a", "b"]},
            "gap_items": t["a"] - t["b"], "delta": (t["a"] - t["b"]) / t["x"],
            "words_X": t["words_X"], "words_A": t["words_A"], "words_B": t["words_B"],
            "len_gap": t["words_A"] - t["words_B"],
            "texts": hashlib.sha1("\n\n".join((t["X"], t["A"], t["B"])).encode()).hexdigest()[:12]}


# ---------------------------------------------------------------------------
# BERTScore
# ---------------------------------------------------------------------------

def score_triplets(students, scorer, idf=True, batch_size=32, reps=None, out_path=None):
    """
    Judge every triplet with BERTScore. A wins when its similarity to X exceeds
    B's. scorer is an iit.similarity.BERTScoreJudge. Identical similarities,
    which occur only when A and B are the same text, count as half a win.
    """
    print("\n--- item aggregation: BERTScore ---")
    trip = _triplets(students, reps)
    pairs = list(dict.fromkeys((t["X"], t[c]) for t in trip for c in ("A", "B")))
    print(f"  {len(trip)} triplets, {len(pairs)} distinct summary pairs")
    if not trip:
        return pd.DataFrame()
    if idf:
        scorer.fit_idf(sorted({s for p in pairs for s in p}))
    sim, m = scorer.score(pairs, batch_size=batch_size), scorer.metric
    rows = []
    for t in trip:
        sa, sb = sim[(t["X"], t["A"])], sim[(t["X"], t["B"])]
        adv = sa[m] - sb[m]
        rows.append({**_base_row(t), "mode": "bertscore",
                     **{f"{s.lower()}_XA": sa[s] for s in "FRP"},
                     **{f"{s.lower()}_XB": sb[s] for s in "FRP"},
                     "target_adv": adv, "target_wins": 1.0 if adv > 0 else 0.0 if adv < 0 else 0.5})
    df = pd.DataFrame(rows)
    if out_path:
        save_csv(rows, out_path)
    return df


# ---------------------------------------------------------------------------
# Language model judge
# ---------------------------------------------------------------------------

def prompt_aggregation(summary_x, cand_1, cand_2, subject, grade):
    return print_once("aggregation", f"""You are an expert {subject} assessment specialist.

Below are three summaries of the same {grade} student's {subject} performance.

Reference summary:
{summary_x}

Here are two other summaries of that same student.

1. {cand_1}
2. {cand_2}

Which of the two summaries is closer in meaning to the reference summary? Answer with only 1 or 2.
Answer:""")


def judge_triplets(students, judge, subject, grade, seed=0, debias=True, reps=None,
                   out_path=None, save_every=200):
    """
    Judge every triplet with a language model. This is slow, so judgments are
    saved every save_every triplets and a rerun resumes from out_path. A saved
    judgment is reused only if its three summaries are unchanged.
    """
    print("\n--- item aggregation: language model judge ---")
    trip = _triplets(students, reps)
    prev = []
    if out_path and os.path.exists(out_path):
        prev = pd.read_csv(out_path, dtype={"student_id": str, "texts": str}).to_dict("records")
    wanted = {tuple(_base_row(t)[c] for c in _KEY + ["texts"]) for t in trip}
    rows = [r for r in prev if tuple(r[c] for c in _KEY + ["texts"]) in wanted]
    done = {tuple(r[c] for c in _KEY + ["texts"]) for r in rows}
    todo = [t for t in trip if tuple(_base_row(t)[c] for c in _KEY + ["texts"]) not in done]
    print(f"  {len(trip)} triplets, {len(rows)} already judged, {len(todo)} to judge")

    order = order_settings(judge, debias, seed)
    for n, t in enumerate(todo, start=1):
        build = lambda a, b, x=t["X"]: prompt_aggregation(x, a, b, subject, grade)
        rows.append({**_base_row(t), **pairwise(judge, build, t["A"], t["B"], **order)})
        if out_path and n % save_every == 0:
            save_csv(rows, out_path)
        if n % 100 == 0 or n == len(todo):
            print(f"    judged {n}/{len(todo)}")
    df = pd.DataFrame(rows)
    order_report(df)
    if out_path:
        save_csv(rows, out_path)
    return df


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def _logit_fit(X, y, iters=50, ridge=1e-6):
    """Logistic regression by Newton-Raphson, no intercept. The tiny ridge only
    matters under complete separation, where the estimate would diverge."""
    b = np.zeros(X.shape[1])
    eye = ridge * np.eye(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -50, 50)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + eye, X.T @ (y - p) - ridge * b)
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def fit_stability(data, n_boot=200, seed=0, lengths=None):
    """
    Fit beta, its bootstrap standard error over students, and the stability
    index at the given test lengths (default k, 2k, and 4k). A second model adds
    the word-count difference between A and B as a check on summary length.
    data is a DataFrame or a CSV path. Returns a dict.
    """
    df = pd.read_csv(data, dtype={"student_id": str}) if isinstance(data, str) else data
    df = df.dropna(subset=["delta", "target_wins"]).reset_index(drop=True)
    if df.empty:
        print("  no judgments to fit")
        return None
    k = int(df["k"].max())
    lengths = lengths or (k, 2 * k, 4 * k)

    print("\n  === detection rate by item gap between A and B ===")
    g = df.groupby("gap_items").agg(n=("target_wins", "size"),
                                    detection_rate=("target_wins", "mean"),
                                    mean_delta=("delta", "mean"))
    print(g.round(3).to_string())
    print(f"  overall detection rate {df['target_wins'].mean():.3f}  (n = {len(df)})")

    y = df["target_wins"].to_numpy(float)
    X1 = df[["delta"]].to_numpy(float)
    X2 = np.column_stack([X1, df["len_gap"].to_numpy(float) / 10])
    b1, b2 = _logit_fit(X1, y), _logit_fit(X2, y)
    rng = np.random.default_rng(seed)
    groups = list(df.groupby("student_id").indices.values())
    boot1, boot2 = [], []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boot1.append(_logit_fit(X1[idx], y[idx])[0])
        boot2.append(_logit_fit(X2[idx], y[idx]))
    se1 = float(np.std(boot1, ddof=1))
    se2 = np.array(boot2).std(axis=0, ddof=1)
    if abs(b1[0]) > 100:
        print("\n  WARNING  beta is extremely large: nearly every judgment detected the change "
              "(complete separation), so the estimate is not meaningful.")
    print(f"\n  beta = {b1[0]:.3f}  (bootstrap se {se1:.3f}, {n_boot} resamples of students)")
    print(f"  with length: beta = {b2[0]:.3f} (se {se2[0]:.3f}), "
          f"gamma = {b2[1]:.3f} per 10 words (se {se2[1]:.3f})")

    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    table = pd.DataFrame([{"n": n, "P_n": sig(b1[0] / n), "stability": 2 * (1 - sig(b1[0] / n)),
                           "stability_len_adj": 2 * (1 - sig(b2[0] / n))} for n in lengths])
    print("\n  === one-item change at test length n ===")
    print(table.round(3).to_string(index=False))
    return {"beta": float(b1[0]), "beta_se": se1, "beta_len_adj": float(b2[0]),
            "gamma": float(b2[1]), "gamma_se": float(se2[1]), "table": table}
