"""
Judgments.

IIT evaluates text with the binary judgment |X - A| < |X - B|. A judge sees a
reference X and two candidates, and picks the one that belongs with X. The
target is the candidate that should be picked, so accuracy is the proportion of
judgments in which the target wins, and chance is .5.

Language models tend to prefer one answer position. With debias=True (the
default), every judgment is made in both presentation orders.

    With log-probabilities, the two orders are combined.

        order 1, target in slot 1    d1 = l1_target - l1_other
        order 2, target in slot 2    d2 = l2_other  - l2_target
        content effect   adv = (d1 - d2) / 2
        position effect      = (d1 + d2) / 2
        p_target = 1 / (1 + exp(-adv)),  and the target wins when adv > 0

    With text answers (a model that does not return log-probabilities), both
    orders are run and saved, but the result comes from one order chosen at
    random. Position bias then adds noise instead of a systematic error.
    orders_agree shows whether the two orders gave the same choice.

With debias=False, only one order is run, chosen at random. Position bias is
neither removed nor measured.

Every result is saved with enough detail to re-analyze it with another
debiasing procedure: the label log-probabilities of both orders, or the raw
answers and votes of both orders.

Random choices of order come from rng. The analysis functions build it from
their seed argument, so results are reproducible.

rotated_choice applies the same rules to a choice among k options, presenting
the options in all k cyclic rotations.
"""

import math
import random

import numpy as np

from .llm import LogprobsUnavailable, parse_label

_DEFAULT_RNG = random.Random(0)
_notices = set()


def _uses_logprobs(judge):
    return getattr(judge, "uses_logprobs", True)


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------

def start_run(judge, debias, seed):
    """Print the debiasing settings at the start of an analysis."""
    _notices.clear()
    if not debias:
        _notice("off", f"""
  WARNING  Debiasing is off. Each judgment is made in one presentation order,
  chosen at random (seed {seed}). The judge's preference for an answer position
  is neither removed nor measured, so it adds noise to every result.
""")
    elif not _uses_logprobs(judge):
        _no_logprobs_warning(judge, seed)


def order_settings(judge, debias, seed):
    """
    Print the debiasing settings at the start of an analysis and return the
    arguments for pairwise. Orders are drawn from their own random stream, so
    they do not change which comparisons an analysis samples.
    """
    start_run(judge, debias, seed)
    return {"debias": debias, "rng": random.Random(f"{seed}|order"), "seed": seed}


def _notice(key, text):
    if key not in _notices:
        _notices.add(key)
        print(text)


def _no_logprobs_warning(judge, seed):
    name = getattr(judge, "model_id", type(judge).__name__)
    _notice("no_logprobs", f"""
  WARNING  Log-probabilities could not be read from {name}.
  Debiasing with log-probabilities is not possible, so judgments are made from
  the model's text answers instead.
    - Both presentation orders are still run, and both are saved
      (answer_1, answer_2, vote_1, vote_2).
    - Each judgment's result comes from ONE order, chosen at random (seed {seed}).
      Position bias is therefore not removed. It adds noise to the results.
    - orders_agree records whether the two orders gave the same choice. A low
      agreement rate means the judge is strongly influenced by position, and the
      results are less precise.
    - Results are 0/1 votes rather than probabilities, so p_target equals
      target_wins and is not comparable with results from a judge that returns
      log-probabilities.
  To apply your own debiasing, re-analyze the saved votes of both orders.
""")


# ---------------------------------------------------------------------------
# Pairwise
# ---------------------------------------------------------------------------

def pairwise(judge, build, target, other, labels=("1", "2"), debias=True, rng=None,
             seed=0, answer_tokens=16):
    """
    judge   a LocalLLM or APILLM
    build   build(text_1, text_2) returns the prompt with text_1 in slot 1
    rng     random.Random used to choose orders. Analysis functions pass one
            built from their seed. Without one, a shared stream seeded with 0 is
            used. seed is only used in warning text.
    """
    rng = rng or _DEFAULT_RNG
    if _uses_logprobs(judge):
        try:
            return _pairwise_logprobs(judge, build, target, other, labels, debias, rng)
        except LogprobsUnavailable:
            if debias:
                _no_logprobs_warning(judge, seed)
    return _pairwise_text(judge, build, target, other, labels, debias, rng, answer_tokens)


def _pairwise_logprobs(judge, build, target, other, labels, debias, rng):
    row = {"mode": "logprobs", "debiased": int(debias),
           "l1_target": None, "l1_other": None, "l2_other": None, "l2_target": None,
           "labels_floored": 0}
    orders = (1, 2) if debias else (rng.choice((1, 2)),)
    for o in orders:
        if o == 1:
            row["l1_target"], row["l1_other"] = map(float, judge.label_logprobs(
                build(target, other), labels))
        else:
            row["l2_other"], row["l2_target"] = map(float, judge.label_logprobs(
                build(other, target), labels))
        row["labels_floored"] += len(getattr(judge, "last_missing", None) or ())
    if debias:
        d1 = row["l1_target"] - row["l1_other"]
        d2 = row["l2_other"] - row["l2_target"]
        adv, row["position_effect"] = (d1 - d2) / 2.0, (d1 + d2) / 2.0
        row["order_used"] = "both"
    else:
        o = orders[0]
        adv = (row["l1_target"] - row["l1_other"]) if o == 1 else (row["l2_target"] - row["l2_other"])
        row["position_effect"], row["order_used"] = None, o
    row.update({"target_adv": float(adv), "p_target": 1.0 / (1.0 + math.exp(-adv)),
                "target_wins": 1.0 if adv > 0 else 0.0 if adv < 0 else 0.5})
    return row


def _pairwise_text(judge, build, target, other, labels, debias, rng, answer_tokens):
    """vote_k is 1 if order k chose the target, 0 if it chose the other, None if unreadable."""
    row = {"mode": "text", "debiased": int(debias),
           "answer_1": None, "choice_1": None, "vote_1": None,
           "answer_2": None, "choice_2": None, "vote_2": None}
    used = rng.choice((1, 2))
    for o in ((1, 2) if debias else (used,)):
        prompt = build(target, other) if o == 1 else build(other, target)
        text = judge.generate(prompt, max_new_tokens=answer_tokens)
        choice = parse_label(text, labels)
        target_label = labels[0] if o == 1 else labels[1]
        row[f"answer_{o}"], row[f"choice_{o}"] = text, choice
        row[f"vote_{o}"] = None if choice is None else int(choice == target_label)
    v = row[f"vote_{used}"]
    row["order_used"] = used
    row["orders_agree"] = (None if not debias or row["vote_1"] is None or row["vote_2"] is None
                           else int(row["vote_1"] == row["vote_2"]))
    row["target_wins"] = float("nan") if v is None else float(v)
    row["p_target"] = row["target_wins"]
    row["target_adv"] = float("nan") if v is None else (1.0 if v else -1.0)
    return row


# ---------------------------------------------------------------------------
# Choice among options
# ---------------------------------------------------------------------------

def rotated_choice(judge, build, options, debias=True, rng=None, seed=0, answer_tokens=16):
    """
    options   [(option_name, option_text), ...] in their original order
    build     build([(letter, text), ...]) returns the prompt for one rotation

    Returns {"probs": {option_name: p} or None if unreadable, "by_rotation": [...],
    "rotation_used": ..., "mode": ...}. by_rotation holds the log-probability of
    each option, or the raw answer and option chosen, for every rotation run.
    """
    rng = rng or _DEFAULT_RNG
    k = len(options)
    letters = [chr(ord("A") + i) for i in range(k)]
    rotations = [options[r:] + options[:r] for r in range(k)]
    used = rng.randrange(k)
    run = list(range(k)) if debias else [used]

    def prompt(r):
        return build(list(zip(letters, [t for _, t in rotations[r]])))

    if _uses_logprobs(judge):
        try:
            by_rot, total = [None] * k, {name: 0.0 for name, _ in options}
            floored = 0
            for r in run:
                lp = judge.label_logprobs(prompt(r), letters)
                floored += len(getattr(judge, "last_missing", None) or ())
                by_rot[r] = {name: float(lp[i]) for i, (name, _) in enumerate(rotations[r])}
                for name, v in by_rot[r].items():
                    total[name] += v / len(run)
            z = np.array(list(total.values()))
            p = np.exp(z - np.logaddexp.reduce(z))
            return {"mode": "logprobs", "debiased": int(debias), "probs": dict(zip(total, p.tolist())),
                    "rotation_used": "all" if debias else used, "by_rotation": by_rot,
                    "labels_floored": floored}
        except LogprobsUnavailable:
            if debias:
                _no_logprobs_warning(judge, seed)

    by_rot = [None] * k
    for r in run:
        text = judge.generate(prompt(r), max_new_tokens=answer_tokens)
        c = parse_label(text, letters)
        by_rot[r] = {"answer": text, "choice": rotations[r][letters.index(c)][0] if c else None}
    chosen = by_rot[used]["choice"]
    probs = None if chosen is None else {name: float(name == chosen) for name, _ in options}
    agree = None
    if debias:
        picks = [b["choice"] for b in by_rot]
        agree = None if None in picks else int(len(set(picks)) == 1)
    return {"mode": "text", "debiased": int(debias), "probs": probs, "rotation_used": used,
            "rotations_agree": agree, "by_rotation": by_rot}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def order_report(df):
    """
    End-of-run notes. For text answers made with debiasing on, how often the
    two orders agreed. For API log-probabilities, how many judgments had an
    answer label outside the returned tokens.
    """
    if df.empty or "mode" not in df:
        return
    if "labels_floored" in df:
        lp = df[df["mode"] == "logprobs"]
        n_f = int((lp["labels_floored"] > 0).sum())
        if n_f:
            n_tie = int((lp["target_adv"] == 0).sum())
            print(f"""
  NOTE  In {n_f} of {len(lp)} judgments, at least one answer label was not among
  the top tokens returned by the API, so its log-probability was set to a floor
  (one nat below the least likely returned token). The model was very confident
  in these judgments. The winner is still correct, but p_target and target_adv
  understate the confidence. labels_floored records the count per judgment.""")
            if n_tie:
                print(f"  {n_tie} judgments are ties because no answer label was returned at all.")
    if "orders_agree" not in df:
        return
    t = df[(df["mode"] == "text") & (df["debiased"] == 1)]
    if t.empty:
        return
    slot1 = np.mean([c == "1" for c in t["choice_1"].tolist() + t["choice_2"].tolist()
                     if c is not None and c == c])
    unread = int(t["target_wins"].isna().sum())
    print(f"\n  === text answers: both orders gave the same choice in "
          f"{t['orders_agree'].mean():.3f} of judgments; answer 1 chosen in {slot1:.3f} of answers ===")
    if unread:
        print(f"  {unread} judgments had an unreadable answer in the order used and are left out")
