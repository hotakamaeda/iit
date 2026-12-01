"""
Interpretation inference: does an interpretation describe its own item and option?

Interpretations come from sources, which are model names used in
iit.interpret (such as "qwen") or "human" for the evidence statements and
option rationales in the item file. Human interpretations are optional. Without
them, the agreement tasks compare two models, for example source="qwen" with
reference="gemma".

Pairwise tasks
    The judge sees an item and two interpretations, the target (this item's)
    and another, and picks the one that describes the item. The other
    interpretation comes from

        same_item_other_source   the same item or option, written by another
                                 source (both describe the item, so .5 is expected)
        within_item              another option of the same item
        cross_item               another item, sampled from the same blueprint
                                 cell (claim, target, claim 2 category) or not

Agreement tasks
    No item is shown. The judge sees a reference interpretation from one source
    and picks which of two candidates describes the same item or option. The
    target is the other source's interpretation of the same thing, and the
    foreign candidate belongs to a different item or option. Above-chance
    accuracy means the two sources agree.

Judgments are made with iit.judge.pairwise. With debias=True (the default),
both presentation orders are run. seed controls the sampling of comparisons
and, through a separate random stream, the choice of order where one is needed.
Chance is .5.
"""

import random

import pandas as pd

from .data import item_level, option_level
from .judge import expand, order_report, order_settings, pairwise
from .utils import print_once, save_csv


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def _names(item):
    return [o["name"] for o in item["options"]]


def _blueprint(item):
    return (item.get("claim"), item.get("target"), item.get("claim2_category"))


def complete_items(items, sources, level):
    """Items with an interpretation from every source, at the item or option level."""
    kept = {}
    for iid, it in items.items():
        ok = all(item_level(it, s) for s in sources) if level == "item" else \
            all(option_level(it, n, s) for s in sources for n in _names(it))
        if ok:
            kept[iid] = it
    print(f"  {len(kept)} of {len(items)} items have {level}-level interpretations from {sorted(sources)}")
    if not kept and "human" in sources:
        field = "evidence_statement" if level == "item" else "option rationale"
        print(f"  No items have human {level}-level interpretations ({field}). Compare two model "
              "sources instead, for example reference=\"gemma\".")
    return kept


def _cross_items(ids, items, iid, n_matched, n_unmatched, rng):
    """n_matched items from the same blueprint cell and n_unmatched from others."""
    bp = _blueprint(items[iid])
    same = [o for o in ids if o != iid and _blueprint(items[o]) == bp]
    diff = [o for o in ids if o != iid and _blueprint(items[o]) != bp]
    return ([(o, 1) for o in rng.sample(same, min(n_matched, len(same)))]
            + [(o, 0) for o in rng.sample(diff, min(n_unmatched, len(diff)))])


def _same_correctness_option(item, correct, rng):
    """An option of another item whose correctness matches, so that correct is
    compared with correct and incorrect with incorrect."""
    key = item["correct_option"]
    wrong = [n for n in _names(item) if n != key]
    return key if correct or not wrong else rng.choice(wrong)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_LABEL_NOTE = ("Each explanation may state whether the option it describes is correct or "
               "incorrect. That statement describes the option, and it is not a label for "
               "the answer to the following question.")


def _item_block(item, selected=None):
    stim = item.get("stim")
    stim_block = f"Passage:\n{stim}\n\n" if stim else ""
    opts = "\n".join(f"{o['name']}: {o['text']}{'  [SELECTED]' if o['name'] == selected else ''}"
                     for o in item["options"])
    return f"{stim_block}Item:\n{item['prompt']}\n\nOptions:\n{opts}"


def prompt_item(item, a, b, subject):
    return print_once("item-level pairwise", f"""You are an expert {subject} assessment specialist.

Below is a grade {item['grade']} multiple-choice item.

{_item_block(item)}

Here are two randomly ordered statements of the knowledge and skills a student needs in order to answer an item correctly. One describes this item, the other one does not.
1. {a}
2. {b}

Which statement describes this item? Answer with only 1 or 2.
Answer:""")


def prompt_option(item, selected, a, b, subject):
    verdict = "correct" if selected == item["correct_option"] else "incorrect"
    return print_once("option-level pairwise", f"""You are an expert {subject} assessment specialist.

Below is a grade {item['grade']} multiple-choice item. The option labeled [SELECTED] was chosen by a student, and that option is {verdict}.

{_item_block(item, selected)}

Here are two randomly ordered explanations of why a response option is correct or incorrect. One describes the option labeled [SELECTED], the other one does not.
1. {a}
2. {b}

{_LABEL_NOTE}

Which explanation describes the option labeled [SELECTED]? Answer with only 1 or 2.
Answer:""")


def prompt_item_agreement(reference, a, b, subject):
    return print_once("item-level agreement", f"""You are an expert {subject} assessment specialist.

Below is a statement of the knowledge and skills a student needs in order to answer a particular test item correctly.

Reference:
{reference}

Here are two more randomly ordered statements of the knowledge and skills an item is testing. One describes the same item as the reference and one describes a different item. Explanations were written by different authors, so they may differ in wording and in level of detail.

1. {a}
2. {b}

Which statement describes the same item as the reference? Answer with only 1 or 2.
Answer:""")


def prompt_option_agreement(reference, a, b, subject):
    return print_once("option-level agreement", f"""You are an expert {subject} assessment specialist.

Below is an explanation of why a particular response option on a test item is correct or incorrect.

Reference:
{reference}

Here are two more randomly ordered explanations of why a response option is correct or incorrect. One explains the same response option as the reference and one explains a different one. Explanations were written by different authors, so they may differ in wording and in level of detail.

1. {a}
2. {b}

{_LABEL_NOTE}

Which explanation refers to the same response option as the reference? Answer with only 1 or 2.
Answer:""")


# ---------------------------------------------------------------------------
# Pairwise
# ---------------------------------------------------------------------------

def item_pairwise(items, judge, subject, sources, other_sources=None,
                  n_matched=5, n_unmatched=5, seed=0, debias=True, out_path=None):
    """
    Item level. Each target source's statement for an item is judged against
    the other sources' statements for the same item and against statements of
    other items written by other_sources (default, the same as sources).
    """
    print("\n--- interpretation inference: item level ---")
    other_sources = list(other_sources or sources)
    items = complete_items(items, set(sources) | set(other_sources), "item")
    rng, ids, rows = random.Random(seed), list(items), []
    order = order_settings(judge, debias, seed)

    for n, iid in enumerate(ids, start=1):
        item = items[iid]
        build = lambda a, b: prompt_item(item, a, b, subject)
        cross = _cross_items(ids, items, iid, n_matched, n_unmatched, rng)
        for src in sources:
            target = item_level(item, src)
            for osrc in other_sources:
                if osrc != src:
                    rows.extend(expand({"item_id": iid, "target_source": src, "other_source": osrc,
                                 "other_item_id": iid, "comparison": "same_item_other_source",
                                 "blueprint_matched": None,
                                 }, pairwise(judge, build, target, item_level(item, osrc), **order)))
            for oid, matched in cross:
                for osrc in other_sources:
                    rows.extend(expand({"item_id": iid, "target_source": src, "other_source": osrc,
                                 "other_item_id": oid, "comparison": "cross_item",
                                 "blueprint_matched": matched,
                                 }, pairwise(judge, build, target, item_level(items[oid], osrc), **order)))
        _progress(n, len(ids))
    return _finish(rows, out_path, ["comparison", "blueprint_matched", "target_source", "other_source"])


def option_pairwise(items, judge, subject, sources, other_sources=None,
                    n_within=3, n_matched=3, n_unmatched=3, seed=0, debias=True, out_path=None):
    """
    Option level. With each option marked as selected, the source's explanation
    of that option is judged against the same option from other sources, other
    options of the same item, and options of other items with the same
    correctness.
    """
    print("\n--- interpretation inference: option level ---")
    other_sources = list(other_sources or sources)
    items = complete_items(items, set(sources) | set(other_sources), "option")
    rng, ids, rows = random.Random(seed), list(items), []
    order = order_settings(judge, debias, seed)

    for n, iid in enumerate(ids, start=1):
        item, names = items[iid], _names(items[iid])
        cross = _cross_items(ids, items, iid, n_matched, n_unmatched, rng)
        for sel in names:
            build = lambda a, b, sel=sel: prompt_option(item, sel, a, b, subject)
            sel_correct = sel == item["correct_option"]

            def add(src, target, osrc, oid, onm, comparison, matched):
                other = option_level(items[oid], onm, osrc)
                rows.extend(expand({"item_id": iid, "selected_option": sel,
                             "sel_is_correct": int(sel_correct),
                             "target_source": src, "other_source": osrc,
                             "other_item_id": oid, "other_option": onm,
                             "other_is_correct": int(onm == items[oid]["correct_option"]),
                             "comparison": comparison, "blueprint_matched": matched,
                             }, pairwise(judge, build, target, other, **order)))

            for src in sources:
                target = option_level(item, sel, src)
                for osrc in other_sources:
                    if osrc != src:
                        add(src, target, osrc, iid, sel, "same_option_other_source", None)
                others = [nm for nm in names if nm != sel]
                for onm in rng.sample(others, min(n_within, len(others))):
                    for osrc in other_sources:
                        add(src, target, osrc, iid, onm, "within_item", None)
                for oid, matched in cross:
                    onm = _same_correctness_option(items[oid], sel_correct, rng)
                    for osrc in other_sources:
                        add(src, target, osrc, oid, onm, "cross_item", matched)
        _progress(n, len(ids))
    return _finish(rows, out_path, ["comparison", "blueprint_matched", "target_source", "other_source"])


# ---------------------------------------------------------------------------
# Agreement between two sources
# ---------------------------------------------------------------------------

def item_agreement(items, judge, subject, source, reference="human", foreign_sources=None,
                   n_matched=5, n_unmatched=5, seed=0, debias=True, out_path=None):
    """
    The reference source's statement of an item is shown. The judge picks
    between source's statement of the same item and a statement of another
    item written by one of foreign_sources (default, source).
    """
    print(f"\n--- interpretation agreement, item level: {source} vs {reference} ---")
    foreign_sources = list(foreign_sources or [source])
    items = complete_items(items, {source, reference} | set(foreign_sources), "item")
    rng, ids, rows = random.Random(seed), list(items), []
    order = order_settings(judge, debias, seed)

    for n, iid in enumerate(ids, start=1):
        item = items[iid]
        ref, target = item_level(item, reference), item_level(item, source)
        build = lambda a, b: prompt_item_agreement(ref, a, b, subject)
        for oid, matched in _cross_items(ids, items, iid, n_matched, n_unmatched, rng):
            for fsrc in foreign_sources:
                rows.extend(expand({"item_id": iid, "other_item_id": oid,
                             "reference_source": reference, "target_source": source,
                             "foreign_source": fsrc,
                             "foreign_matches_reference": int(fsrc == reference),
                             "comparison": "cross_item", "blueprint_matched": matched,
                             }, pairwise(judge, build, target, item_level(items[oid], fsrc), **order)))
        _progress(n, len(ids))
    return _finish(rows, out_path, ["comparison", "blueprint_matched", "reference_source", "foreign_source"])


def option_agreement(items, judge, subject, source, reference="human", foreign_sources=None,
                     n_within=3, n_matched=3, n_unmatched=3, seed=0, debias=True, out_path=None):
    """As item_agreement, for option explanations. Foreign explanations come from
    other options of the same item and options of other items."""
    print(f"\n--- interpretation agreement, option level: {source} vs {reference} ---")
    foreign_sources = list(foreign_sources or [source])
    items = complete_items(items, {source, reference} | set(foreign_sources), "option")
    rng, ids, rows = random.Random(seed), list(items), []
    order = order_settings(judge, debias, seed)

    for n, iid in enumerate(ids, start=1):
        item, names = items[iid], _names(items[iid])
        cross = _cross_items(ids, items, iid, n_matched, n_unmatched, rng)
        for sel in names:
            ref, target = option_level(item, sel, reference), option_level(item, sel, source)
            build = lambda a, b, ref=ref: prompt_option_agreement(ref, a, b, subject)
            sel_correct = sel == item["correct_option"]

            def add(fsrc, oid, onm, comparison, matched):
                rows.extend(expand({"item_id": iid, "selected_option": sel,
                             "sel_is_correct": int(sel_correct),
                             "reference_source": reference, "target_source": source,
                             "foreign_source": fsrc,
                             "foreign_matches_reference": int(fsrc == reference),
                             "other_item_id": oid, "other_option": onm,
                             "other_is_correct": int(onm == items[oid]["correct_option"]),
                             "comparison": comparison, "blueprint_matched": matched,
                             }, pairwise(judge, build, target, option_level(items[oid], onm, fsrc), **order)))

            for fsrc in foreign_sources:
                others = [nm for nm in names if nm != sel]
                for onm in rng.sample(others, min(n_within, len(others))):
                    add(fsrc, iid, onm, "within_item", None)
                for oid, matched in cross:
                    add(fsrc, oid, _same_correctness_option(items[oid], sel_correct, rng),
                        "cross_item", matched)
        _progress(n, len(ids))
    return _finish(rows, out_path, ["comparison", "blueprint_matched", "reference_source", "foreign_source"])


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _progress(n, total):
    if n % 5 == 0 or n == total:
        print(f"    judged {n}/{total} items")


def _finish(rows, out_path, by):
    df = pd.DataFrame(rows)
    if df.empty:
        print("  no comparisons")
        return df
    print("\n  === accuracy, the target should win (chance = .5) ===")
    print(df.groupby(by, dropna=False)
            .agg(n=("target_wins", "size"), accuracy=("target_wins", "mean"),
                 mean_p=("p_target", "mean"))
            .round(3).to_string())
    order_report(df)
    if out_path:
        save_csv(rows, out_path)
    return df
