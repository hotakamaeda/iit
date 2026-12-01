"""
Summarization step.

A language model writes a summary of each student from the interpretations of
the responses the student gave (attach them first with
iit.attach_interpretations). Passages are not part of the summarizer's input,
since an interpretation already states what the item requires.

Item order
    The interpretations are listed in the order the student structure was built
    in, normally the administered order. sort_by_item_id=True sorts them by item
    id, so every student shares one order. randomize_order=True shuffles the
    item sets and, independently, the items within each set, with a separate
    order for each student drawn from seed.

Summary cache
    Generating summaries is the slowest part of IIT. Every summary is stored in
    a SummaryCache under its writer and its exact prompt, which includes the
    item sequence and the prompt wording. A later step that needs the same
    summary reuses it, a crash loses nothing that was finished, and a changed
    prompt or item order is regenerated automatically. Pass writer=None to work
    from the cache alone, without loading a model.

Prompts
    prompt_summary is the default summary prompt, and prompt_summary_alternate
    is a second wording to pair with a second writer (as Gemma was in the
    paper). generate_rewrites rewrites an existing summary as one sentence
    (short) or for the student to read (student), in either wording.

max_students limits a run to the first students, for a quick check on real
models before a full run. The full run then reuses those summaries.
"""

import hashlib
import os
import random
import re

from .data import response_interpretation
from .utils import id_key, load_json, print_once, save_json


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def prompt_summary(interps, subject, grade):
    block = "\n".join(f"- {t}" for _, t in interps)
    return print_once("summarizer", f"""You are an expert {subject} assessment specialist for {grade}.

Below are descriptions of every item a student answered and the answers they selected.

{block}

Write a summary of this student's {subject} performance, based only on the descriptions above.
- Start with ONE sentence describing the magnitude of the student's overall performance level for {grade}, using extremely detailed and precise wording, including adjectives and adverbs.
- Then describe the student's main strengths.
- Then describe the areas where they struggle.
Write up to 6 sentences total. Account for every description in every item above. Express certainty when similar evidence is presented repeatedly, but express uncertainty when conflicting evidence is presented. Do not invent information the descriptions do not support.

Summary:""")


def prompt_summary_alternate(interps, subject, grade):
    block = "\n".join(f"- {t}" for _, t in interps)
    return print_once("summarizer (alternate)", f"""You are an experienced {subject} assessment expert for {grade}.

The list below describes each item a student completed and the answer the student chose.

{block}

Using only the descriptions above, write a summary of how this student performed in {subject}. Use very detailed and accurate language, including adverbs and adjectives. 
- Open with ONE sentence that states the student's overall performance level for {grade}.
- Next, describe what the student does well.
- Next, describe where the student has difficulty.
Use up to 6 sentences in total. Take every description of every item into account. Be confident when the same kind of evidence appears repeatedly, and be tentative when the evidence conflicts. Do not add information that the descriptions do not support.

Summary:""")


def prompt_combine(summary_a, summary_b, subject, grade):
    return print_once("combine", f"""You are an expert {subject} assessment specialist for {grade}.

Below are two summaries of the same student's {subject} performance.

Summary 1:
{summary_a}

Summary 2:
{summary_b}

Write a single summary of this student's performance that accounts for everything both summaries report. Where they differ in emphasis, include both with an expression of uncertainty. Write 4 to 6 sentences total, and finish your final sentence. Do not invent information neither summary supports.

Summary:""")


# Rewrites of an existing summary. The default wording was used with Qwen and
# the alternate wording with Gemma in the paper.

def prompt_short(summary, subject, grade):
    return print_once("short", f"""You are an expert {subject} assessment specialist for {grade}.

Below is a summary of a student's {subject} performance.

{summary}

Rewrite this summary as ONE sentence. Keep the student's overall performance level and the most important strength and area of struggle. Do not add information the summary does not support.

One-sentence summary:""")


def prompt_for_student(summary, subject, grade):
    return print_once("for student", f"""You are an expert {subject} assessment specialist for {grade}.

Below is a summary of a student's {subject} performance.

{summary}

Rewrite this summary so that the student, who is in {grade}, can read and understand it. Speak directly to the student as "you". Use simple words and short sentences. Keep the overall performance level and every strength and area of struggle the summary reports. Be encouraging but honest. Write up to 6 sentences. Do not add information the summary does not support.

Summary for the student:""")


def prompt_short_alternate(summary, subject, grade):
    return print_once("short (alternate)", f"""You are an experienced {subject} assessment expert for {grade}.

The text below summarizes how a student performed in {subject}.

{summary}

Condense this summary into a single sentence that keeps the student's overall level of performance, their most important strengths and weaknesses. Do not include anything the summary does not support.

Single-sentence summary:""")


def prompt_for_student_alternate(summary, subject, grade):
    return print_once("for student (alternate)", f"""You are an experienced {subject} assessment expert for {grade}.

The text below summarizes how a student performed in {subject}.

{summary}

Rewrite this summary for the student to read. The student is in {grade}, so use easy words and short sentences, and talk to the student directly using "you". Include the overall level of performance and each thing the student does well or finds hard. Be kind and honest. Use up to 6 sentences. Do not include anything the summary does not support.

Summary written for the student:""")


REWRITES = {"default": {"short": prompt_short, "student": prompt_for_student},
            "alternate": {"short": prompt_short_alternate, "student": prompt_for_student_alternate}}

_CHATTER = re.compile(
    r"\s*(?:-{3,}|\*{3,}|_{3,}|(?:would you like|do you want|let me know|i hope this|"
    r"feel free|is there anything|shall i|i can also|if you'd like)\b).*$",
    re.IGNORECASE | re.DOTALL)


def clean_rewrite(text):
    """
    Remove what small models add around a rewrite: a lead-in line such as
    "Here is a summary:", a closing offer such as "--- Would you like me to
    adjust this?", and quotation marks around the whole text.
    """
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    if len(lines) > 1 and lines[0].rstrip().endswith(":"):
        lines = lines[1:]
    out = _CHATTER.sub("", " ".join(l.strip() for l in lines).strip()).strip()
    return out.strip("\"'\u201c\u201d\u2018\u2019").strip()


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class SummaryCache:
    """Summaries keyed by writer and prompt, saved to a JSON file."""

    def __init__(self, path=None, save_every=20):
        self.path, self.save_every, self._new = path, save_every, 0
        self.data = load_json(path) if path and os.path.exists(path) else {}
        if self.data:
            print(f"  summary cache {path}: {len(self.data)} summaries")

    @staticmethod
    def key(model_id, prompt):
        return hashlib.sha1(f"{model_id}\n{prompt}".encode("utf-8")).hexdigest()

    def get(self, model_id, prompt):
        hit = self.data.get(self.key(model_id, prompt))
        return hit["text"] if hit else None

    def put(self, model_id, prompt, text, item_ids=None):
        self.data[self.key(model_id, prompt)] = {"model": model_id, "item_ids": item_ids,
                                                 "text": text}
        self._new += 1
        if self.path and self._new % self.save_every == 0:
            self.save()

    def save(self):
        if self.path and self._new:
            save_json(self.data, self.path)


def _model_id(writer, cache_model):
    if writer is not None:
        return writer.model_id
    if cache_model is None:
        raise ValueError("with writer=None, give cache_model, the model id the summaries were written with")
    return cache_model


def _write(writer, prompt, model_id, cache, item_ids=None, max_new_tokens=300):
    """A summary from the cache, or written by writer and added to the cache."""
    text = cache.get(model_id, prompt) if cache else None
    if text is not None:
        return text, False
    if writer is None:
        raise ValueError("a summary is not in the cache and writer=None, so it cannot be written")
    text = writer.generate(prompt, max_new_tokens=max_new_tokens).strip()
    if text and cache:
        cache.put(model_id, prompt, text, item_ids)
    return text, True


def _first(students, max_students):
    if not max_students:
        return students
    return dict(list(students.items())[:max_students])


# ---------------------------------------------------------------------------
# Item order
# ---------------------------------------------------------------------------

def response_sequence(student, randomize_order=False, sort_by_item_id=False, rng=None,
                      items=None, source=None):
    """
    [(item_id, interpretation of the response given), ...] in summarizer order.
    By default the interpretations attached with iit.attach_interpretations
    are used. With items and source, the interpretations of that source are
    used instead, so summaries from a second source need no re-attaching.
    """
    def text(e):
        if source is None:
            return (e.get("interp_chosen") or "").strip()
        item = items.get(str(e["item_id"]))
        return response_interpretation(item, str(e.get("student_response", "")), source) if item else ""

    groups = list(student["item_groups"].values())
    if randomize_order:
        groups = groups[:]
        rng.shuffle(groups)
    seq = []
    for g in groups:
        entries = list(g["items"])
        if randomize_order:
            rng.shuffle(entries)
        seq += [(str(e["item_id"]), text(e)) for e in entries if text(e)]
    if sort_by_item_id and not randomize_order:
        seq.sort(key=lambda p: id_key(p[0]))
    return seq


# ---------------------------------------------------------------------------
# Full-length summaries
# ---------------------------------------------------------------------------

def generate_summaries(students, writer, subject, grade, variants=("forward",),
                       randomize_order=False, sort_by_item_id=False, seed=0,
                       cache_path=None, cache_model=None, max_students=None,
                       max_new_tokens=300, prompt=prompt_summary, items=None, source=None,
                       prefix=""):
    """
    Add student["summaries"][variant] for each variant.

        forward    interpretations in summarizer order
        reverse    the same sequence reversed
        combined   the writer merges the forward and reverse summaries

    Also adds student["positions"][item_id] = {"forward", "reverse", "n_items"},
    each item's position in the summarizer's input, for order analyses.

    prompt is the summary prompt (prompt_summary or prompt_summary_alternate).
    items and source summarize another source's interpretations (see
    response_sequence). prefix is added to the variant names, so that, for
    example, prefix="gemma_" stores "gemma_forward". Returns students.
    """
    print("\n--- summaries ---")
    order = ("randomized per student" if randomize_order else
             "sorted by item id" if sort_by_item_id else "as built")
    print(f"  variants {list(variants)}, item order {order}, seed {seed}")
    cache = SummaryCache(cache_path)
    model_id = _model_id(writer, cache_model)
    run = _first(students, max_students)
    n_new = 0
    for n, (sid, st) in enumerate(run.items(), start=1):
        rng = random.Random(f"{seed}|{sid}") if randomize_order else None
        fwd = response_sequence(st, randomize_order, sort_by_item_id, rng, items, source)
        if not fwd:
            continue
        out = {}
        if {"forward", "combined"} & set(variants):
            out["forward"], new = _write(writer, prompt(fwd, subject, grade), model_id,
                                         cache, [i for i, _ in fwd], max_new_tokens)
            n_new += new
        if {"reverse", "combined"} & set(variants):
            rev = fwd[::-1]
            out["reverse"], new = _write(writer, prompt(rev, subject, grade), model_id,
                                         cache, [i for i, _ in rev], max_new_tokens)
            n_new += new
        if "combined" in variants:
            out["combined"], new = _write(writer, prompt_combine(out["forward"], out["reverse"],
                                                                 subject, grade),
                                          model_id, cache, None, max_new_tokens)
            n_new += new
        st["summaries"] = {**st.get("summaries", {}), **{prefix + v: out[v] for v in variants}}
        if not prefix:
            k = len(fwd)
            st["positions"] = {iid: {"forward": p, "reverse": k - 1 - p, "n_items": k}
                               for p, (iid, _) in enumerate(fwd)}
            st["summary_item_order"] = [iid for iid, _ in fwd]
        if n % 10 == 0 or n == len(run):
            print(f"    {n}/{len(run)} students")
    cache.save()
    print(f"  {n_new} new summaries written")
    return students


def generate_rewrites(students, writer, subject, grade, source_key="forward",
                      kinds=("short", "student"), wording="default", cache_path=None,
                      cache_model=None, max_students=None, max_new_tokens=300):
    """
    Rewrite student["summaries"][source_key] as each kind and store it as
    f"{source_key}_{kind}", for example "forward_short". kind "short" is one
    sentence, and "student" is written for the student to read. wording is
    "default" or "alternate". Rewrites are cleaned with clean_rewrite.
    """
    print(f"\n--- rewrites of {source_key}: {list(kinds)}, {wording} wording ---")
    cache = SummaryCache(cache_path)
    model_id = _model_id(writer, cache_model)
    run = _first(students, max_students)
    n_new = 0
    for n, (sid, st) in enumerate(run.items(), start=1):
        base = (st.get("summaries") or {}).get(source_key)
        if not base:
            continue
        for kind in kinds:
            text, new = _write(writer, REWRITES[wording][kind](base, subject, grade), model_id,
                               cache, None, max_new_tokens)
            st["summaries"][f"{source_key}_{kind}"] = clean_rewrite(text)
            n_new += new
        if n % 10 == 0 or n == len(run):
            print(f"    {n}/{len(run)} students")
    cache.save()
    print(f"  {n_new} new rewrites written")
    return students


# ---------------------------------------------------------------------------
# Nested summaries, for item aggregation
# ---------------------------------------------------------------------------

def nested_subsets(seq, n_levels, rng):
    """
    Nested subsets of seq, largest first. One randomly chosen item is removed at
    a time and the survivors keep their order. Returns ({size: subset}, removed).
    """
    k = len(seq)
    removed = rng.sample([iid for iid, _ in seq], min(n_levels - 1, k - 1))
    levels, dropped = {k: list(seq)}, set()
    for r, iid in enumerate(removed, start=1):
        dropped.add(iid)
        levels[k - r] = [p for p in seq if p[0] not in dropped]
    return levels, removed


def generate_nested_summaries(students, writer, subject, grade, n_levels=5, n_reps=3,
                              randomize_order=False, sort_by_item_id=False, seed=0,
                              cache_path=None, cache_model=None, max_students=None,
                              max_new_tokens=300):
    """
    n_reps replications of n_levels nested summaries per student, from all k
    items down to k - (n_levels - 1). Replication r always uses the same random
    draws, so raising n_reps only adds replications. With randomize_order=True,
    each replication also draws its own item order.

    Adds student["aggregation"] = {"k", "n_levels", "seed", "reps": [{"order",
    "removed", "summaries": {size: text}, "words": {size: n}}, ...]}.
    Identical item sequences share one summary through the cache, so S(k) is
    written once per student unless the order is randomized.
    """
    print("\n--- nested summaries ---")
    print(f"  lengths k to k-{n_levels - 1}, {n_reps} replications, seed {seed}")
    cache = SummaryCache(cache_path)
    model_id = _model_id(writer, cache_model)
    run = _first(students, max_students)
    n_new = 0
    for n, (sid, st) in enumerate(run.items(), start=1):
        base = response_sequence(st, False, sort_by_item_id)
        k = len(base)
        if k < n_levels:
            print(f"    {sid} has only {k} items, skipped")
            continue
        reps = []
        for r in range(n_reps):
            seq = (response_sequence(st, True, False, random.Random(f"{seed}|{sid}|{r}|order"))
                   if randomize_order else base)
            levels, removed = nested_subsets(seq, n_levels, random.Random(f"{seed}|{sid}|{r}"))
            summaries = {}
            for size in sorted(levels, reverse=True):
                text, new = _write(writer, prompt_summary(levels[size], subject, grade), model_id,
                                   cache, [i for i, _ in levels[size]], max_new_tokens)
                summaries[str(size)] = text
                n_new += new
            reps.append({"order": [i for i, _ in seq], "removed": removed,
                         "summaries": summaries,
                         "words": {s: len(t.split()) for s, t in summaries.items()}})
        st["aggregation"] = {"k": k, "n_levels": n_levels, "seed": seed,
                             "randomize_order": bool(randomize_order),
                             "sort_by_item_id": bool(sort_by_item_id), "reps": reps}
        if n % 5 == 0 or n == len(run):
            print(f"    {n}/{len(run)} students")
    cache.save()
    print(f"  {n_new} new summaries written")
    return students
