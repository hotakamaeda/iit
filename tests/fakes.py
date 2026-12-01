"""
Stand-in models for tests. They need no GPU, no downloads, and no API key.

FakeWriter writes interpretations that reuse words from each option, and
summaries that reuse words from each listed interpretation, so text can be
matched back to its source. OverlapJudge scores each numbered candidate by its
word overlap with the rest of the prompt and adds a fixed preference for the
first answer position, which the debiasing should remove. OverlapScorer is a
BERTScore stand-in based on word overlap.
"""

import json
import re

import numpy as np

WORD = re.compile(r"[a-z]+")
STOP = {"the", "a", "an", "of", "to", "and", "is", "this", "option", "correct", "incorrect",
        "because", "item", "says", "correctly", "answering", "requires", "ability", "answer"}


def _words(t):
    return set(WORD.findall(t.lower())) - STOP


class FakeWriter:
    model_id = "fake-writer"

    def generate(self, prompt, max_new_tokens=512, prefill=""):
        if prompt.rstrip().endswith(("sentence summary:", "for the student:")):      # rewrite
            base = prompt.split("\n\n")[2]
            return "Here you go:\nRewrite. " + " ".join(base.split()[:25]) + "\n--- Would you like more?"
        if prompt.rstrip().endswith("Summary:"):
            if "Summary 1:" in prompt:                                  # combine
                parts = re.findall(r"Summary \d:\n(.+)", prompt)
                return " ".join(parts)
            bullets = re.findall(r"^- (.+)$", prompt, flags=re.M)
            return "Student summary. " + " ".join(
                " ".join(sorted(_words(b))[:4]) + "." for b in bullets)
        opts = re.findall(r"^([A-Z]): (.+?)(?: \[CORRECT\])?$", prompt, flags=re.M)
        stem = re.search(r"Item:\n(.+)", prompt).group(1)
        out = {"skills": f"Correctly answering the item requires the ability to answer: {stem}"}
        out.update({n: f"This option says {t}." for n, t in opts})
        return json.dumps(out)


class OverlapJudge:
    model_id = "overlap-judge"

    def __init__(self, position_bias=1.0):
        self.position_bias = position_bias

    def label_logprobs(self, prompt, labels):
        if labels[0].isdigit():
            slots = dict(re.findall(r"^(\d)\. (.+)$", prompt, flags=re.M)
                         or re.findall(r"^Summary (\d):\n(.+)$", prompt, flags=re.M))
        else:
            slots = dict(re.findall(r"^([A-Z]): (.+)$", prompt, flags=re.M))
        rest = re.sub(r"^\d\. .+$|^Summary \d:\n.+$|^[A-Z]: .+$", "", prompt, flags=re.M)
        selected = re.search(r"^[A-Z]: (.+)\s+\[SELECTED\]$", prompt, flags=re.M)
        context = _words(selected.group(1) if selected else rest)
        z = np.array([len(_words(slots.get(l, "")) & context) / 5.0 for l in labels])
        z[0] += self.position_bias
        return z - np.logaddexp.reduce(z)


class OverlapScorer:
    metric = "F"

    def fit_idf(self, texts):
        self.n_idf = len(texts)

    def score(self, pairs, batch_size=32):
        out = {}
        for ref, cand in pairs:
            r, c = _words(ref), _words(cand)
            p = len(r & c) / max(len(c), 1)
            q = len(r & c) / max(len(r), 1)
            out[(ref, cand)] = {"P": p, "R": q, "F": 2 * p * q / max(p + q, 1e-9)}
        return out
