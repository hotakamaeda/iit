"""Small helpers shared across the package."""

import json
import os
import re

import pandas as pd


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------

INSTALL_LOCAL = 'pip install "iit[local] @ git+https://github.com/hotakamaeda/iit.git"'


def missing_local(what, error):
    """A clear error for a feature that needs the [local] install."""
    return ImportError(f"{what} needs packages that are not installed ({error.name}). Install them "
                       f"with\n    {INSTALL_LOCAL}\nOn a GPU, install PyTorch with CUDA first "
                       f"(see pytorch.org).")


# ---------------------------------------------------------------------------
# Prompt logging
# ---------------------------------------------------------------------------

_PROMPTS_SHOWN = set()


def print_once(kind, prompt):
    """Print the first prompt of each kind so the wording can be checked."""
    if kind not in _PROMPTS_SHOWN:
        _PROMPTS_SHOWN.add(kind)
        bar = "=" * 70
        print(f"\n{bar}\n  FIRST {kind.upper()} PROMPT\n{bar}\n{prompt}\n{bar}\n")
    return prompt


def reset_prompt_log():
    """Print the first prompt of each kind again on the next call."""
    _PROMPTS_SHOWN.clear()


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def strip_html(text):
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_quotes(text):
    if not isinstance(text, str):
        return text
    return (text.replace("“", '"').replace("”", '"')
                .replace("‘", "'").replace("’", "'"))


# ---------------------------------------------------------------------------
# Ids and scores
# ---------------------------------------------------------------------------

def id_key(iid):
    """Sort key: numeric ids by value, any others after them."""
    s = str(iid)
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def is_correct(score):
    return str(score).strip().lower() in ("1", "1.0", "correct", "true")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"  saved {path}")


def save_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  saved {path}")


def text_hash(*texts):
    """A short fingerprint of the texts a judgment was made on."""
    import hashlib
    return hashlib.sha1("\n\n".join(texts).encode("utf-8")).hexdigest()[:12]


def previous_rows(out_path, key_cols, wanted, dtype=None):
    """
    Rows from an earlier run in out_path whose key (key_cols) is in wanted,
    keeping the first of any duplicates. A judgment saved as one row per
    presentation order keeps all of its rows. A key should include a text_hash of
    the texts judged, so that rows made on texts that have since changed are
    not reused.
    """
    if not out_path or not os.path.exists(out_path):
        return []
    rows, seen = [], set()
    dtype = {"texts": str, **(dtype or {})}
    for r in pd.read_csv(out_path, dtype=dtype).to_dict("records"):
        k = tuple(r[c] for c in key_cols)
        if k in wanted and (k, str(r.get("order_used"))) not in seen:   # both orders, if saved separately
            rows.append(r)
            seen.add((k, str(r.get("order_used"))))
    return rows
