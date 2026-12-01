"""
Interpretation step.

A language model writes two kinds of interpretation for every item.

    item level     one sentence on the knowledge and skills needed to answer
                   correctly (compare with the human evidence statement)
    option level   one sentence per option on why that option is correct or
                   incorrect (compare with the human option rationale)

The prompts describe options, not students. A single response cannot support a
claim about what a student did or failed to do. Human evidence statements and
rationales are never shown to the model.

Interpretations are stored in items[id]["interpretations"][source] as
{"skills": str, "options": {option_name: str}}, and cached in out_path in the
same form, keyed by item id.
"""

import json
import os

from .utils import load_json, normalize_quotes, save_json, strip_html


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
# Two wordings are provided. Using a different wording with a different model
# lets the two vary together when interpretations are compared across sources.

def _blocks(item):
    stim = strip_html(item.get("stim"))
    stim_block = f"Passage:\n{stim}\n\n" if stim else ""
    options = "".join(
        f"{o['name']}: {strip_html(o['text'])}"
        f"{' [CORRECT]' if o['name'] == item['correct_option'] else ''}\n"
        for o in item["options"])
    template = ("{\n  \"skills\": \"Correctly answering the item requires the ability to...\",\n"
                + ",\n".join(f'  "{o["name"]}": "This option is correct/incorrect because..."'
                             for o in item["options"]) + "\n}")
    return stim_block, strip_html(item.get("prompt", "")), options, template


def prompt_default(item, subject):
    stim_block, stem, options, template = _blocks(item)
    return f"""You are an expert {subject} assessment specialist. Below is a grade {item['grade']} multiple choice item.

{stim_block}Item:
{stem}

Options:
{options}
Write one sentence stating the knowledge and skills a student needs in order to answer this item correctly.
Then, for each response option, write one sentence explaining why that option is correct or why it is incorrect.

Rules:
- Describe the option itself, not the student. Do not write about what a student who chose the option did or failed to do.
- For the correct option, explain what makes it correct. For each incorrect option, explain what makes it wrong.
- Name the type of {subject} skill involved rather than only restating the passage wording.
- Keep each sentence under 40 words.

Respond in JSON format only, with no preamble:
{template}"""


def prompt_alternate(item, subject):
    stim_block, stem, options, template = _blocks(item)
    return f"""As a {subject} content expert, examine the grade {item['grade']} multiple choice item below.

{stim_block}Item:
{stem}

Options:
{options}
First, state in one sentence what a student must know and be able to do in order to arrive at the correct answer.
Then, for every response option, state in one sentence what makes that option correct, or what makes it incorrect.

Requirements:
- Each statement is about the option, not about a student. Avoid describing what a student who selected the option understood or misunderstood.
- For the correct option, say what makes it right. For each incorrect option, say what makes it wrong.
- Refer to the type of {subject} skill involved rather than only repeating the wording of the passage.
- Limit each statement to 40 words.

Return only JSON, with no preamble:
{template}"""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def extract_json(text):
    """Pull a JSON object out of a response that may carry prose or code fences."""
    text = normalize_quotes(text or "").replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:                                   # first balanced {...} block
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def _parse(parsed, item):
    if not isinstance(parsed, dict):
        return {}
    skills = str(parsed.get("skills", "") or "").strip()
    options = {o["name"]: str(parsed.get(o["name"], "") or "").strip() for o in item["options"]}
    if not skills or not all(options.values()):
        return {}
    return {"skills": skills, "options": options}


def interpret_item(item, llm, subject, prompt=prompt_default, max_new_tokens=512):
    """One item. Returns {"skills": ..., "options": {...}}, or {} on failure."""
    response = llm.generate(prompt(item, subject), max_new_tokens=max_new_tokens, prefill="{")
    if not response.strip("{ "):
        return {}
    parsed = extract_json(response)
    if parsed is None:                                   # one repair attempt
        fixed = llm.generate("The following should be a single valid JSON object but is "
                             "malformed. Return only the corrected JSON, nothing else:\n\n"
                             + response, max_new_tokens=max_new_tokens)
        parsed = extract_json(fixed)
    return _parse(parsed, item)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_interpretations(items, llm, source, subject, prompt=prompt_default,
                             out_path=None, max_new_tokens=512, save_every=25):
    """
    Interpret every item with llm and store the result under the name source.
    Items already in out_path are loaded rather than regenerated, so a rerun
    only retries the items that failed. Returns the ids that still failed.
    """
    print(f"\n--- interpretations: {source} ---")
    cache = load_json(out_path) if out_path and os.path.exists(out_path) else {}
    for iid, item in items.items():
        if str(iid) in cache:
            item.setdefault("interpretations", {})[source] = cache[str(iid)]
    todo = [iid for iid, it in items.items() if not it.get("interpretations", {}).get(source)]
    print(f"  {len(items) - len(todo)} cached, {len(todo)} to generate")

    failed = []
    for n, iid in enumerate(todo, start=1):
        interp = interpret_item(items[iid], llm, subject, prompt, max_new_tokens)
        if interp:
            items[iid].setdefault("interpretations", {})[source] = interp
            cache[str(iid)] = interp
        else:
            failed.append(iid)
            print(f"    item {iid} failed")
        if out_path and (n % save_every == 0 or n == len(todo)):
            save_json(cache, out_path)
    if failed:
        print(f"  {len(failed)} items failed. Run again to retry them.")
    return failed
