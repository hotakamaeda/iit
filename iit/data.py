"""
Data format.

items.json, keyed by item id
    {
      "101": {
        "item_id": "101", "grade": 3, "claim": 1, "target": 4, "dok": 2,
        "evidence_statement": "...",          # optional, the human item-level interpretation
        "stim_id": "P1", "stim": "...",       # passage text, or null
        "prompt": "...",                      # the item stem
        "correct_option": "A",
        "options": [{"name": "A", "text": "...", "is_correct": true,
                     "rationale": "..."},     # optional, the human option-level interpretation
                    ...],
        "interpretations": {                  # filled by iit.interpret
          "qwen": {"skills": "...", "options": {"A": "...", "B": "..."}}
        }
      }
    }

students.json, keyed by student id
    {
      "S01": {
        "Theta": 0.87,                        # optional external scores, any names
        "item_groups": {                      # item sets in administered order
          "set1": {"stim_id": "P1",
                   "items": [{"item_id": "101", "student_response": "A",
                              "student_score": "Correct"}, ...]},
          ...
        }
      }
    }

Item ids are strings throughout.
"""

from .utils import load_json, save_json


def load_items(path):
    items = {str(k): v for k, v in load_json(path).items()}
    for iid, it in items.items():
        it["item_id"] = str(it.get("item_id", iid))
        it.setdefault("interpretations", {})
    return items


def load_students(path):
    return {str(k): v for k, v in load_json(path).items()}


def save_items(items, path):
    save_json(items, path)


def save_students(students, path):
    save_json(students, path)


def student_items(student):
    """The student's item entries in administered order."""
    return [it for g in student["item_groups"].values() for it in g["items"]]


# ---------------------------------------------------------------------------
# Interpretations
# ---------------------------------------------------------------------------

def item_level(item, source):
    """The item-level interpretation, the skills the item requires. source="human"
    returns the evidence statement."""
    if source == "human":
        return (item.get("evidence_statement") or "").strip()
    return ((item.get("interpretations", {}).get(source) or {}).get("skills") or "").strip()


def option_level(item, option_name, source):
    """The option-level interpretation, why an option is correct or incorrect.
    source="human" returns the option rationale."""
    if source == "human":
        for o in item["options"]:
            if o["name"] == option_name:
                return (o.get("rationale") or "").strip()
        return ""
    interp = item.get("interpretations", {}).get(source) or {}
    return (interp.get("options", {}).get(str(option_name)) or "").strip()


def response_interpretation(item, option_name, source):
    """
    The interpretation of one response, the item-level sentence followed by the
    option-level sentence. This is the unit that summaries are built from.
    """
    option = option_level(item, option_name, source)
    if not option:
        return ""
    skills = item_level(item, source)
    return f"{skills} {option}".strip() if skills else option


def attach_interpretations(students, items, source):
    """
    Add to each of a student's item entries the interpretation of the response
    they gave (interp_chosen) and of every response they did not give
    (interp_others). Returns students, changed in place.
    """
    n_missing = 0
    for student in students.values():
        for entry in student_items(student):
            item = items.get(str(entry["item_id"]))
            chosen = str(entry.get("student_response", ""))
            entry["interp_chosen"] = response_interpretation(item, chosen, source) if item else ""
            entry["interp_others"] = {} if not item else {
                o["name"]: response_interpretation(item, o["name"], source)
                for o in item["options"]
                if o["name"] != chosen and response_interpretation(item, o["name"], source)}
            n_missing += not entry["interp_chosen"]
    if n_missing:
        print(f"  {n_missing} student responses have no {source} interpretation")
    return students
