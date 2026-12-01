"""
Step 1: write item interpretations and check that they describe their items.

Run from the repository root:
    python examples/01_interpretations.py

Two models write interpretations, each with its own prompt wording. Each set is
checked against the items (pairwise), and the two sources are checked against
each other (agreement). If your items have human-written evidence statements
and option rationales, the model interpretations are also checked against them.
Set HAS_HUMAN = False if they do not.

Results go to examples/example_output/. Interpretations are cached, so a rerun only retries
items that failed.
"""

import iit
from iit import interpret, validate_interpretation as vi

SUBJECT = "English Language Arts and Literacy"
OUT = "examples/example_output"
HAS_HUMAN = True            # the example items include human interpretations

items = iit.load_items("examples/data/items.json")

# --- Write interpretations --------------------------------------------------
# Local Hugging Face models. For the OpenAI API instead (items leave your machine):
#   writer = iit.APILLM("gpt-6-luna")
writer = iit.LocalLLM("Qwen/Qwen3-4B-Instruct-2507")
interpret.generate_interpretations(items, writer, source="qwen", subject=SUBJECT,
                                   out_path=f"{OUT}/interpretations_qwen.json")
writer.unload()

writer = iit.LocalLLM("google/gemma-3-4b-it")
interpret.generate_interpretations(items, writer, source="gemma", subject=SUBJECT,
                                   prompt=interpret.prompt_alternate,
                                   out_path=f"{OUT}/interpretations_gemma.json")
writer.unload()
iit.save_items(items, f"{OUT}/items_with_interpretations.json")

# --- Validate them ----------------------------------------------------------
# Use a judge from a different model family than the writers, to avoid a judge
# preferring its own writing. For a model without log-probabilities, judgments
# are made from its text answers.
judge = iit.LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)

# Does each interpretation describe its own item and option?
vi.item_pairwise(items, judge, SUBJECT, sources=["qwen", "gemma"],
                 out_path=f"{OUT}/interpretation_item_pairwise.csv")
vi.option_pairwise(items, judge, SUBJECT, sources=["qwen", "gemma"],
                   out_path=f"{OUT}/interpretation_option_pairwise.csv")

# Do the two models agree about what each item and option means?
vi.item_agreement(items, judge, SUBJECT, source="qwen", reference="gemma",
                  out_path=f"{OUT}/interpretation_item_agreement_gemma.csv")
vi.option_agreement(items, judge, SUBJECT, source="qwen", reference="gemma",
                    out_path=f"{OUT}/interpretation_option_agreement_gemma.csv")

# Do the model interpretations agree with the human ones?
if HAS_HUMAN:
    vi.item_agreement(items, judge, SUBJECT, source="qwen", reference="human",
                      out_path=f"{OUT}/interpretation_item_agreement_human.csv")
    vi.option_agreement(items, judge, SUBJECT, source="qwen", reference="human",
                        out_path=f"{OUT}/interpretation_option_agreement_human.csv")
judge.unload()
