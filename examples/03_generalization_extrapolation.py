"""
Step 3: summary versions, agreement across them, BTL scores, and response prediction.

Run from the repository root after examples/02_summaries.py:
    python examples/03_generalization_extrapolation.py

Six summary versions per student, as in the paper:
    forward, forward_short, forward_student                  Qwen, default prompts
    gemma_forward, gemma_forward_short, gemma_forward_student  Gemma, alternate prompts

Start with MAX_STUDENTS = 3 to check every step on real models, then set it to
None. Summaries, interpretations, and judgments are all cached or resumed, so
the full run does not repeat finished work.
"""

import iit
from iit import predict_responses as pr, score_btl, summarize
from iit import validate_generalization as vg

SUBJECT = "English Language Arts and Literacy"
GRADE = "Grade 3"
OUT = "examples/example_output"
CACHE = f"{OUT}/summary_cache.json"
MAX_STUDENTS = 3            # None for all students

items = iit.load_items(f"{OUT}/items_with_interpretations.json")
students = iit.load_students("examples/data/students.json")
iit.attach_interpretations(students, items, source="qwen")
if MAX_STUDENTS:
    students = dict(list(students.items())[:MAX_STUDENTS])

# --- Qwen summaries and rewrites ---------------------------------------------------
qwen = iit.LocalLLM("Qwen/Qwen3-4B-Instruct-2507")
summarize.generate_summaries(students, qwen, SUBJECT, GRADE, sort_by_item_id=True,
                             cache_path=CACHE)                       # from the cache after step 2
summarize.generate_rewrites(students, qwen, SUBJECT, GRADE, source_key="forward",
                            cache_path=CACHE)
qwen.unload()

# --- Gemma summaries and rewrites, with the alternate prompts ------------------------
# The Gemma interpretations were written and checked in step 1.
gemma = iit.LocalLLM("google/gemma-3-4b-it")
summarize.generate_summaries(students, gemma, SUBJECT, GRADE, sort_by_item_id=True,
                             prompt=summarize.prompt_summary_alternate, items=items,
                             source="gemma", prefix="gemma_", cache_path=CACHE)
summarize.generate_rewrites(students, gemma, SUBJECT, GRADE, source_key="gemma_forward",
                            wording="alternate", cache_path=CACHE)
gemma.unload()
iit.save_students(students, f"{OUT}/students_with_versions.json")

VERSIONS = ["forward", "forward_short", "forward_student",
            "gemma_forward", "gemma_forward_short", "gemma_forward_student"]

judge = iit.LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)

# --- Generalization: do versions agree about who the student is? ------------------
vg.version_agreement(students, judge, SUBJECT, GRADE, x_versions=VERSIONS[:3],
                     ab_versions=VERSIONS, n_b=15, out_path=f"{OUT}/version_agreement.csv")

# --- Extrapolation: BTL scores on one scale for all versions ------------------------
# All pairs within each version plus 5 linking rounds between versions. With 40
# students this is about 5,000 judgments, so expect a long run.
judgments = score_btl.btl_judgments(students, judge, SUBJECT, GRADE, versions=VERSIONS,
                                    n_within="all", n_between=5,
                                    out_path=f"{OUT}/btl_judgments.csv")
score_btl.score_btl(judgments, students, score_key="Theta", out_path=f"{OUT}/btl_scores.csv")

# --- Extrapolation: predict each response from the summary ---------------------------
pr.predict_responses(students, items, judge, SUBJECT, GRADE,
                     versions=["forward", "forward_short", "forward_student"],
                     out_path=f"{OUT}/response_predictions.csv",
                     baseline_path=f"{OUT}/response_baseline.csv")
judge.unload()
