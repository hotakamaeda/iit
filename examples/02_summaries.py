"""
Step 2: write student summaries and check what they represent.

Run from the repository root after examples/01_interpretations.py:
    python examples/02_summaries.py

Summaries are cached in examples/example_output/summary_cache.json, so a rerun, or a later step
that needs the same summary, does not write it again.

Start small. With MAX_STUDENTS = 3 the whole script checks every step on real
models in minutes. Set it to None for the full run, which reuses the summaries
already written.
"""

import iit
from iit import aggregation, summarize, validate_summarization as vs
from iit.similarity import BERTScoreJudge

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

# --- Write summaries ----------------------------------------------------------
writer = iit.LocalLLM("Qwen/Qwen3-4B-Instruct-2507")

# Full-length summaries, items sorted by id. forward and reverse support the
# item order analysis.
summarize.generate_summaries(students, writer, SUBJECT, GRADE, variants=("forward", "reverse"),
                             sort_by_item_id=True, cache_path=CACHE)

# Nested summaries for item aggregation. The paper used n_levels=8, n_reps=15.
# S(k) is the same prompt as the forward summary above, so it comes from the cache.
summarize.generate_nested_summaries(students, writer, SUBJECT, GRADE, n_levels=5, n_reps=3,
                                    sort_by_item_id=True, cache_path=CACHE)
writer.unload()
iit.save_students(students, f"{OUT}/students_with_summaries.json")

# --- Summarization inference ----------------------------------------------------
judge = iit.LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)

# Does the summary point to the responses this student gave, and does the
# position of an item in the summarizer's input matter?
vs.response_inference(students, judge, SUBJECT, GRADE, variants=("forward", "reverse"), n_b=3,
                      out_path=f"{OUT}/summary_response_inference.csv")

# Does each summary represent its own student's evidence better than another
# student's summary does? n_b at least the number of other students judges every pair.
vs.student_inference(students, judge, SUBJECT, GRADE, n_b=39,
                     out_path=f"{OUT}/summary_student_inference.csv")
judge.unload()

# --- Item aggregation ---------------------------------------------------------------
# BERTScore judges every triplet in seconds. With PyTorch older than 2.6, the
# default model is loaded from a safetensors copy automatically.
scorer = BERTScoreJudge()
triplets = aggregation.score_triplets(students, scorer, out_path=f"{OUT}/aggregation_triplets.csv")
aggregation.fit_stability(triplets)
