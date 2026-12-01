"""Item Interpretation Theory (IIT): validating natural-language score interpretations."""

from . import (aggregation, data, interpret, judge, predict_responses, score_btl, summarize,
               utils, validate_generalization, validate_interpretation, validate_summarization)
from .data import (attach_interpretations, load_items, load_students, save_items,
                   save_students)
from .llm import APILLM, LocalLLM

__version__ = "0.1.0"
