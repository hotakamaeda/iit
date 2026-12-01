"""
Quick check that a model loads, writes text, and makes a sensible judgment.
Run one at a time from the repository root:

    python examples/00_check_models.py qwen       # default writer, local
    python examples/00_check_models.py gemma      # second writer, local
    python examples/00_check_models.py mistral    # default judge, local, 4-bit
    python examples/00_check_models.py openai     # gpt-6-luna, needs OPENAI_API_KEY

For the judgment, the target (an elephant) should win, so target_wins = 1.
With log-probabilities, p_target is close to 1 and position_effect shows how
much the model prefers answer 1 regardless of content. With text answers
(gpt-6-luna), each order is printed as its own judgment, and orders_agree
shows whether the two orders gave the same choice.
"""

import sys

import iit
from iit.judge import pairwise

which = sys.argv[1] if len(sys.argv) > 1 else "qwen"
if which == "qwen":
    llm = iit.LocalLLM("Qwen/Qwen3-4B-Instruct-2507")
elif which == "gemma":
    llm = iit.LocalLLM("google/gemma-3-4b-it")
elif which == "mistral":
    llm = iit.LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)
elif which == "openai":
    llm = iit.APILLM("gpt-6-luna")
else:
    sys.exit("choose qwen, gemma, mistral, or openai")

print("\n--- generate ---")
print(llm.generate("In one sentence, what does a third grader need to know to find the "
                   "main idea of a short story?", max_new_tokens=80))

print("\n--- judgment ---")
build = lambda a, b: f"Which animal is larger?\n1. {a}\n2. {b}\nAnswer with only 1 or 2.\nAnswer:"
for r in iit.judge.expand({}, pairwise(llm, build, "an elephant", "a mouse")):
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
print("log-probabilities" if llm.uses_logprobs else "text answers (no log-probabilities)")

print("\n--- interpretation of one item ---")
items = iit.load_items("examples/data/items.json")
item = items["101"]
prompt = iit.interpret.prompt_alternate if which == "gemma" else iit.interpret.prompt_default
print(iit.interpret.interpret_item(item, llm, "English Language Arts and Literacy", prompt))
