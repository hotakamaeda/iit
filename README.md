# IIT: Item Interpretation Theory

IIT reports test performance as text instead of a single score. A language model writes an interpretation of every item response, those interpretations are summarized into a description of the student, and each step is validated with judgments made by a language model, following an argument-based approach to validity.

| Inference | Question | Module |
|---|---|---|
| Interpretation | Does each interpretation describe its own item and response option? | `iit.interpret`, `iit.validate_interpretation` |
| Summarization | Does a summary represent the interpretations it was written from? | `iit.summarize`, `iit.validate_summarization` |
| Generalization | Is a summary stable when one item is added or removed? | `iit.aggregation`, `iit.similarity` |
| Generalization | Do summaries agree across models and wordings? | `iit.validate_generalization` |
| Extrapolation | Do summaries relate to other measures, such as IRT scores? | `iit.score_btl` (BTL scores), `iit.predict_responses` |

> **Status.** Early release. All steps are included, but the API may still change.

## Install

To run models on your own GPU, install PyTorch with CUDA first. On Windows in particular, a plain `pip install torch` installs a version without GPU support. Pick the command for your system at [pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Then install iit with the parts you need:

```bash
pip install "iit[local] @ git+https://github.com/<you>/iit.git"       # Hugging Face models on your machine
pip install "iit[api] @ git+https://github.com/<you>/iit.git"         # OpenAI-compatible APIs
pip install "iit[bertscore] @ git+https://github.com/<you>/iit.git"   # BERTScore for item aggregation
```

4-bit and 8-bit loading needs a CUDA GPU.

**Tested with** Python 3.12, torch 2.7.1 (CUDA 11.8), transformers 5.24, bitsandbytes 0.50, bert-score 0.3.13, openai 3.61, accelerate 1.16, numpy 2.5, and pandas 3.1, on Windows 11 with an NVIDIA GPU. Other versions are likely to work. If something fails, try these.

## Quickstart

```python
import iit
from iit import interpret, validate_interpretation as vi

items = iit.load_items("examples/data/items.json")

writer = iit.LocalLLM("Qwen/Qwen3-4B-Instruct-2507")          # or iit.APILLM("gpt-6-luna")
interpret.generate_interpretations(items, writer, source="qwen",
                                   subject="English Language Arts and Literacy")

judge = iit.LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)
vi.item_pairwise(items, judge, "English Language Arts and Literacy", sources=["qwen"])
```

The `examples/` folder runs every step in order: `01_interpretations.py`, `02_summaries.py`, and `03_generalization_extrapolation.py`.

Summaries are the slowest part of IIT. Every summary is cached under its writer and exact prompt, so a rerun or a later step that needs the same summary does not write it again. Start with `max_students` set to a few students to check a step on real models, then run it in full.

## Models

Every model is either a `LocalLLM` (Hugging Face, runs on your machine) or an `APILLM` (an OpenAI-compatible API). The defaults are set up and tested for these models.

| Role | Model |
|---|---|
| Writing interpretations and summaries | `LocalLLM("Qwen/Qwen3-4B-Instruct-2507")` |
| A second writer, for comparisons across models | `LocalLLM("google/gemma-3-4b-it")` (gated, accept the license on Hugging Face first) |
| Judging | `LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)` |
| Either, through the OpenAI API | `APILLM("gpt-6-luna")`. It returns no usable log-probabilities, so it judges from text answers. |

Other models often need different settings, such as stop tokens, chat template options, or API parameters. If you use another model, check it with `examples/00_check_models.py` and adjust `iit/llm.py` as needed.

Judgments use the log-probabilities of the answer labels when the model provides them. For models that do not, such as `gpt-6-luna`, judgments are made from the text answer. `APILLM` tries log-probabilities first and switches to text answers if the API refuses them. Pass `logprobs=False` to use text answers with any model.

**If your items are secure, use local models.** Item text is sent to the model, so an external API would expose it.

Use a judge from a different model family than the writer, so that the judge does not favor its own writing.

## Data

`examples/data/` holds made-up example data: 13 original grade 3 ELA items with passages, evidence statements, and option rationales, and 40 students whose responses were simulated from a 2PL model.

Human-written evidence statements and option rationales are optional. Without them, interpretations from two models are checked against each other instead (`reference="gemma"` in place of `reference="human"`). `examples/make_example_data.py` regenerates it. The format is described at the top of `iit/data.py`.

## How judgments work

Every check is a binary judgment, |X − A| < |X − B|. The judge sees a reference X and two candidates and picks the one that belongs with X. Chance is .5.

Language models tend to prefer one answer position. With `debias=True` (the default), each judgment is made in both presentation orders.

- **With log-probabilities**, the answer logits of the two orders are combined, which removes the position preference.
- **With text answers**, both orders are run and saved, but the result comes from one order chosen at random. Position bias then adds noise rather than a systematic error, and `orders_agree` shows how often the two orders gave the same choice.

With `debias=False`, one order is run, chosen at random. Random choices are controlled by each function's `seed` argument (default 0). Both orders' log-probabilities, or both orders' raw answers and votes, are saved with every judgment, so results can be re-analyzed with another debiasing procedure.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use stand-in models, so they need no GPU or API key.

## License

Released under the MIT License. The example data is AI-generated and is included only to demonstrate the code.
