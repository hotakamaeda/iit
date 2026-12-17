# IIT: Item Interpretation Theory

IIT reports test performance as text instead of a single score. A language model writes an interpretation of every item response, the interpretations of a student's responses are summarized into a description of that student, and each step is checked with judgments made by a language model, following an argument-based approach to validity.

| Inference | Question | Module |
|------------------------|------------------------|------------------------|
| Interpretation | Does each interpretation describe its own item and response option? | `iit.interpret`, `iit.validate_interpretation` |
| Summarization | Does a summary represent the interpretations it was written from? | `iit.summarize`, `iit.validate_summarization` |
| Generalization | Is a summary stable when one item is added or removed? | `iit.aggregation`, `iit.similarity` |
| Generalization | Do summaries agree across models and wordings? | `iit.validate_generalization` |
| Extrapolation | Do summaries relate to other measures, such as IRT scores? | `iit.score_btl`, `iit.predict_responses` |

> **Status.** Early release. All steps are included, but functions may still change.

## What it can and cannot do

**It can handle**

- Multiple-choice items with two or more options and exactly one correct answer. Items on one test can have different numbers of options.
- Items with a passage or other text stimulus, and items without one.
- Tests of any length, with items grouped into sets that share a passage.
- Items with or without human-written interpretations (evidence statements and option rationales). Agreement checks compare one source of interpretations with a reference you choose, such as `reference="human"` or `reference="gemma"`.
- Local models through Hugging Face, and models behind an OpenAI-compatible API.
- Judge models with or without token log-probabilities.

**It cannot handle**

- Other item types, such as multiple select, matching, constructed response, or items scored with partial credit.
- Items with more than one correct answer.
- Images, audio, tables, or video in items or passages. Only text is used.

The prompts are written in English and were developed for a grade 3 English language arts test. Other subjects and grades are set through the `subject` and `grade` arguments, but have not been studied.

## Install

Choose one of two installs, depending on whether you will run models on your own computer.

**API models only.** No GPU needed, and it works on any computer:

``` bash
pip install "iit @ git+https://github.com/hotakamaeda/iit.git"
```

**Local models and BERTScore**, run on your own GPU (a CPU works for small runs). Install PyTorch with CUDA first. On Windows in particular, a plain `pip install torch` installs a version without GPU support. Pick the command for your system at [pytorch.org](https://pytorch.org/get-started/locally/), for example:

``` bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install "iit[local] @ git+https://github.com/hotakamaeda/iit.git"
```

If you start with the API install and later use a local model, iit tells you which command to run.

4-bit and 8-bit model loading needs a CUDA GPU. Some models on Hugging Face require you to accept their license on the model page and log in with `hf auth login` before they can be downloaded.

**Tested with** Python 3.12, torch 2.7.1 (CUDA 11.8), transformers 5.24, bitsandbytes 0.50, bert-score 0.3.13, openai 3.61, accelerate 1.16, numpy 2.5, and pandas 3.1, on Windows 11 with an NVIDIA GPU. Other versions are likely to work. If something fails, try these.

## Quickstart

``` python
import iit
from iit import interpret, validate_interpretation as vi

SUBJECT = "English Language Arts and Literacy"
items = iit.load_items("examples/data/items.json")

writer = iit.LocalLLM("Qwen/Qwen3-4B-Instruct-2507")
interpret.generate_interpretations(items, writer, source="qwen", subject=SUBJECT)
writer.unload()

judge = iit.LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)
vi.item_pairwise(items, judge, SUBJECT, sources=["qwen"])
```

The `examples/` folder runs every step in order.

| Script | What it does |
|------------------------------------|------------------------------------|
| `00_check_models.py` | Checks that a model loads, writes text, and makes a sensible judgment |
| `01_interpretations.py` | Writes interpretations with two models and checks them |
| `02_summaries.py` | Writes summaries, checks what they represent, and measures item aggregation |
| `03_generalization_extrapolation.py` | Rewrites summaries, checks agreement across versions, scores summaries with BTL, and predicts item responses |

Run them from the repository root, for example `python examples/01_interpretations.py`. Results are saved to `examples/example_output/`, which already holds the results of a run, so you can look at them without running anything.

Summarization is the slowest part of IIT. Every summary is cached under the model and the exact prompt that produced it, so a rerun, or a later step that needs the same summary, does not write it again. Long judgment runs save as they go and resume where they stopped. The example scripts start with `MAX_STUDENTS = 3` so every step can be checked quickly. Set it to `None` for a full run.

## Models

Models are used through two classes.

- `LocalLLM` runs a Hugging Face model on your own machine.
- `APILLM` calls an OpenAI-compatible API, including OpenAI itself and local servers such as vLLM.

``` python
writer = iit.LocalLLM("Qwen/Qwen3-4B-Instruct-2507")
judge = iit.LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)
api = iit.APILLM("gpt-6-luna")                 # reads OPENAI_API_KEY
```

The paper used three local models: Qwen3-4B-Instruct-2507 and Gemma 3 4B to write interpretations and summaries, and Mistral-Small-Instruct-2409 as the judge. API models were not used in the paper. Other models may need different settings, so check a new model with `examples/00_check_models.py` before a long run.

## How judgments work

Every check is a binary judgment, \|X − A\| \< \|X − B\|. The judge sees a reference X and two candidates and picks the one that belongs with X. The proportion of judgments in which the right candidate wins is the accuracy, and chance is .5.

Language models tend to prefer one answer position. With `debias=True` (the default), each judgment is made in both presentation orders.

- **With log-probabilities**, the answer logits of the two orders are combined, which removes the preference for one position. This is recommended and was used in our paper.
- **With text answers**, used for models that do not return log-probabilities, both orders are run, and by default each order is saved as its own judgment, so every pair gives two rows (`order_used` 1 and 2). A judge that always picks the same position then gets one row right and one wrong, so position bias adds noise rather than a systematic error. To keep one row per pair instead, with the result from one order chosen at random, create the model with `text_orders="random"`. Either way, `orders_agree` shows how often the two orders gave the same choice.

With `debias=False`, one order is run, chosen at random. Random choices are controlled by each function's `seed` argument (default 0). Both orders' log-probabilities, or both orders' answers, are saved with every judgment, so results can be re-analyzed with another debiasing procedure.

`APILLM` tries log-probabilities first and switches to text answers, with a warning, if the API does not provide them.

## Data

Items and students are two JSON files. The format is described at the top of `iit/data.py`.

- `items.json` holds each item's stem, options, correct option, and passage, plus human interpretations if you have them.
- `students.json` holds each student's selected options and scores, grouped into item sets in the order they were administered, plus any other scores such as IRT ability estimates.

`examples/data/` holds 13 grade 3 ELA items with two passages and 40 students whose responses were simulated from a 2PL IRT model. `examples/make_example_data.py` regenerates it.

## Tests

``` bash
pip install -e ".[dev]"
pytest
```

The tests use stand-in models, so they need no GPU, model downloads, or API key.

## Future Research Topics

We invite researchers to extend this work. IIT research requires little data, so many of these topics can be studied with modest resources.

### Construction
- Interpreting constructed response items
- Designing items that leverage IIT
- Controlling item order effects and item weighting in summarization
- Optimizing summary length
- Expressing uncertainty in summaries
- Creating summaries with multimodal input and output
- Summarizing a group of students
- Detecting and revising low-quality item interpretations and summaries

### Validation
- Comparing LLM and human judgments in every LLM role
- Inference for comparing multiple summaries
- Discussing IIT in the context of other validity terms, such as construct, predictive, concurrent, convergent, and discriminant validity
- Improving the efficiency of binary judgments
- Methods for validation that do not rely on binary judgments
- Addressing the LLM tendency in binary judgments to select item interpretations that say "correct" over "incorrect"
- Exploring alternative LLMs
- Standardizing the choice of *B* in binary judgments
- Examining the stability of interpretations and summaries across LLMs
- Detecting bias in interpretations and summaries across student groups

### Relation to Measurement
- Aligning summaries with scores and performance categories from measurement models
- Creating summaries that include measurement scores embedded within
- Examining the correspondence of item interpretations with item difficulty and discrimination
- Revisiting the prediction of quantitative properties from text, with qualitative information as primary

### Reporting and Use
- Summary presentation design
- Adapting a single summary for different audiences
- Human review of summaries, including by lay audiences
- Comparing the decisions users make from summaries, scores, and subscores
- Evaluating the effect of summaries as formative feedback on student growth

### Extensions
- Applying IIT to fully personalized assessment
- Applying IIT to psychological assessment of attitudes and aptitudes

## Citation (preprint)

Maeda, H., & Lu, Y. (2026). Item Interpretation Theory: Constructing and validating text summaries of student performance [Preprint]. EdArXiv. https://doi.org/10.35542/osf.io/3utak_v1

## License

Released under the MIT License. The example data is AI-generated and is included only to demonstrate the code.
