"""
Language model wrappers.

Every model used in IIT does one of two things.

    generate(prompt)                  write text, such as an interpretation or a summary
    label_logprobs(prompt, labels)    score a fixed set of answer labels, such as
                                      ("1", "2") or ("A", "B", "C", "D")

label_logprobs works in one of two modes.

    logprobs=True    the label logits at the answer position, renormalized over the
                     labels. Differences between labels equal differences between
                     the raw logits, which is what the debiasing in iit.judge uses.
    logprobs=False   for models that do not return logits or token log-probabilities.
                     iit.judge then asks for a short answer with generate() and reads
                     the first label in it. text_orders decides how the two
                     presentation orders are saved: "separate" (default) keeps each
                     order as its own judgment, and "random" keeps one order chosen
                     at random. See iit.judge.

Defaults are set up and tested for

    LocalLLM("Qwen/Qwen3-4B-Instruct-2507")                     writing
    LocalLLM("google/gemma-3-4b-it")                            writing (a second model)
    LocalLLM("mistralai/Mistral-Small-Instruct-2409", bits=4)   judging
    APILLM("gpt-6-luna")                                        writing or judging

Other models may need different settings, such as their own stop tokens, chat
template options, or API parameters. Check a new model on a few prompts before
a long run.

Use a local model when item content is secure and cannot leave your machine.
"""

import math
import os
import re

import numpy as np

from .utils import missing_local



class LogprobsUnavailable(Exception):
    """The model cannot return log-probabilities. iit.judge uses text answers instead."""


def _normalize(z):
    z = np.asarray(z, dtype=float)
    return z - np.logaddexp.reduce(z)


def parse_label(text, labels):
    """The first label in a short answer, or None."""
    t = (text or "").strip().lstrip("*#(\"' ")
    for l in labels:
        if t.startswith(l) and (len(t) == len(l) or not t[len(l)].isalnum()):
            return l
    m = re.search(r"\b(" + "|".join(re.escape(l) for l in labels) + r")\b", t)
    return m.group(1) if m else None




# ---------------------------------------------------------------------------
# Local Hugging Face models
# ---------------------------------------------------------------------------

class LocalLLM:
    """
    A Hugging Face chat model.

    bits = 16 loads the model in bfloat16 (float16 on GPUs without bfloat16, which
    Gemma does not tolerate well).
    bits = 8 or 4 quantizes with bitsandbytes, which needs a CUDA GPU.
    max_input_tokens skips prompts that are too long instead of truncating them.
    """

    def __init__(self, model_id, bits=16, device=None, max_input_tokens=None, logprobs=True,
                 text_orders="separate"):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as e:
            raise missing_local("LocalLLM", e) from None

        self.model_id = model_id
        self.logprobs = logprobs
        self.text_orders = text_orders
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_input_tokens = max_input_tokens
        dtype = (torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported()
                 else torch.float16 if self.device == "cuda" else torch.float32)
        quant = None
        if bits == 4:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
        elif bits == 8:
            quant = BitsAndBytesConfig(load_in_8bit=True)

        print(f"  loading {model_id} ({bits}-bit) on {self.device}")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, quantization_config=quant, device_map=self.device)
        self.model.eval()

        # Gemma ends a turn with <end_of_turn> rather than eos.
        self.terminators = [self.tok.eos_token_id]
        eot = self.tok.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(eot, int) and eot >= 0 and eot != self.tok.unk_token_id:
            self.terminators.append(eot)
        self._label_ids = {}

    @property
    def uses_logprobs(self):
        return bool(self.logprobs)

    def _inputs(self, prompt, prefill=""):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True)
        # The chat template already holds any beginning-of-sequence token.
        inputs = self.tok(text + prefill, return_tensors="pt", add_special_tokens=False)
        if self.max_input_tokens and inputs["input_ids"].shape[1] > self.max_input_tokens:
            return None
        return inputs.to(self.device)

    def generate(self, prompt, max_new_tokens=512, prefill=""):
        """
        Greedy decoding. prefill is text placed at the start of the answer, such
        as "{" to suppress a preamble before JSON, and is included in the return.
        Returns "" if the prompt is longer than max_input_tokens.
        """
        import torch
        inputs = self._inputs(prompt, prefill)
        if inputs is None:
            return ""
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      eos_token_id=self.terminators, pad_token_id=pad)
        ids = out[0][inputs["input_ids"].shape[1]:]
        return prefill + self.tok.decode(ids, skip_special_tokens=True).strip()

    def _label_id(self, label):
        if label not in self._label_ids:
            self._label_ids[label] = self.tok.encode(label, add_special_tokens=False)[-1]
        return self._label_ids[label]

    def label_logprobs(self, prompt, labels):
        if not self.logprobs:
            raise LogprobsUnavailable(self.model_id)
        import torch
        inputs = self._inputs(prompt)
        if inputs is None:
            raise ValueError(f"prompt longer than max_input_tokens ({self.max_input_tokens})")
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1, :]
        return _normalize([float(logits[self._label_id(l)]) for l in labels])

    def unload(self):
        """Free GPU memory."""
        import gc
        import torch
        del self.model, self.tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# OpenAI-compatible APIs
# ---------------------------------------------------------------------------

class APILLM:
    """
    A chat model behind an OpenAI-compatible API. The API key is read from
    OPENAI_API_KEY unless api_key is given.

    The defaults suit gpt-6-luna, a reasoning model. reasoning_effort="none"
    turns reasoning off, which keeps answers short and cheap. Parameters set to
    None are not sent, so other models can be used by changing them, such as

        APILLM("Qwen/Qwen3-4B-Instruct-2507", base_url="http://localhost:8000/v1",
               api_key="none", reasoning_effort=None, max_tokens_arg="max_tokens",
               temperature=0)                                      # a local vLLM server

    logprobs=None tries token log-probabilities on the first judgment and falls
    back to text answers, with a warning, if the API refuses them. Set True or
    False to choose. OpenAI allows at most 5 top_logprobs. Labels missing from the top_logprobs tokens get a floor one
    nat below the least likely returned token.
    """

    def __init__(self, model="gpt-6-luna", base_url=None, api_key=None, logprobs=None,
                 reasoning_effort="none", temperature=None,
                 max_tokens_arg="max_completion_tokens", top_logprobs=5, text_orders="separate"):
        from openai import OpenAI
        self.model_id = model
        self.client = OpenAI(base_url=base_url,
                             api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.logprobs = logprobs
        self.text_orders = text_orders
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens_arg = max_tokens_arg
        self.top_logprobs = top_logprobs

    @property
    def uses_logprobs(self):
        return self.logprobs is not False

    def _chat(self, prompt, max_tokens, **extra):
        kw = {self.max_tokens_arg: max_tokens, **extra}
        if self.reasoning_effort is not None:
            kw["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        return self.client.chat.completions.create(
            model=self.model_id, messages=[{"role": "user", "content": prompt}], **kw)

    def generate(self, prompt, max_new_tokens=512, prefill=""):
        """prefill is not supported by most APIs and is ignored."""
        resp = self._chat(prompt, max_new_tokens)
        return (resp.choices[0].message.content or "").strip()

    def label_logprobs(self, prompt, labels):
        if self.logprobs is False:
            raise LogprobsUnavailable(self.model_id)
        try:
            resp = self._chat(prompt, 16, logprobs=True, top_logprobs=self.top_logprobs)
            content = resp.choices[0].logprobs.content
            top = content[0].top_logprobs
        except Exception as e:                       # the API refused log-probabilities
            if self.logprobs is True:
                raise
            print(f"  {self.model_id} did not return log-probabilities ({type(e).__name__}: {e})")
            self.logprobs = False
            raise LogprobsUnavailable(self.model_id) from e
        if len(top) < 2:
            # Only the chosen token came back, so there is no distribution to compare.
            if self.logprobs is True:
                raise ValueError(f"{self.model_id} returned log-probabilities for only one token")
            print(f"  {self.model_id} returned log-probabilities for only the chosen token, "
                  "not for the alternatives")
            self.logprobs = False
            raise LogprobsUnavailable(self.model_id)
        self.logprobs = True
        seen = {}
        for t in top:
            key = t.token.strip()
            seen[key] = max(seen.get(key, -math.inf), t.logprob)
        floor = min(t.logprob for t in top) - 1.0
        # Labels outside the returned tokens get the floor. iit.judge records how
        # many there were in each judgment and reports it at the end of a run.
        self.last_missing = [l for l in labels if l not in seen]
        return _normalize([seen.get(l, floor) for l in labels])

    def unload(self):
        pass
