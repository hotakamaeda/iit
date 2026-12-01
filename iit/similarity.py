"""
BERTScore similarity (Zhang et al., 2020), used to judge item aggregation.

BERTScore matches every token of one text to its most similar token in the
other using contextual embeddings and averages the cosine similarities. It is
deterministic and has no presentation order, so it needs no debiasing, and it
responds smoothly to small differences between nearly identical texts.

The default embeddings are DeBERTa-v3-large at layer 18. Inverse document
frequency weights are computed over the texts being compared, so wording that
every summary shares counts less.

BERTScore needs the [local] install. It runs fastest on a GPU, and a CPU is
practical for small runs such as the example data.

PyTorch older than 2.6 cannot load the official DeBERTa-v3-large weights,
which are stored as a .bin file. With the default model and an older PyTorch,
BERTScoreJudge calls download_deberta(), which fetches a safetensors copy from
the model repository's conversion branch into models/deberta-v3-large.
"""

from collections import Counter, defaultdict
from math import log

from .utils import missing_local


def download_deberta(local_dir="models/deberta-v3-large"):
    """Download DeBERTa-v3-large as safetensors and return the folder to pass as model_type."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise missing_local("download_deberta", e) from None
    return snapshot_download("microsoft/deberta-v3-large", revision="refs/pr/4",
                             local_dir=local_dir, ignore_patterns=["*.bin", "*.h5", "*.msgpack"])


def _torch_older_than(major, minor):
    import torch
    parts = torch.__version__.split("+")[0].split(".")
    return (int(parts[0]), int(parts[1])) < (major, minor)


class BERTScoreJudge:
    """
    model_type   a Hugging Face model id or a local folder
    num_layers   the layer whose embeddings are used. Give it explicitly for
                 models not in bert_score's own table, such as DeBERTa-v3.
    metric       "F" (default), "R", or "P"
    """

    def __init__(self, model_type="microsoft/deberta-v3-large", num_layers=18, device=None,
                 metric="F"):
        try:
            from bert_score import BERTScorer
        except ImportError as e:
            raise missing_local("BERTScoreJudge", e) from None
        if model_type == "microsoft/deberta-v3-large" and _torch_older_than(2, 6):
            print("  PyTorch is older than 2.6, so DeBERTa-v3-large is loaded from its "
                  "safetensors copy (models/deberta-v3-large)")
            model_type = download_deberta()
        self.model_type, self.num_layers, self.metric = model_type, num_layers, metric
        print(f"  loading BERTScore with {model_type}, layer {num_layers}")
        self.scorer = BERTScorer(model_type=model_type, num_layers=num_layers, idf=False,
                                 device=device)
        # A tokenizer loaded from a local folder can report a huge sentinel max
        # length that the fast tokenizer cannot use for truncation.
        if self.scorer._tokenizer.model_max_length > 100_000:
            self.scorer._tokenizer.model_max_length = 512

    def fit_idf(self, texts):
        """
        IDF weights over texts, idf(w) = log((N + 1) / (df(w) + 1)). bert_score
        computes these with a multiprocessing pool, which fails on Windows when
        run from an interactive console, so they are computed here instead.
        """
        from bert_score.utils import sent_encode
        df = Counter()
        for t in texts:
            df.update(set(sent_encode(self.scorer._tokenizer, t)))
        n = len(texts)
        idf = defaultdict(lambda: log((n + 1) / 1))
        idf.update({tok: log((n + 1) / (c + 1)) for tok, c in df.items()})
        self.scorer._idf_dict, self.scorer._idf = idf, True

    def score(self, pairs, batch_size=32):
        """{(reference, candidate): {"P", "R", "F"}} for a list of text pairs."""
        pairs = list(dict.fromkeys(pairs))
        P, R, F = self.scorer.score([c for _, c in pairs], [r for r, _ in pairs],
                                    batch_size=batch_size, verbose=True)
        return {p: {"P": float(a), "R": float(b), "F": float(c)}
                for p, a, b, c in zip(pairs, P, R, F)}
