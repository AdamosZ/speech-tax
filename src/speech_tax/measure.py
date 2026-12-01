"""Text normalisation, word/character error counts and bootstrap. No model code."""
from __future__ import annotations

import re
import unicodedata

import numpy as np

# Apostrophes and hyphens split words ("l'eau" -> "l eau", "peut-être" -> "peut être")
# identically in reference and hypothesis, so French elision isn't scored as an error
# when both sides agree.
_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)


def normalize(text: str) -> str:
    """Language-neutral normaliser applied identically to references and hypotheses:
    Unicode NFC, lowercase, punctuation -> space, collapse whitespace. Accents are kept:
    'a' vs 'à' is a real error in French."""
    t = unicodedata.normalize("NFC", text).lower()
    t = t.replace("’", "'").replace("œ", "oe").replace("æ", "ae")
    t = _PUNCT.sub(" ", t)
    return " ".join(t.split())


def edit_distance(ref: list, hyp: list) -> int:
    """Levenshtein distance between two token sequences (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def counts(ref: str, hyp: str) -> dict[str, int]:
    r, h = normalize(ref), normalize(hyp)
    rc, hc = r.replace(" ", ""), h.replace(" ", "")
    return {"word_err": edit_distance(r.split(), h.split()), "words": len(r.split()),
            "char_err": edit_distance(list(rc), list(hc)), "chars": len(rc)}


def corpus_rate(err: np.ndarray, n: np.ndarray) -> float:
    """Corpus-level error rate = total errors / total reference units (not a mean of ratios)."""
    return float(err.sum() / n.sum())


def bootstrap_rate(err: np.ndarray, n: np.ndarray, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err), size=(B, len(err)))
    rates = err[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return corpus_rate(err, n), float(lo), float(hi)


def bootstrap_gap(err_a, n_a, err_b, n_b, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """rate_a - rate_b with a paired bootstrap: rows of a and b are the same sentences."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err_a), size=(B, len(err_a)))
    diffs = err_a[idx].sum(1) / n_a[idx].sum(1) - err_b[idx].sum(1) / n_b[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return corpus_rate(err_a, n_a) - corpus_rate(err_b, n_b), float(lo), float(hi)


def bootstrap_ratio(err_a, n_a, err_b, n_b, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """rate_a / rate_b with a paired bootstrap (same sentences in both)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err_a), size=(B, len(err_a)))
    ratios = (err_a[idx].sum(1) / n_a[idx].sum(1)) / (err_b[idx].sum(1) / n_b[idx].sum(1))
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return corpus_rate(err_a, n_a) / corpus_rate(err_b, n_b), float(lo), float(hi)
