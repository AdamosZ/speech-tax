import numpy as np
import pandas as pd

from speech_tax.data import pick_parallel
from speech_tax.measure import bootstrap_gap, bootstrap_rate, counts, edit_distance, normalize


def test_normalize_french():
    assert normalize("L’eau, c'est   peut-être À boire !") == "l eau c est peut être à boire"


def test_accents_count():
    assert counts("à la maison", "a la maison")["word_err"] == 1


def test_edit_distance():
    assert edit_distance("a b c".split(), "a x c d".split()) == 2
    assert edit_distance([], ["a"]) == 1


def test_counts_perfect():
    c = counts("Hello, world.", "hello world")
    assert c["word_err"] == 0 and c["words"] == 2 and c["char_err"] == 0


def test_corpus_rate_is_ratio_of_sums():
    err, n = np.array([1, 0]), np.array([1, 9])
    assert bootstrap_rate(err, n, B=10)[0] == 0.1


def test_gap_zero_when_identical():
    e, n = np.array([1, 2, 3]), np.array([10, 10, 10])
    assert bootstrap_gap(e, n, e, n, B=50) == (0.0, 0.0, 0.0)


def test_pick_parallel():
    en = pd.DataFrame({"id": [1, 1, 2, 3], "file": ["a", "b", "c", "d"]})
    fr = pd.DataFrame({"id": [3, 2, 2, 4], "file": ["e", "f", "g", "h"]})
    p = pick_parallel({"en": en, "fr": fr})
    assert p["en"].id.tolist() == p["fr"].id.tolist() == [2, 3]
    assert p["fr"].file.tolist() == ["f", "e"]


def test_ratio():
    from speech_tax.measure import bootstrap_ratio
    e, n = np.array([1, 1]), np.array([10, 10])
    assert bootstrap_ratio(2 * e, n, e, n, B=20) == (2.0, 2.0, 2.0)
