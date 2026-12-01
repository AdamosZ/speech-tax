"""FLEURS test sets for English (en_us) and French (fr_fr), restricted to sentences
that were recorded in both languages.

FLEURS sentences come from FLORES-200, so sentence `id` N is the same sentence
(professionally translated) in every language. That gives parallel speech: the same
content, read aloud by native speakers, in both languages.
"""
from __future__ import annotations

import tarfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO = "google/fleurs"
LANGS = {"en": "en_us", "fr": "fr_fr"}
COLS = ["id", "file", "raw", "norm", "phonemes", "n_samples", "gender"]
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"


@dataclass
class Utterance:
    sid: int        # FLORES sentence id (shared across languages)
    lang: str
    path: Path
    ref: str        # raw transcript
    seconds: float
    gender: str


def _download(path_in_repo: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, path_in_repo, repo_type="dataset"))


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", names=COLS, quoting=3, dtype={"id": int})


def pick_parallel(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """One recording per sentence per language, only sentences present in every language.

    FLEURS often has 2-3 readers per sentence. Taking the first listed recording keeps
    one utterance per sentence, so every sentence weighs the same in both languages.
    """
    shared = set.intersection(*(set(t.id) for t in tables.values()))
    return {lang: t[t.id.isin(shared)].drop_duplicates("id").sort_values("id").reset_index(drop=True)
            for lang, t in tables.items()}


def load_fleurs() -> dict[str, list[Utterance]]:
    tables = {lang: read_tsv(_download(f"data/{code}/test.tsv")) for lang, code in LANGS.items()}
    chosen = pick_parallel(tables)
    out = {}
    for lang, t in chosen.items():
        code = LANGS[lang]
        wav_dir = CACHE / code
        wanted = set(t.file)
        if not wav_dir.exists() or not wanted <= {p.name for p in wav_dir.glob("*.wav")}:
            wav_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(_download(f"data/{code}/audio/test.tar.gz")) as tar:
                for m in tar:
                    name = Path(m.name).name
                    if m.isfile() and name in wanted:
                        m.name = name
                        tar.extract(m, wav_dir, filter="data")
        out[lang] = [Utterance(int(r.id), lang, wav_dir / r.file, r.raw, r.n_samples / 16000, r.gender)
                     for r in t.itertuples()]
    return out
