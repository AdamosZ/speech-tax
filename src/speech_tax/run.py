"""Transcribe the parallel FLEURS sentences with each Whisper size, score, write results/.

python -m speech_tax.run                         # default models
python -m speech_tax.run --models tiny,base
Transcripts are cached in results/hyps/, so an interrupted run resumes where it stopped
and `--score-only` re-scores without a model.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_fleurs
from .measure import bootstrap_gap, bootstrap_rate, bootstrap_ratio, counts

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
HYPS = OUT / "hyps"

# faster-whisper model names -> (label, parameters)
MODELS = {
    "tiny": ("Whisper tiny", "39M"),
    "base": ("Whisper base", "74M"),
    "small": ("Whisper small", "244M"),
    "medium": ("Whisper medium", "769M"),
    "large-v3-turbo": ("Whisper large-v3-turbo", "809M"),
    "large-v3": ("Whisper large-v3", "1550M"),
}
DEFAULT = ["tiny", "base", "small", "large-v3-turbo"]


def transcribe(model_name: str, utts, lang: str, beam: int) -> dict[int, str]:
    path = HYPS / f"{model_name}__{lang}.jsonl"
    done = {}
    if path.exists():
        done = {r["sid"]: r["hyp"] for r in map(json.loads, path.read_text().splitlines())}
    todo = [u for u in utts if u.sid not in done]
    if not todo:
        return done
    import soundfile as sf
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    HYPS.mkdir(parents=True, exist_ok=True)
    t0, audio = time.time(), 0.0
    with path.open("a") as f:
        for i, u in enumerate(todo, 1):
            audio_arr, sr = sf.read(u.path, dtype="float32")   # FLEURS is 16 kHz mono
            assert sr == 16000, sr
            segs, _ = model.transcribe(audio_arr, language=lang, beam_size=beam,
                                       condition_on_previous_text=False)
            hyp = " ".join(s.text.strip() for s in segs)
            done[u.sid] = hyp
            f.write(json.dumps({"sid": u.sid, "hyp": hyp}, ensure_ascii=False) + "\n")
            f.flush()
            audio += u.seconds
            if i % 50 == 0:
                print(f"  {model_name}/{lang}: {i}/{len(todo)}  {audio / (time.time() - t0):.1f}x realtime", flush=True)
    return done


def score(models: list[str], data) -> pd.DataFrame:
    rows, per = [], []
    for m in models:
        c = {}
        for lang, utts in data.items():
            path = HYPS / f"{m}__{lang}.jsonl"
            if not path.exists():
                break
            hyp = {r["sid"]: r["hyp"] for r in map(json.loads, path.read_text().splitlines())}
            if any(u.sid not in hyp for u in utts):
                break
            c[lang] = pd.DataFrame([{"sid": u.sid, **counts(u.ref, hyp[u.sid])} for u in utts])
            per.append(c[lang].assign(model=m, lang=lang, hyp=[hyp[u.sid] for u in utts]))
        if len(c) != len(data):
            print(f"skip {m}: transcripts incomplete")
            continue
        label, params = MODELS[m]
        for unit, err, n in [("wer", "word_err", "words"), ("cer", "char_err", "chars")]:
            for lang in ("en", "fr"):
                v, lo, hi = bootstrap_rate(c[lang][err].to_numpy(), c[lang][n].to_numpy())
                rows.append({"model": m, "label": label, "params": params, "metric": unit, "what": lang,
                             "value": v, "ci_lo": lo, "ci_hi": hi})
            v, lo, hi = bootstrap_gap(c["fr"][err].to_numpy(), c["fr"][n].to_numpy(),
                                      c["en"][err].to_numpy(), c["en"][n].to_numpy())
            rows.append({"model": m, "label": label, "params": params, "metric": unit, "what": "gap_fr_minus_en",
                         "value": v, "ci_lo": lo, "ci_hi": hi})
            v, lo, hi = bootstrap_ratio(c["fr"][err].to_numpy(), c["fr"][n].to_numpy(),
                                        c["en"][err].to_numpy(), c["en"][n].to_numpy())
            rows.append({"model": m, "label": label, "params": params, "metric": unit, "what": "ratio_fr_over_en",
                         "value": v, "ci_lo": lo, "ci_hi": hi})
    if per:
        pd.concat(per).to_csv(OUT / "per_sentence.csv.gz", index=False)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT))
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    models = args.models.split(",")

    data = load_fleurs()
    print({k: f"{len(v)} sentences, {sum(u.seconds for u in v) / 60:.1f} min audio" for k, v in data.items()})
    if not args.score_only:
        for m in models:
            for lang, utts in data.items():
                t0 = time.time()
                transcribe(m, utts, lang, args.beam)
                print(f"{m}/{lang} done in {time.time() - t0:.0f}s", flush=True)

    res = score(models, data)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "results.csv", index=False, float_format="%.4f")
    print(res[res.metric == "wer"].to_string(index=False))

    from .chart import chart
    chart(res, OUT / "chart.png")


if __name__ == "__main__":
    main()
