# speech-tax

**How much worse is speech recognition in French than in English, on the same sentences?**

Whisper is the default open speech-to-text model. Meeting notes, subtitles and
voice assistants are built on it, and the small versions are what runs on a
laptop or a phone. This repo measures its error rate on the same sentences read
aloud in English and in French, across four model sizes.

![Whisper, English vs French](results/chart.png)

## Findings

On 332 sentences that FLEURS recorded in both languages (54.6 min of English
audio, 58.7 min of French), each read by a native speaker:

- **The small models are 2 to 2.8 times worse in French.** Whisper tiny gets
  13.2% of English words wrong and 37.2% of French words. Base: 9.8% vs 24.0%.
  Small: 6.7% vs 13.5%.
- **The large model almost closes the gap.** large-v3-turbo is at 5.0% in
  English and 6.1% in French. Counting characters instead of words, the
  difference is no longer significant (2.3% vs 2.1%).
- **So the French tax is mostly a size tax.** The models that fit on a phone
  or run fast on a laptop CPU are where French users pay. The size you can
  afford to run decides how much worse French gets.

### Full results

Word error rate (WER) and character error rate (CER), in %, with 95%
bootstrap CIs over sentences. The ratio is French ÷ English, paired over the
same sentences.

| Model | Params | WER EN | WER FR | WER FR/EN | CER EN | CER FR | CER FR/EN |
|---|---|---|---|---|---|---|---|
| Whisper tiny | 39M | 13.2 [12.0, 14.7] | 37.2 [35.1, 39.4] | 2.81× [2.52, 3.13] | 6.0 [5.3, 6.7] | 15.8 [14.8, 16.8] | 2.65× [2.33, 3.00] |
| Whisper base | 74M | 9.8 [8.8, 10.9] | 24.0 [22.4, 25.6] | 2.46× [2.18, 2.77] | 4.4 [3.9, 5.0] | 9.8 [9.1, 10.5] | 2.21× [1.93, 2.55] |
| Whisper small | 244M | 6.7 [5.9, 7.6] | 13.5 [12.3, 14.8] | 2.01× [1.74, 2.34] | 2.9 [2.5, 3.3] | 5.6 [4.9, 6.3] | 1.94× [1.61, 2.32] |
| Whisper large-v3-turbo | 809M | 5.0 [4.4, 5.7] | 6.1 [5.3, 6.9] | 1.21× [1.04, 1.41] | 2.3 [2.0, 2.7] | 2.1 [1.8, 2.4] | 0.90× [0.75, 1.08] |

Exact numbers are in [`results/results.csv`](results/results.csv). Every
transcript is in [`results/hyps/`](results/hyps/), and per-sentence error
counts are in [`results/per_sentence.csv.gz`](results/per_sentence.csv.gz).

## Method

- **Parallel speech.** FLEURS sentences come from FLORES-200, so sentence *N*
  is the same sentence, professionally translated, in every language. Only
  sentences recorded in both `en_us` and `fr_fr` test sets are used, with one
  recording per sentence per language (the first listed), so each sentence
  counts once on each side.
- **Language forced** (`language="en"` / `"fr"`). This measures recognition,
  not language detection.
- **Same decoding for every model:** `faster-whisper`, CPU int8, beam size 5,
  no conditioning on previous text.
- **One normaliser for both languages and both sides:** Unicode NFC,
  lowercase, punctuation to spaces (so `l'eau` → `l eau` in both reference and
  transcript). Accents are kept, because `a` vs `à` is a real error.
- **Corpus-level rates** (total errors ÷ total reference words), not a mean of
  per-sentence rates.
- **Uncertainty:** 2,000-sample percentile bootstrap over sentences. Gaps and
  ratios are paired, with a fixed seed.

## Limitations

- WER isn't perfectly comparable across languages. French has more short
  function words and agreement endings (`-é`/`-ée`/`-és`), and each wrong ending
  counts as a whole wrong word. CER is reported for that reason, and it tells
  the same story for the small models.
- 332 sentences, read news-style text, one speaker per sentence. Spontaneous
  speech, accents and noise are not covered.
- No number or spelling normalisation, the same in both languages. `organised`
  vs `organized` counts as an error in English, and a few FLEURS references
  contain typos. Both slightly inflate every score.
- Whisper large-v3 (non-turbo) and medium weren't run (CPU time). Adding them
  is a flag: `--models medium,large-v3`.
- Int8 quantisation on CPU can cost a little accuracy compared with float16
  on a GPU.

## Run it

```bash
pip install -e ".[dev]"
python -m speech_tax.run                        # tiny, base, small, large-v3-turbo; ~2.5 h on a laptop CPU
python -m speech_tax.run --models tiny,base     # quick run
python -m speech_tax.run --score-only           # re-score cached transcripts
pytest -q
```

## Why

This is part of a series measuring what French costs in everyday AI tooling:
[tokenizer-tax](https://github.com/AdamosZ/tokenizer-tax) (French takes more
tokens), [embedding-tax](https://github.com/AdamosZ/embedding-tax) (French
search is slightly less accurate) and this repo (French speech recognition is
worse, unless you can afford the big model).
