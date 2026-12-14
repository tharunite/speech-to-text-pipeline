# Run log

Everything below was run on this machine (1 vCPU, CPU-only, Python 3.10) on
14 Dec 2026. Model weights come from the Hugging Face cache on first use; no
paid API is called anywhere.

## 1. Environment

```
$ python3 -m pip install -r requirements-dev.txt
$ ffmpeg -version | head -1
ffmpeg version 8.1.3-instinct
$ python3 -c "import faster_whisper, ctranslate2; print(faster_whisper.__version__, ctranslate2.__version__)"
1.2.1 4.9.3
```

## 2. Tests

```
$ python3 -m pytest -q tests
..........                                                               [100%]
10 passed
```

## 3. Smoke test

```
$ python3 -m stt.cli samples/audio/jfk.flac --outdir results/demo
jfk.flac: 11.0s audio, 1 chunk(s), model=base.en
  chunk 0:    0.0-  11.0s (  0.9s) -> And so my fellow Americans, ask not what your country can do for you,
  wrote results/demo/transcript.txt, transcript.json, segments.srt, segments.vtt, words.csv (22 words, 0.9s wall, RTF 0.082)
$ cat results/demo/transcript.txt
And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

Word timings from `results/demo/words.csv` (first rows):

```
"And",0.0,0.24,0.9
"so",0.24,0.42,0.99
"my",0.42,0.5,0.99
```

## 4. Samples and conditions

```
$ python3 scripts/build_long_sample.py
wrote samples/audio/long-mixed.wav (355.7s, 40 clips, 40 reference segments)
$ python3 scripts/make_conditions.py
wrote 20 noisy and 20 telephone files under samples/conditions
```

## 5. Word error rate

```
$ python3 scripts/evaluate.py --model tiny.en --conditions clean --bootstrap 2000
tiny.en   clean-read  clean      WER  5.51% (11S 3D 0I over 254 words) 95% CI [2.12%, 8.43%]
tiny.en   meeting     clean      WER 24.50% (13S 16D 8I over 151 words) 95% CI [14.04%, 38.40%]

$ python3 scripts/evaluate.py --model base.en --conditions clean,noise10db,telephone --bootstrap 2000
base.en   clean-read  clean      WER  7.09% (13S 4D 1I over 254 words) 95% CI [3.11%, 10.20%]
base.en   clean-read  noise10db  WER 13.78% (25S 5D 5I over 254 words) 95% CI [6.90%, 20.00%]
base.en   clean-read  telephone  WER  9.45% (14S 5D 5I over 254 words) 95% CI [6.19%, 12.33%]
base.en   meeting     clean      WER 28.48% (11S 15D 17I over 151 words) 95% CI [15.44%, 46.90%]
base.en   meeting     noise10db  WER 63.58% (63S 26D 7I over 151 words) 95% CI [51.97%, 75.68%]
base.en   meeting     telephone  WER 23.84% (13S 15D 8I over 151 words) 95% CI [13.13%, 37.75%]

$ python3 scripts/evaluate.py --model small.en --conditions clean --bootstrap 2000
small.en  clean-read  clean      WER  5.91% (11S 2D 2I over 254 words) 95% CI [1.50%, 9.41%]
small.en  meeting     clean      WER 26.49% (7S 22D 11I over 151 words) 95% CI [16.87%, 38.52%]
```

Mean realtime factors (wall time / audio duration) from the same runs:
tiny.en 0.05 / 0.08, base.en 0.11 / 0.20, small.en 0.34 / 0.55
(clean-read / meeting).

## 6. Long audio: chunked vs single pass

```
$ python3 scripts/compare_chunking.py base.en
chunked: WER 16.30% over 810 words, 14 chunk(s), 28.997s
single-pass: WER 11.48% over 810 words, 1 chunk(s), 18.171s
```

Per-clip check inside the same run: the 20 clips scored 15.1% when transcribed
individually (18 errors / 254 words + 43 errors / 151 words), so cutting the long
file cost about 1.2 points and the remaining gap to the single pass is context
lost at each cut. Errors were spread across clips, not clustered at the cuts.

## 7. Chunk target sweep

```
$ python3 scripts/sweep_chunk_target.py base.en 15,30,60
target    15s ->  35 chunks, WER 17.90%,  38.0s
target    30s ->  14 chunks, WER 16.30%,  21.7s (cache warm for the merge step)
target    60s ->   7 chunks, WER 21.48%,  21.7s
```

## 8. Things that went wrong on the way

- The first version of the chunk cache keyed on the file name, so a clip and its
  noisy copy (same stem, different audio) returned each other's transcripts and
  every condition scored identically. Fixed by hashing the decoded samples into
  the cache path (`_audio_digest` in `stt/pipeline.py`).
- The first merge rule cut words at the exact cut point, which could keep a word
  mangled at the end of one chunk and drop the clean copy from the next. Replaced
  with per-chunk ownership of the middle of each span.
- `vad_filter` is off by default; enabling it is an open experiment.
