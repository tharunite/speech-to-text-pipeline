# Local speech-to-text pipeline

Transcribes an audio file on CPU with an open Whisper model (no paid API), with
word-level timings, a timestamped segment file, silence-aware chunking for long
recordings, and a word error rate measured on samples I actually ran.

Default model: `base.en` via `faster-whisper` (CTranslate2, int8). Everything runs
locally; the only network use is the one-time model download.

## Results at a glance

Measured on 20 clips (405 reference words) transcribed with `base.en`, beam 5:

| sample set | what it is | WER |
| --- | --- | --- |
| clean read speech (10 clips, 254 words) | LibriSpeech dev-clean utterances, one reader | **7.1%** |
| meeting audio (10 clips, 151 words) | AMI meeting excerpts: overlapping speech, far-field mics, disfluencies | **28.5%** |

Same 20 clips, degraded on purpose, still `base.en`:

| condition | clean read | meeting |
| --- | --- | --- |
| clean | 7.1% | 28.5% |
| + white noise at 10 dB SNR | 13.8% | 63.6% |
| telephone band (300-3400 Hz, 8 kHz round trip) | 9.5% | 23.8% |

6-minute file with a known transcript (356 s, 810 words):

| mode | chunks | WER | wall time |
| --- | --- | --- | --- |
| chunked, 30 s target (this pipeline) | 14 | 16.3% | 29.0 s |
| one pass over the whole file (library's own windowing) | 1 | 11.5% | 18.2 s |

The chunked run scores 16.3% on the long file, while the same 20 clips scored
15.1% when transcribed one by one. So the cuts themselves cost about a point;
the rest of the gap to the single pass is context the model loses at every cut.

## Quickstart

```bash
python3 -m pip install -r requirements.txt
python3 -m stt.cli samples/audio/jfk.flac --outdir results/demo
```

```
jfk.flac: 11.0s audio, 1 chunk(s), model=base.en
  chunk 0:    0.0-  11.0s (  0.9s) -> And so my fellow Americans, ask not what your country can do for you,
  wrote results/demo/transcript.txt, transcript.json, segments.srt, segments.vtt, words.csv (22 words, 0.9s wall, RTF 0.082)
```

A long file:

```bash
python3 -m stt.cli samples/audio/long-mixed.wav --outdir results/long
```

Useful flags: `--model small.en`, `--chunk-target 20`, `--overlap 1.0`,
`--no-chunk` (single-pass baseline), `--cache-dir` (default `.cache/chunks`,
reuses per-chunk results so an interrupted long run resumes instead of restarting).

## Outputs

| file | contents |
| --- | --- |
| `transcript.txt` | plain text, one line per segment |
| `segments.srt`, `segments.vtt` | segment-level timestamps for subtitles or a player |
| `words.csv` | `word,start,end,probability` for every word |
| `transcript.json` | everything: model, chunk plan, segments with words, word list, timing and realtime factor |

## Model choice

`faster-whisper` runs Whisper through CTranslate2, so it needs no PyTorch and
quantises to int8 for CPU. On this 1-vCPU box, `base.en` transcribes at about
0.1x realtime (roughly 10 s of audio per second of compute), which makes the
whole sample set cheap to re-run.

I measured three English-only models on the same clips:

| model | clean read WER (95% CI) | meeting WER (95% CI) | mean realtime factor |
| --- | --- | --- | --- |
| `tiny.en` (~75 MB) | 5.5% (2.1-8.4) | 24.5% (14.0-38.4) | 0.05 / 0.08 |
| `base.en` (~145 MB) | 7.1% (3.1-10.2) | 28.5% (15.4-46.9) | 0.11 / 0.20 |
| `small.en` (~480 MB) | 5.9% (1.5-9.4) | 26.5% (16.9-38.5) | 0.34 / 0.55 |

The intervals overlap almost completely, so on this sample the three models are
not distinguishable. `base.en` is the default because it is the middle of the
range in speed and I would rather ship a default that does not embarrass itself
on harder audio than tune it to a 254-word set. `small.en` is the setting to use
when accuracy matters and time does not; it costs about 3x the compute here.

English-only (`.en`) variants are used because the target audio is English; the
multilingual models are the same code path if that changes.

## Chunking strategy

Long audio is decoded once to 16 kHz mono float32 through ffmpeg, then cut:

1. Short-time RMS is computed on 20 ms frames with a 10 ms hop.
2. For each boundary, the pipeline looks back up to 8 s before the 30 s target
   and cuts at the quietest frame it finds, so the cut lands in a pause rather
   than mid-word. If the file has no pause in that window it still cuts at the
   quietest available point and records `reason: quietest-available`.
3. Consecutive chunks share 0.5 s of audio around each cut. Each chunk owns the
   middle of its span; a word that starts inside the shared margin is taken from
   the neighbouring chunk, where it sits further from the edge of the audio the
   model saw. Words are therefore counted once and never at a chunk edge.
4. Every chunk's raw result is cached under `.cache/chunks/<file>-<audio hash>/`
   keyed by model, beam size, language and chunk bounds, so a long file can be
   resumed and re-merging is free.

`vad_filter` is left off: the pipeline does its own cutting and I did not want a
second voice-activity filter quietly dropping quiet speech. I have not measured
VAD on vs off; that is an open question below.

Cut length was chosen by measurement, not taste, on the 6-minute file:

| chunk target | chunks | WER |
| --- | --- | --- |
| 15 s | 35 | 17.9% |
| 30 s | 14 | 16.3% |
| 60 s | 7 | 21.5% |

30 s is the default because it is the best of the three here and it also caps
peak memory per model call. The 60 s result is worse, which I read as cuts
landing in worse places (fewer, longer chunks mean each cut matters more), not
as evidence that long chunks are bad in general.

## Word error rate

`stt/wer.py` implements the alignment directly: normalise, Levenshtein-align the
token lists, count substitutions, deletions and insertions, divide by the
reference word count. `tests/test_wer.py` cross-checks it against `jiwer` when
that package is installed.

Normalisation is applied to both sides, so it can only remove spelling-only
disagreements: lowercase, punctuation stripped, apostrophes removed
(`quilter's` -> `quilters`), `&` -> `and`, and a short abbreviation map
(`mr` -> `mister`, `dr` -> `doctor`, ...). Numbers written as digits by the model
against words in a reference still count as errors; I left that in rather than
hide it behind a number verbaliser.

Sample sets (all run end to end, references from the corpora):

- **clean read speech**: 10 LibriSpeech dev-clean utterances, one reader,
  254 reference words.
- **meeting audio**: 10 AMI excerpts from one scenario meeting, 151 reference
  words. Conversational, overlapping, far-field, with disfluencies.

The sets are small. That is why the tables carry 95% intervals from a
file-level bootstrap (2000 resamples): with 254 words, a one-word difference is
1.5 points of WER, so `tiny.en` at 5.5% and `base.en` at 7.1% are not a real
ranking. Treat the numbers as a sanity check on the pipeline, not a benchmark.

Reproduce:

```bash
python3 scripts/make_conditions.py           # noisy + telephone copies
python3 scripts/build_long_sample.py         # 6-minute file with a known transcript
python3 scripts/evaluate.py --model base.en --conditions clean,noise10db,telephone --bootstrap 2000
python3 scripts/compare_chunking.py base.en  # chunked vs single pass on the long file
python3 scripts/sweep_chunk_target.py base.en 15,30,60
```

## Failure modes

**Accented, non-native and conversational speech.** The meeting set is where the
pipeline falls apart: 28.5% WER against 7.1% on read speech, and the errors are
the kind that change meaning, not just spelling. Real examples from that set:

| reference | hypothesis |
| --- | --- |
| ... close it again straight away | ... close it against right away |
| we don't we're not actually sure what the user wants | we're not actually sure what the user wants |
| like dialogue acts to whatever characterisations | like Dialogon X to whatever characterizations |

I did not isolate accent as a variable. A 151-word sample cannot separate accent
from overlapping speech, microphone distance and disfluency, so the table above
reports one combined hard condition instead of inventing an "accent WER". What I
can say from the errors: the model drops short function words at the start of a
breath group, mangles rare nouns it has no context for (`dialogue acts` ->
`Dialogon X`), and resolves unclear vowels towards the more common word
(`straight` -> `right`). Mitigations that fit this pipeline: use `small.en` or
larger, keep whole utterances in one chunk rather than cutting near speaker
changes, and pass `initial_prompt` with names and domain terms, which I have not
wired up yet.

**Noise.** Adding white noise at 10 dB SNR roughly doubles WER on read speech
(7.1% -> 13.8%) and more than doubles it on meeting audio (28.5% -> 63.6%). The
degradation is not graceful: at 10 dB on the meeting clips the model starts
dropping whole phrases rather than substituting words, which is the failure mode
that makes a transcript dangerous to trust without listening. Mitigations:
denoise before transcription (ffmpeg `afftdn`, or a speech-enhancement model),
keep the microphone closer, and gate on the per-word `probability` column - low
confidence plus a big drop in word count is a reliable "do not trust this
passage" signal.

**Band-limited audio.** A telephone band (300-3400 Hz, 8 kHz) cost 2.4 points on
read speech but *improved* the meeting clips (28.5% -> 23.8%). I read that as the
band limit removing low-frequency room rumble that was hurting the meeting
audio, which is a reminder that "degraded" is not one direction.

**Silence and long gaps.** With `condition_on_previous_text=False` and no VAD,
the model occasionally invents a short phrase over near-silence, and punctuation
appears that was never spoken. On the 6-minute file the model also bridges the
0.7 s gaps between concatenated clips with commas and full stops, which inflates
insertions slightly.

**Long audio.** Chunking keeps memory flat and makes runs resumable, but each
cut throws away context: 16.3% chunked vs 11.5% single pass on the same file. For
files that fit in memory, `--no-chunk` is measurably better here.

## What I learned

I built this expecting the model to be the hard part. It wasn't. On 254 words of
clean speech `tiny.en`, `base.en` and `small.en` land within two points of each
other, which is smaller than the sampling error of a set that size; the audio
decides the number, not the model. The same model went from 7% to 28% when I
switched from audiobook speech to a meeting recording, and to 64% once I added
noise at 10 dB.

My first chunking attempt looked careful and was wrong in an interesting way: I
cut at the quietest frame near each boundary, which kept words intact, and it
still scored 16.3% against 15.1% for the same clips transcribed individually. The
cuts were fine; the lost context was the cost. The library's own single pass over
the whole file got 11.5%. I kept chunking because flat memory and resumability
are worth something, but I now report what it costs instead of assuming it is
free.

Writing the WER code myself changed how I read the number. Normalisation choices
(`Mr.` vs `MISTER`, apostrophes, `&`) moved the score more than swapping models
did, and the bootstrap interval made me stop treating a 1.6-point gap as a
result.

## Limitations and next steps

- Sample size: 405 reference words total. A proper evaluation needs a few
  thousand words, and per-accent slices (FLEURS or Common Voice with accent
  metadata) rather than one combined "hard" set.
- No speaker diarisation, so a meeting transcript does not say who spoke.
- No punctuation or casing model beyond what Whisper emits.
- `initial_prompt` hotwords, denoising, and VAD on/off are implemented in the
  library but not measured here.
- Streaming is not implemented; this is file-in, files-out.

## Repo layout

```
stt/chunking.py        decode + frame energy + chunk plan
stt/pipeline.py        model loading, per-chunk transcription, cache, merge, writers
stt/wer.py             normalisation, alignment, corpus WER
stt/cli.py             command line entry point
scripts/               sample builders, condition generator, evaluation, sweeps
tests/                 WER and chunking tests (10 tests)
samples/               audio + references + manifests (see samples/README.md)
results/               transcripts and evaluation output from the runs in RUNLOG.md
```

## Data

- LibriSpeech dev-clean (10 utterances): CC BY 4.0, openslr.org/12.
- AMI meeting corpus (10 excerpts): CC BY 4.0, ami.meetingdata.com.
- `jfk.flac`: the 11-second public-domain Kennedy excerpt used by the Whisper
  repo's own tests.

Audio is committed here so the numbers are reproducible; the derived noisy and
telephone copies are regenerated by `scripts/make_conditions.py` and are not
committed.
