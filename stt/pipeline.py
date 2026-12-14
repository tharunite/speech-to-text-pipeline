"""Chunked local transcription with word-level timings.

One decode, one chunk plan, one model call per chunk. Chunk results are cached
on disk so a crash or a Ctrl-C on a long file does not throw away the work
already done.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import chunking
from .chunking import ChunkPlan

DEFAULT_MODEL = "base.en"


def load_model(name: str = DEFAULT_MODEL, compute_type: str = "int8",
               cpu_threads: int | None = None, download_root: str | None = None):
    from faster_whisper import WhisperModel

    return WhisperModel(
        name,
        device="cpu",
        compute_type=compute_type,
        cpu_threads=cpu_threads or (os.cpu_count() or 1),
        download_root=download_root,
    )


@dataclass
class ChunkResult:
    index: int
    start: float
    end: float
    cut_abs: float | None
    text: str
    segments: list[dict]
    words: list[dict]
    transcribe_sec: float = 0.0
    cached: bool = False

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "start": self.start,
            "end": self.end,
            "cut_abs": self.cut_abs,
            "text": self.text,
            "segments": self.segments,
            "words": self.words,
            "transcribe_sec": round(self.transcribe_sec, 3),
        }


def _audio_digest(audio: np.ndarray) -> str:
    """Content hash of the decoded samples, so two files with the same name but
    different audio (a clean clip and its noisy copy) never share cache entries."""
    return hashlib.sha1(np.ascontiguousarray(audio, dtype=np.float32).tobytes()).hexdigest()[:12]


def _cache_path(cache_dir: str, audio_path: str, digest: str, model: str,
                chunk: chunking.Chunk, beam_size: int, language: str) -> str:
    stem = f"{os.path.splitext(os.path.basename(audio_path))[0]}-{digest}"
    key = f"{model}_b{beam_size}_{language}_c{chunk.index}_{chunk.start:.3f}_{chunk.end:.3f}"
    tag = hashlib.sha1(key.encode()).hexdigest()[:8]
    return os.path.join(cache_dir, stem, f"{key}_{tag}.json")


def _run_chunk(model, audio: np.ndarray, chunk: chunking.Chunk, beam_size: int,
               language: str) -> ChunkResult:
    t0 = time.time()
    segments_iter, _info = model.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        temperature=0.0,
    )
    segments: list[dict] = []
    words: list[dict] = []
    for seg in segments_iter:
        seg_words = []
        for w in (seg.words or []):
            item = {
                "word": w.word,
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "probability": round(float(w.probability), 3),
            }
            words.append(item)
            seg_words.append(item)
        segments.append({
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "text": seg.text.strip(),
            "no_speech_prob": round(float(seg.no_speech_prob), 3),
            "words": seg_words,
        })
    return ChunkResult(
        index=chunk.index,
        start=chunk.start,
        end=chunk.end,
        cut_abs=chunk.cut_abs,
        text=" ".join(s["text"] for s in segments).strip(),
        segments=segments,
        words=words,
        transcribe_sec=time.time() - t0,
    )


def _merge(results: list[ChunkResult], overlap: float) -> tuple[list[dict], list[dict]]:
    """Offset chunk-local timings and give every word to exactly one chunk.

    Each chunk owns the middle of its span: the first and last `overlap / 2`
    seconds are only there as context, and a word that starts in that margin is
    taken from the neighbouring chunk, where it sits further from the edge of
    the audio the model actually saw. That keeps boundary words from being
    mangled twice or dropped.
    """
    words: list[dict] = []
    segments: list[dict] = []
    last_index = results[-1].index if results else -1
    for cr in results:
        own_start = cr.start + (overlap / 2 if cr.index > 0 else 0.0)
        own_end = cr.end - (overlap / 2 if cr.index < last_index else 0.0)
        for w in cr.words:
            abs_start = w["start"] + cr.start
            abs_end = w["end"] + cr.start
            if abs_start < own_start - 1e-6 or abs_start >= own_end + 1e-6:
                continue
            words.append({
                "word": w["word"].strip(),
                "start": round(abs_start, 3),
                "end": round(abs_end, 3),
                "probability": w["probability"],
            })
        for s in cr.segments:
            s0 = s["start"] + cr.start
            s1 = s["end"] + cr.start
            mid = (s0 + s1) / 2
            if mid < own_start or mid >= own_end:
                continue
            segments.append({
                "start": round(max(s0, own_start), 3),
                "end": round(s1, 3),
                "text": s["text"],
            })

    words.sort(key=lambda w: w["start"])
    segments.sort(key=lambda s: s["start"])
    for i, s in enumerate(segments):
        s["id"] = i
    return words, segments


def _fmt_ts(seconds: float, sep: str = ",") -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def write_srt(segments: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for i, s in enumerate(segments, 1):
            fh.write(f"{i}\n{_fmt_ts(s['start'])} --> {_fmt_ts(s['end'])}\n{s['text']}\n\n")


def write_vtt(segments: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("WEBVTT\n\n")
        for s in segments:
            fh.write(f"{_fmt_ts(s['start'], '.')} --> {_fmt_ts(s['end'], '.')}\n{s['text']}\n\n")


def write_words_csv(words: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("word,start,end,probability\n")
        for w in words:
            text = w["word"].replace('"', '""')
            fh.write(f'"{text}",{w["start"]},{w["end"]},{w["probability"]}\n')


def transcribe_file(audio_path: str, model, *, outdir: str, model_name: str = DEFAULT_MODEL,
                    chunk_target: float = 30.0, overlap: float = 0.5,
                    use_chunking: bool = True, beam_size: int = 5, language: str = "en",
                    cache_dir: str | None = None,
                    log: Callable[[str], None] = print) -> dict:
    t_start = time.time()
    audio = chunking.load_audio(audio_path)
    decode_sec = time.time() - t_start
    duration = len(audio) / chunking.SAMPLE_RATE
    digest = _audio_digest(audio)

    if use_chunking:
        plan = chunking.plan_chunks(audio, chunking.SAMPLE_RATE,
                                    target_sec=chunk_target, overlap_sec=overlap)
    else:
        plan = ChunkPlan(duration=duration, sample_rate=chunking.SAMPLE_RATE,
                         target_sec=duration, overlap_sec=0.0)
        plan.chunks = [chunking.Chunk(0, 0.0, duration, None, None, "no-chunk")]

    log(f"{os.path.basename(audio_path)}: {duration:.1f}s audio, "
        f"{len(plan.chunks)} chunk(s), model={model_name}")

    results: list[ChunkResult] = []
    t_transcribe = 0.0
    for chunk in plan.chunks:
        cpath = None
        if cache_dir:
            cpath = _cache_path(cache_dir, audio_path, digest, model_name, chunk, beam_size, language)
        if cpath and os.path.exists(cpath):
            with open(cpath, encoding="utf-8") as fh:
                data = json.load(fh)
            cr = ChunkResult(**{k: data[k] for k in
                                ("index", "start", "end", "cut_abs", "text", "segments", "words")})
            cr.cached = True
            cr.transcribe_sec = data.get("transcribe_sec", 0.0)
        else:
            clip = chunking.slice_audio(audio, chunk.start, chunk.end)
            cr = _run_chunk(model, clip, chunk, beam_size, language)
            t_transcribe += cr.transcribe_sec
            if cpath:
                os.makedirs(os.path.dirname(cpath), exist_ok=True)
                with open(cpath, "w", encoding="utf-8") as fh:
                    json.dump(cr.as_dict(), fh)
        results.append(cr)
        log(f"  chunk {chunk.index}: {chunk.start:6.1f}-{chunk.end:6.1f}s "
            f"({cr.transcribe_sec:5.1f}s{' cached' if cr.cached else ''}) -> {cr.text[:70]}")

    words, segments = _merge(results, plan.overlap_sec)
    elapsed = time.time() - t_start

    os.makedirs(outdir, exist_ok=True)
    text = "\n".join(s["text"] for s in segments)
    with open(os.path.join(outdir, "transcript.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    write_srt(segments, os.path.join(outdir, "segments.srt"))
    write_vtt(segments, os.path.join(outdir, "segments.vtt"))
    write_words_csv(words, os.path.join(outdir, "words.csv"))

    doc = {
        "audio": os.path.abspath(audio_path),
        "audio_digest": digest,
        "model": model_name,
        "compute_type": "int8",
        "language": language,
        "beam_size": beam_size,
        "duration_sec": round(duration, 3),
        "text": text,
        "segments": segments,
        "words": words,
        "chunking": plan.as_dict(),
        "timing": {
            "decode_sec": round(decode_sec, 3),
            "transcribe_sec": round(t_transcribe, 3),
            "wall_sec": round(elapsed, 3),
            "realtime_factor": round(elapsed / duration, 3) if duration else None,
        },
    }
    with open(os.path.join(outdir, "transcript.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    log(f"  wrote {outdir}/transcript.txt, transcript.json, segments.srt, segments.vtt, words.csv "
        f"({len(words)} words, {elapsed:.1f}s wall, RTF {doc['timing']['realtime_factor']})")
    return doc
