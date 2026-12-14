"""Audio decoding and silence-aware chunk planning.

Everything here is plain numpy: the audio is decoded once to 16 kHz mono
float32 through ffmpeg, then cut on the quietest 20 ms frame near each target
boundary so words are not sliced in half.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16000
FRAME_SEC = 0.02
HOP_SEC = 0.01


@dataclass
class Chunk:
    index: int
    start: float
    end: float
    # The cut point that this chunk starts from. Words that begin before it
    # belong to the previous chunk, which already transcribed them.
    cut_abs: float | None = None
    quiet_db: float | None = None
    reason: str = "target"


@dataclass
class ChunkPlan:
    duration: float
    sample_rate: int
    target_sec: float
    overlap_sec: float
    chunks: list[Chunk] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "duration_sec": round(self.duration, 3),
            "sample_rate": self.sample_rate,
            "target_sec": self.target_sec,
            "overlap_sec": self.overlap_sec,
            "num_chunks": len(self.chunks),
            "chunks": [
                {
                    "index": c.index,
                    "start": round(c.start, 3),
                    "end": round(c.end, 3),
                    "cut_abs": None if c.cut_abs is None else round(c.cut_abs, 3),
                    "quiet_db": None if c.quiet_db is None else round(c.quiet_db, 2),
                    "reason": c.reason,
                }
                for c in self.chunks
            ],
        }


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH; install ffmpeg to decode audio")
    return exe


def load_audio(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any container/codec to mono float32 PCM at `sample_rate`."""
    cmd = [
        _ffmpeg(), "-nostdin", "-v", "error", "-i", path,
        "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {proc.stderr.decode()[:500]}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise RuntimeError(f"decoded no samples from {path}")
    return audio


def frame_db(audio: np.ndarray, sample_rate: int = SAMPLE_RATE,
             frame_sec: float = FRAME_SEC, hop_sec: float = HOP_SEC) -> np.ndarray:
    """Short-time RMS energy per frame, in dBFS."""
    frame = max(1, int(round(frame_sec * sample_rate)))
    hop = max(1, int(round(hop_sec * sample_rate)))
    if audio.size < frame:
        audio = np.pad(audio, (0, frame - audio.size))
    n = 1 + (audio.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = audio[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-12)


def plan_chunks(audio: np.ndarray, sample_rate: int = SAMPLE_RATE,
                target_sec: float = 30.0, search_sec: float = 8.0,
                overlap_sec: float = 0.5, min_chunk_sec: float = 3.0) -> ChunkPlan:
    """Cut the audio into <= ~target_sec pieces, each starting/ending on silence.

    For every boundary we look back over `search_sec` of audio and pick the
    quietest frame, so the cut lands in a pause instead of mid-word. Chunks
    overlap by `overlap_sec` on both sides of the cut; the merge step keeps the
    earlier chunk's words for the shared region, so nothing is transcribed
    twice.
    """
    duration = len(audio) / sample_rate
    plan = ChunkPlan(duration=duration, sample_rate=sample_rate,
                     target_sec=target_sec, overlap_sec=overlap_sec)
    if duration <= target_sec:
        plan.chunks = [Chunk(0, 0.0, duration, None, None, "single")]
        return plan

    db = frame_db(audio, sample_rate)
    hop_sec = HOP_SEC
    cuts: list[tuple[float, float, str]] = []
    pos = 0.0
    while duration - pos > target_sec + min_chunk_sec:
        lo = max(pos + min_chunk_sec, pos + target_sec - search_sec)
        hi = min(duration, pos + target_sec)
        i0 = int(lo / hop_sec)
        i1 = min(int(hi / hop_sec), db.size - 1)
        if i1 <= i0:
            cut, quiet, reason = hi, None, "no-window"
        else:
            window = db[i0:i1]
            k = int(np.argmin(window))
            cut = (i0 + k) * hop_sec
            quiet = float(window[k])
            reason = "silence" if quiet < float(np.median(db)) - 3.0 else "quietest-available"
        cuts.append((cut, quiet, reason))
        pos = cut

    prev = 0.0
    for i, (cut, quiet, reason) in enumerate(cuts):
        start = 0.0 if i == 0 else max(0.0, cuts[i - 1][0] - overlap_sec)
        end = min(duration, cut + overlap_sec)
        plan.chunks.append(Chunk(i, start, end,
                                 None if i == 0 else cuts[i - 1][0],
                                 quiet, reason))
        prev = cut
    plan.chunks.append(Chunk(len(cuts), max(0.0, prev - overlap_sec), duration,
                             prev, None, "tail"))
    return plan


def slice_audio(audio: np.ndarray, start: float, end: float,
                sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    i0 = max(0, int(round(start * sample_rate)))
    i1 = min(len(audio), int(round(end * sample_rate)))
    return audio[i0:i1]
