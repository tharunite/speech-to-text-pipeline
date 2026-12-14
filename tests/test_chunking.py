import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stt import chunking


def _tone_with_gaps(seconds=75.0, sr=16000):
    """Speech-like bursts separated by short silences, one every 4 s."""
    t = np.arange(int(seconds * sr)) / sr
    audio = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    for start in np.arange(0, seconds, 4.0):
        audio[int(start * sr):int((start + 0.08) * sr)] = 0.0
    return audio, sr


def test_short_audio_is_single_chunk():
    audio = np.zeros(16000 * 5, dtype=np.float32)
    plan = chunking.plan_chunks(audio, 16000, target_sec=30)
    assert len(plan.chunks) == 1
    assert plan.chunks[0].start == 0.0


def test_long_audio_is_split_and_covers_everything():
    audio, sr = _tone_with_gaps(75.0)
    plan = chunking.plan_chunks(audio, sr, target_sec=30.0, overlap_sec=0.5)
    assert len(plan.chunks) >= 3
    assert plan.chunks[0].start == 0.0
    assert abs(plan.chunks[-1].end - 75.0) < 1e-6
    # no gaps between consecutive chunks
    for a, b in zip(plan.chunks, plan.chunks[1:]):
        assert b.start <= a.end
    # every chunk is bounded
    for c in plan.chunks:
        assert c.end - c.start <= 30.0 + 1.5


def test_cuts_land_on_silence():
    audio, sr = _tone_with_gaps(75.0)
    plan = chunking.plan_chunks(audio, sr, target_sec=30.0)
    frame = int(chunking.FRAME_SEC * sr)
    speech_rms = float(np.sqrt(np.mean(audio ** 2)))
    for c in plan.chunks[1:]:
        cut = c.cut_abs
        assert cut is not None
        i = int(round(cut * sr))
        window = audio[i:i + frame]  # the frame the cut was chosen from
        cut_rms = float(np.sqrt(np.mean(window ** 2)))
        assert cut_rms < 0.1 * speech_rms, (cut, cut_rms, speech_rms)
