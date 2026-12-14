"""Build one long test file with a known transcript by concatenating the
sample clips with short silences between them.

The reference is the same clips' references joined in order, so word error rate
on the long file is comparable with the per-clip numbers.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stt import chunking

ROOT = Path(__file__).resolve().parents[1]
GAP_SEC = 0.7
PASSES = 2


def main() -> None:
    items = []
    for manifest in ("samples/manifest.json", "samples/manifest_ami.json"):
        for row in json.loads((ROOT / manifest).read_text()):
            items.append(row)

    audio_parts, refs, offsets = [], [], []
    sr = chunking.SAMPLE_RATE
    gap = [0.0] * int(GAP_SEC * sr)
    pos = 0
    for _ in range(PASSES):
        for row in items:
            clip = chunking.load_audio(str(ROOT / row["file"]), sr)
            offsets.append({"id": row["id"], "start": round(pos / sr, 3),
                            "end": round((pos + len(clip)) / sr, 3)})
            audio_parts.append(clip)
            pos += len(clip)
            audio_parts.append(gap)
            pos += len(gap)
            refs.append(row["text"])

    import numpy as np
    audio = np.concatenate(audio_parts)
    out = ROOT / "samples/audio/long-mixed.wav"
    with wave.open(str(out), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())

    (ROOT / "samples/refs/long-mixed.txt").write_text(" ".join(refs) + "\n")
    (ROOT / "samples/long_mixed_offsets.json").write_text(json.dumps(offsets, indent=2))
    print(f"wrote {out} ({len(audio) / sr:.1f}s, {len(refs)} clips, {len(refs)} reference segments)")


if __name__ == "__main__":
    main()
