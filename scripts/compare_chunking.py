"""Compare chunked transcription with a single whole-file pass on the long file.

Both runs use the same model and decoding settings, so the difference is only
how the audio is fed in.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stt import pipeline, wer

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "samples/audio/long-mixed.wav"
REF = (ROOT / "samples/refs/long-mixed.txt").read_text()


def main() -> int:
    model_name = sys.argv[1] if len(sys.argv) > 1 else "base.en"
    model = pipeline.load_model(model_name)
    out = {}
    for label, use_chunking in (("chunked", True), ("single-pass", False)):
        doc = pipeline.transcribe_file(
            str(AUDIO), model,
            outdir=str(ROOT / f"results/long-{model_name}-{label}"),
            model_name=model_name, use_chunking=use_chunking,
            cache_dir=str(ROOT / ".cache/chunks"), log=print,
        )
        a = wer.wer(REF, doc["text"], keep_errors=10)
        out[label] = {
            "wer": round(a.wer, 4),
            "ref_words": a.ref_len,
            "substitutions": a.substitutions,
            "deletions": a.deletions,
            "insertions": a.insertions,
            "duration_sec": doc["duration_sec"],
            "chunks": doc["chunking"]["num_chunks"],
            "wall_sec": doc["timing"]["wall_sec"],
            "realtime_factor": doc["timing"]["realtime_factor"],
            "first_errors": a.errors,
        }
        print(f"{label}: WER {a.wer:.2%} over {a.ref_len} words, "
              f"{doc['chunking']['num_chunks']} chunk(s), {doc['timing']['wall_sec']}s")

    (ROOT / f"results/long-{model_name}-compare.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
