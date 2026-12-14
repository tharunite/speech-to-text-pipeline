"""Sweep chunk target lengths on the long file and report WER, chunk count and RTF."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stt import pipeline, wer

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "samples/audio/long-mixed.wav"
REF = (ROOT / "samples/refs/long-mixed.txt").read_text()


def main() -> int:
    model_name = sys.argv[1] if len(sys.argv) > 1 else "base.en"
    targets = [float(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["15", "30", "60"])]
    model = pipeline.load_model(model_name)
    rows = []
    for target in targets:
        t0 = time.time()
        doc = pipeline.transcribe_file(
            str(AUDIO), model,
            outdir=str(ROOT / f"results/long-{model_name}-chunk{int(target)}"),
            model_name=model_name, chunk_target=target,
            cache_dir=str(ROOT / ".cache/chunks"), log=lambda *_: None,
        )
        a = wer.wer(REF, doc["text"])
        rows.append({"target_sec": target, "chunks": doc["chunking"]["num_chunks"],
                     "wer": round(a.wer, 4), "wall_sec": doc["timing"]["wall_sec"],
                     "realtime_factor": doc["timing"]["realtime_factor"]})
        print(f"target {target:5.0f}s -> {doc['chunking']['num_chunks']:3d} chunks, "
              f"WER {a.wer:6.2%}, {time.time() - t0:5.1f}s")
    (ROOT / f"results/chunk_sweep-{model_name}.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
