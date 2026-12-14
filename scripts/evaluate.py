"""Measure word error rate on the sample sets and write a results table.

    python3 scripts/evaluate.py --model base.en
    python3 scripts/evaluate.py --model base.en --sets clean-read,meeting --conditions clean,noise10db,telephone
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stt import pipeline, wer

ROOT = Path(__file__).resolve().parents[1]

SETS = {
    "clean-read": "samples/manifest.json",
    "meeting": "samples/manifest_ami.json",
}

CONDITION_DIRS = {
    "noise10db": "samples/conditions/noise10db",
    "telephone": "samples/conditions/telephone",
}


def audio_for(row: dict, condition: str) -> Path:
    if condition == "clean":
        return ROOT / row["file"]
    return ROOT / CONDITION_DIRS[condition] / (Path(row["file"]).stem + ".wav")


def bootstrap_ci(pairs: list[tuple[str, str]], n: int = 1000, seed: int = 0) -> list[float]:
    """Resample the files with replacement to see how much the WER moves.

    With ten short clips a couple of words of difference is not a real gap, and
    this interval says so instead of letting the number look precise.
    """
    rng = random.Random(seed)
    values = []
    for _ in range(n):
        sample = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        values.append(wer.corpus_wer(sample).wer)
    values.sort()
    return [round(values[int(0.025 * n)], 4), round(values[int(0.975 * n) - 1], 4)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=pipeline.DEFAULT_MODEL)
    ap.add_argument("--sets", default="clean-read,meeting")
    ap.add_argument("--conditions", default="clean")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--cache-dir", default=".cache/chunks")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="file-level bootstrap resamples for a 95%% interval on WER")
    args = ap.parse_args()

    outdir = Path(args.outdir or f"results/eval-{args.model}")
    outdir.mkdir(parents=True, exist_ok=True)
    model = pipeline.load_model(args.model)

    rows = []
    for set_name in args.sets.split(","):
        manifest = json.loads((ROOT / SETS[set_name]).read_text())
        for condition in args.conditions.split(","):
            pairs, per_file, rtf = [], [], []
            for row in manifest:
                path = audio_for(row, condition)
                t0 = time.time()
                doc = pipeline.transcribe_file(
                    str(path), model,
                    outdir=str(outdir / "transcripts" / set_name / condition / Path(row["file"]).stem),
                    model_name=args.model, beam_size=args.beam_size,
                    cache_dir=str(ROOT / args.cache_dir), log=lambda *_: None,
                )
                elapsed = time.time() - t0
                hyp = doc["text"]
                a = wer.wer(row["text"], hyp, keep_errors=8)
                pairs.append((row["text"], hyp))
                rtf.append(doc["duration_sec"] and elapsed / doc["duration_sec"])
                per_file.append({
                    "id": row["id"],
                    "wer": round(a.wer, 4),
                    "ref_words": a.ref_len,
                    "errors": a.errors,
                    "hypothesis": hyp,
                    "reference": row["text"],
                })
            total = wer.corpus_wer(pairs)
            ci = bootstrap_ci(pairs, args.bootstrap) if args.bootstrap else None
            rows.append({
                "set": set_name,
                "condition": condition,
                "files": len(manifest),
                "ref_words": total.ref_len,
                "wer": round(total.wer, 4),
                "substitutions": total.substitutions,
                "deletions": total.deletions,
                "insertions": total.insertions,
                "mean_rtf": round(sum(rtf) / len(rtf), 3),
                "wer_ci95": ci,
                "per_file": per_file,
            })
            ci_txt = f" 95% CI [{ci[0]:.2%}, {ci[1]:.2%}]" if ci else ""
            print(f"{args.model:9s} {set_name:11s} {condition:10s} WER {total.wer:6.2%} "
                  f"({total.substitutions}S {total.deletions}D {total.insertions}I over "
                  f"{total.ref_len} words){ci_txt}")

    summary = {"model": args.model, "beam_size": args.beam_size,
               "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows": rows}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = ["| set | condition | files | ref words | WER | S | D | I | mean RTF |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['set']} | {r['condition']} | {r['files']} | {r['ref_words']} | "
                     f"{r['wer']:.2%} | {r['substitutions']} | {r['deletions']} | {r['insertions']} | {r['mean_rtf']} |")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
