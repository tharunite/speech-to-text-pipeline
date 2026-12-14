"""Command line entry point: python -m stt.cli AUDIO [AUDIO ...] --outdir DIR"""

from __future__ import annotations

import argparse
import os
import sys

from . import pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stt",
        description="Transcribe audio locally with faster-whisper and word-level timings.",
    )
    p.add_argument("audio", nargs="+", help="audio file(s); any format ffmpeg can decode")
    p.add_argument("--outdir", default="results/run", help="directory for transcripts")
    p.add_argument("--model", default=pipeline.DEFAULT_MODEL,
                   help="faster-whisper model name (default: base.en)")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--language", default="en")
    p.add_argument("--chunk-target", type=float, default=30.0,
                   help="target chunk length in seconds (default: 30)")
    p.add_argument("--overlap", type=float, default=0.5,
                   help="seconds of shared audio around each cut (default: 0.5)")
    p.add_argument("--no-chunk", action="store_true",
                   help="feed the whole file to the model in one call (baseline)")
    p.add_argument("--cache-dir", default=".cache/chunks",
                   help="reuse per-chunk results across runs (default: .cache/chunks)")
    p.add_argument("--cpu-threads", type=int, default=None)
    p.add_argument("--download-root", default=None,
                   help="where to keep model weights (default: HF cache)")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = (lambda *_: None) if args.quiet else (lambda msg: print(msg, flush=True))
    model = pipeline.load_model(args.model, cpu_threads=args.cpu_threads,
                                download_root=args.download_root)
    for audio_path in args.audio:
        if not os.path.exists(audio_path):
            print(f"missing input: {audio_path}", file=sys.stderr)
            return 2
        outdir = args.outdir
        if len(args.audio) > 1:
            outdir = os.path.join(args.outdir, os.path.splitext(os.path.basename(audio_path))[0])
        pipeline.transcribe_file(
            audio_path, model, outdir=outdir, model_name=args.model,
            chunk_target=args.chunk_target, overlap=args.overlap,
            use_chunking=not args.no_chunk, beam_size=args.beam_size,
            language=args.language, cache_dir=args.cache_dir, log=log,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
