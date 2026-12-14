"""Create degraded copies of the samples so failure modes can be measured
instead of asserted: white noise at a fixed SNR, and a telephone band limit.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stt import chunking

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples/conditions"
SR = chunking.SAMPLE_RATE


def speech_rms(audio: np.ndarray) -> float:
    """RMS over the loud half of the frames, i.e. roughly the speech level."""
    db = chunking.frame_db(audio, SR)
    threshold = np.percentile(db, 50)
    frame = int(chunking.FRAME_SEC * SR)
    hop = int(chunking.HOP_SEC * SR)
    idx = np.arange(frame)[None, :] + hop * np.arange(db.size)[:, None]
    active = idx[db >= threshold]
    samples = audio[active]
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def add_noise(audio: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(audio.size).astype(np.float32)
    noise *= speech_rms(audio) / (np.sqrt(np.mean(noise.astype(np.float64) ** 2)) * 10 ** (snr_db / 20))
    return audio + noise


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def telephone(src: Path, dst: Path) -> None:
    """300-3400 Hz band limit plus an 8 kHz round trip, like a phone call."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src),
        "-af", "highpass=f=300,lowpass=f=3400,aresample=8000,aresample=16000",
        "-ac", "1", "-ar", str(SR), str(dst),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    manifests = []
    for name in ("samples/manifest.json", "samples/manifest_ami.json"):
        manifests.extend(json.loads((ROOT / name).read_text()))
    made = {"noise10db": [], "telephone": []}
    for row in manifests:
        src = ROOT / row["file"]
        audio = chunking.load_audio(str(src))
        noisy = OUT / "noise10db" / f"{Path(row['file']).stem}.wav"
        write_wav(noisy, add_noise(audio, 10.0, seed=hash(row["id"]) % 10000))
        made["noise10db"].append(str(noisy.relative_to(ROOT)))
        tel = OUT / "telephone" / f"{Path(row['file']).stem}.wav"
        telephone(src, tel)
        made["telephone"].append(str(tel.relative_to(ROOT)))
    (OUT / "conditions.json").write_text(json.dumps(made, indent=2))
    print(f"wrote {len(made['noise10db'])} noisy and {len(made['telephone'])} telephone files under {OUT}")


if __name__ == "__main__":
    main()
