import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Aurral only lists files up to this length, from its own duration data. Demucs needs about 5 GB of memory for one
# hour of audio, so a file with a wrong duration must not get past the decoder.
MAX_SECONDS = 15 * 60 + 1
# 15 minutes at 96 kHz.
MAX_FRAMES = MAX_SECONDS * 96_000
LOSSLESS_CODECS = {"flac", "alac", "wavpack", "ape", "tta"}


class TrackTooLong(Exception):
    pass


@dataclass(frozen=True)
class Probe:
    sample_rate: int
    codec: str
    duration: float | None = None

    @property
    def lossless(self) -> bool:
        return self.codec in LOSSLESS_CODECS or self.codec.startswith("pcm_")

    @property
    def max_frames(self) -> int:
        """The most frames `decode` returns for this file."""
        return min(MAX_SECONDS * self.sample_rate, MAX_FRAMES)

    @property
    def expected_frames(self) -> int:
        if self.duration is None:
            return self.max_frames
        return min(int(self.duration * self.sample_rate), self.max_frames)


def probe(path: Path) -> Probe:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_streams", "-show_format", "-select_streams", "a:0",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True,
    ).stdout
    found = json.loads(out)
    streams = found.get("streams") or []
    if not streams:
        raise RuntimeError("No audio stream")
    stream = streams[0]
    duration = found.get("format", {}).get("duration")
    return Probe(
        sample_rate=int(stream["sample_rate"]), codec=str(stream["codec_name"]),
        duration=None if duration is None else float(duration),
    )


def decode(path: Path, info: Probe) -> np.ndarray:
    """Decode the first audio stream to float32 stereo, shape (N, 2)."""
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "2",
            "-t", str(info.max_frames / info.sample_rate + 1), "-f", "f32le", "-ar", str(info.sample_rate), "pipe:1",
        ],
        check=True, capture_output=True,
    ).stdout
    samples = np.frombuffer(raw, dtype="<f4")
    if samples.size < 2:
        raise RuntimeError("Decoded no audio")
    frames = samples.size // 2
    if frames > info.max_frames:
        raise TrackTooLong(f"Longer than {info.max_frames / info.sample_rate:.0f} s at {info.sample_rate} Hz")
    return samples[: frames * 2].reshape(-1, 2)
