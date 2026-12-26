from dataclasses import dataclass

import numpy as np
import soxr


def fit_frames(audio: np.ndarray, frames: int) -> np.ndarray:
    """Trim or zero-pad (N, 2) audio to exactly `frames`."""
    if len(audio) >= frames:
        return audio[:frames]
    return np.pad(audio, ((0, frames - len(audio)), (0, 0)))


@dataclass(frozen=True)
class Stem:
    """Separated float32 (N, 2) audio at the model's sample rate."""

    audio: np.ndarray
    sample_rate: int

    def at(self, sample_rate: int, frames: int) -> np.ndarray:
        audio = self.audio
        if self.sample_rate != sample_rate:
            audio = soxr.resample(audio, self.sample_rate, sample_rate, quality="VHQ")
        return fit_frames(audio, frames)


class StemSeparator:
    def __init__(self, device: str = "cuda") -> None:
        import demucs.api

        self._separator = demucs.api.Separator(model="htdemucs", device=device)

    def use_short_segments(self) -> None:
        """Slower, but needs less VRAM."""
        self._separator.update_parameter(segment=4)

    def separate(self, audio: np.ndarray, sample_rate: int) -> tuple[Stem, Stem]:
        """Returns (vocals, drums)."""
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(audio.T))
        _, stems = self._separator.separate_tensor(tensor, sample_rate)
        model_rate = int(self._separator.samplerate)
        # Demucs returns views into one tensor of all four stems, so copy out the two that are needed.
        vocals, drums = (
            np.array(stems[name].detach().cpu().numpy().T, dtype=np.float32, order="C") for name in ("vocals", "drums")
        )
        return Stem(vocals, model_rate), Stem(drums, model_rate)
