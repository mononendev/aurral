import logging
import time

import numpy as np

from .beats import BeatTracker
from .separate import Stem, StemSeparator

log = logging.getLogger("aurral_mix_worker")

# llama-server, Jellyfin and Immich share the card and can fill it for a while.
WAIT_LIMIT_SECONDS = 2 * 60 * 60
WAIT_STEP_SECONDS = 60


class VramUnavailable(Exception):
    pass


def is_full_card(error: RuntimeError) -> bool:
    """A full card also fails inside CUBLAS, cuDNN and cuFFT, which raise a plain RuntimeError."""
    text = str(error)
    return "out of memory" in text or "ALLOC_FAILED" in text


class Gpu:
    """The two GPU models. Every call waits while other programs fill the card."""

    def __init__(self, stop_at: float) -> None:
        self._stop_at = stop_at
        self._short_segments = False
        self._separator = self._with_vram(lambda: StemSeparator("cuda"))
        self._tracker = self._with_vram(lambda: BeatTracker("cuda"))

    def analyze(self, audio: np.ndarray, sample_rate: int) -> tuple[Stem, Stem, np.ndarray, np.ndarray]:
        """Returns (vocals, drums, beat times, downbeat times) for float32 (N, 2) audio."""
        vocals, drums = self._with_vram(lambda: self._separator.separate(audio, sample_rate), self._shorten_segments)
        beats, downbeats = self._with_vram(lambda: self._tracker.track(audio, sample_rate))
        return vocals, drums, beats, downbeats

    def _shorten_segments(self) -> bool:
        """Lowers the VRAM need. Returns False when that already happened."""
        if self._short_segments:
            return False
        self._separator.use_short_segments()
        self._short_segments = True
        return True

    def _with_vram(self, call, need_less=lambda: False):
        import torch

        give_up_at = min(time.monotonic() + WAIT_LIMIT_SECONDS, self._stop_at)
        while True:
            try:
                return call()
            except RuntimeError as error:
                if not is_full_card(error):
                    raise
                log.warning("The GPU has no room: %s", str(error).splitlines()[0])
            # Outside the handler: until it ends, the traceback keeps the failed call's tensors alive.
            torch.cuda.empty_cache()
            if need_less():
                continue
            if time.monotonic() + WAIT_STEP_SECONDS > give_up_at:
                raise VramUnavailable
            time.sleep(WAIT_STEP_SECONDS)
