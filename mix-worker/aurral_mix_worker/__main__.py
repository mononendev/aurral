import logging
import os
import shutil
import sys
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from . import features
from .api import AurralApi, AurralUnavailable, Job
from .audio import MAX_FRAMES, Probe, decode, probe
from .encode import EXTENSIONS, encode_stem
from .gpu import Gpu, VramUnavailable
from .key import detect_key
from .separate import Stem

log = logging.getLogger("aurral_mix_worker")
WORK_DIR = Path("/tmp/mixjob")
FINISHERS = 2
# A full disk or a broken model fails every track. Without this, one run would use up every track's attempts.
MAX_FAILURES_IN_A_ROW = 10


@dataclass(frozen=True)
class Separated:
    job: Job
    info: Probe
    audio: np.ndarray
    vocals: Stem
    drums: Stem
    beats: np.ndarray
    downbeats: np.ndarray


@dataclass
class RunResult:
    outcome: str = "failed"
    uploaded: int = 0
    failed: int = 0
    source_changed: int = 0


class Run:
    """The GPU handles one track while threads finish the ones before it on the CPU."""

    def __init__(self, api: AurralApi, gpu: Gpu, codec: str, batch: int, stop_at: float, result: RunResult) -> None:
        self._api = api
        self._gpu = gpu
        self._codec = codec
        self._analyzer_version = f"1.1.0-{codec}"
        self._batch = batch
        self._stop_at = stop_at
        self._result = result
        self._finishing: deque[tuple[Job, int, Future[bool]]] = deque()
        self._failures_in_a_row = 0

    def run(self) -> None:
        with ThreadPoolExecutor(FINISHERS) as pool:
            for job in self._jobs():
                try:
                    self._start(job, pool)
                except (AurralUnavailable, VramUnavailable):
                    raise
                except Exception as error:
                    self._record_failure(job, error)
            self._settle_all()

    def _jobs(self) -> Iterator[Job]:
        seen: set[Job] = set()
        while True:
            fresh = [job for job in self._api.jobs(self._analyzer_version, self._batch) if job not in seen]
            if not fresh and self._finishing:
                # One of these can come back: Aurral lists a file again when it changed during its analysis.
                self._settle_all()
                continue
            if not fresh:
                log.info("No jobs left")
                self._result.outcome = "completed"
                return
            for job in fresh:
                if time.monotonic() >= self._stop_at:
                    self._result.outcome = "deadline"
                    return
                seen.add(job)
                yield job

    def _start(self, job: Job, pool: ThreadPoolExecutor) -> None:
        info, audio = self._load(job)
        self._make_room(len(audio))
        separated = Separated(job, info, audio, *self._gpu.analyze(audio, info.sample_rate))
        self._finishing.append((job, len(audio), pool.submit(self._finish, separated)))

    def _load(self, job: Job) -> tuple[Probe, np.ndarray]:
        folder = WORK_DIR / str(job.media_file_id)
        folder.mkdir(parents=True, exist_ok=True)
        src = folder / f"src{Path(job.path).suffix or f'.{job.format}'}"
        try:
            self._api.download(job.source_url, src)
            info = probe(src)
            return info, decode(src, info.sample_rate)
        finally:
            src.unlink(missing_ok=True)

    def _make_room(self, frames: int) -> None:
        """Caps the audio held in memory, because one album can be nothing but long tracks."""
        while self._finishing and (
            len(self._finishing) > FINISHERS or frames + sum(held for _, held, _ in self._finishing) > MAX_FRAMES
        ):
            self._settle_oldest()

    def _settle_all(self) -> None:
        while self._finishing:
            self._settle_oldest()

    def _settle_oldest(self) -> None:
        job, _, future = self._finishing.popleft()
        try:
            uploaded = future.result()
        except AurralUnavailable:
            raise
        except Exception as error:
            self._record_failure(job, error)
            return
        self._failures_in_a_row = 0
        if uploaded:
            log.info("Uploaded %s", job.media_file_id)
            self._result.uploaded += 1
        else:
            log.info("Source changed for %s", job.media_file_id)
            self._result.source_changed += 1

    def _record_failure(self, job: Job, error: Exception) -> None:
        log.error("Job %s failed", job.media_file_id, exc_info=error)
        self._result.failed += 1
        self._failures_in_a_row += 1
        self._api.fail(job.media_file_id, self._analyzer_version, f"{type(error).__name__}: {error}")
        if self._failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
            raise RuntimeError(f"{MAX_FAILURES_IN_A_ROW} tracks failed in a row")

    def _finish(self, separated: Separated) -> bool:
        job, info, audio = separated.job, separated.info, separated.audio
        rate, frames = info.sample_rate, len(audio)
        vocals = separated.vocals.at(rate, frames)
        drums = separated.drums.at(rate, frames)
        beat_times = features.regularize_beats(separated.beats)
        analysis = features.build_analysis(
            analyzer_version=self._analyzer_version,
            source={
                "path": job.path, "size": job.size, "mtimeMs": job.mtime_ms,
                "lossless": info.lossless, "codec": info.codec,
            },
            sample_rate=rate,
            frames=frames,
            beats=[round(float(t), 4) for t in beat_times],
            downbeats=features.snap_downbeats(beat_times.round(4), separated.downbeats),
            key=detect_key(audio, drums, rate),
            curve=features.curves(audio, vocals, drums, rate),
        )
        folder = WORK_DIR / str(job.media_file_id)
        ext = EXTENSIONS[self._codec]
        vocals_path, drums_path = folder / f"vocals.{ext}", folder / f"drums.{ext}"
        try:
            encode_stem(vocals, rate, self._codec, vocals_path)
            encode_stem(drums, rate, self._codec, drums_path)
            return self._api.upload(job.media_file_id, analysis, self._codec, vocals_path, drums_path)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


def run_jobs(api: AurralApi, codec: str, batch: int, stop_at: float, result: RunResult) -> int:
    import torch

    if not torch.cuda.is_available():
        log.error("CUDA unavailable")
        return 1
    free, total = torch.cuda.mem_get_info()
    log.info("VRAM free %.1f GiB of %.1f GiB", free / 2**30, total / 2**30)
    try:
        Run(api, Gpu(), codec, batch, stop_at, result).run()
    except VramUnavailable:
        log.error("The GPU stayed full, stopping the run")
        result.outcome = "vram_unavailable"
    except Exception:
        result.outcome = "failed"
        raise
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = time.monotonic()
    base_url = os.environ["AURRAL_URL"].rstrip("/")
    api_key = os.environ["AURRAL_API_KEY"]
    codec = os.environ.get("MIX_STEM_CODEC", "aac")
    if codec not in EXTENSIONS:
        log.error("MIX_STEM_CODEC must be aac or flac, got %s", codec)
        return 1
    batch = int(os.environ.get("MIX_BATCH_SIZE", "20"))
    # 0 runs until no file is left.
    deadline = float(os.environ.get("MIX_WORKER_DEADLINE_SECONDS", "16200"))
    stop_at = started + deadline if deadline > 0 else float("inf")

    api = AurralApi(base_url, api_key)
    # Aurral exports the run history as metrics. A report it can't take must not stop the run.
    run_id = None
    try:
        run_id = api.start_run()
    except httpx.HTTPError:
        log.exception("Couldn't report the run start to Aurral")
    result = RunResult()
    try:
        return run_jobs(api, codec, batch, stop_at, result)
    finally:
        if run_id is not None:
            try:
                api.finish_run(run_id, result.outcome, result.uploaded, result.failed, result.source_changed)
            except (httpx.HTTPError, AurralUnavailable):
                log.exception("Couldn't report the run result to Aurral")
        api.close()
        shutil.rmtree(WORK_DIR, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
