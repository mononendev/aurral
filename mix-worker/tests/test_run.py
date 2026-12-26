import subprocess
import sys
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from aurral_mix_worker import __main__ as worker
from aurral_mix_worker import api as api_module
from aurral_mix_worker import audio, gpu
from aurral_mix_worker.api import AurralApi, AurralUnavailable, Job
from aurral_mix_worker.separate import Stem


def job(media_file_id: int, size: int = 1) -> Job:
    return Job(media_file_id, f"/music/{media_file_id}.flac", size, 7, "flac", f"/source/{media_file_id}")


class FakeAurral:
    """Lists every job that has no upload yet, newest first, the way Aurral does."""

    def __init__(self, jobs: list[Job], page: int = 20) -> None:
        self.pending = list(jobs)
        self.page = page
        self.uploaded: list[int] = []
        self.failures: list[int] = []
        self.changed: dict[int, Job] = {}
        self.moved: set[int] = set()

    def jobs(self, analyzer_version, limit):
        return self.pending[: min(limit, self.page)]

    def download(self, source_url, dest):
        media_file_id = int(source_url.rsplit("/", 1)[1])
        if media_file_id in self.moved:
            return False
        dest.write_text(str(media_file_id))
        return True

    def upload(self, media_file_id, analysis, codec, vocals, drums):
        if media_file_id in self.changed:
            newer = self.changed.pop(media_file_id)
            self.pending = [newer if j.media_file_id == media_file_id else j for j in self.pending]
            return False
        self.uploaded.append(media_file_id)
        self.pending = [j for j in self.pending if j.media_file_id != media_file_id]
        return True

    def fail(self, media_file_id, analyzer_version, error):
        self.failures.append(media_file_id)
        listed = next(j for j in self.pending if j.media_file_id == media_file_id)
        self.pending = [j for j in self.pending if j is not listed] + [listed]


class FakeGpu:
    def analyze(self, samples, sample_rate):
        stem = Stem(np.zeros_like(samples), sample_rate)
        return stem, stem, np.arange(0, 2, 0.5), np.array([0.0])


@pytest.fixture
def run(tmp_path, monkeypatch):
    broken: set[int] = set()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(worker, "WORK_DIR", work)
    monkeypatch.setattr(worker, "MAX_FAILURES_IN_A_ROW", 10)
    monkeypatch.setattr(worker, "probe", lambda path: audio.Probe(8000, "flac"))
    monkeypatch.setattr(worker, "detect_key", lambda *args: None)
    monkeypatch.setattr(worker, "encode_stem", lambda samples, rate, codec, out: out.write_bytes(b"x"))

    def decode(path, info):
        if int(path.read_text()) in broken:
            raise RuntimeError("Decoded no audio")
        return np.zeros((16000, 2), dtype=np.float32)

    monkeypatch.setattr(worker, "decode", decode)

    def start(api, stop_at=float("inf")):
        result = worker.RunResult()
        try:
            worker.Run(api, FakeGpu(), "aac", 20, stop_at, result).run()
        finally:
            assert not list(work.iterdir())
        return result

    start.broken = broken
    return start


def test_a_run_goes_through_every_page(run):
    aurral = FakeAurral([job(i) for i in range(1, 76)])
    result = run(aurral)
    assert sorted(aurral.uploaded) == list(range(1, 76))
    assert (result.outcome, result.uploaded, result.failed) == ("completed", 75, 0)


def test_failed_tracks_do_not_hide_the_rest(run):
    run.broken.update(range(1, 60, 2))
    aurral = FakeAurral([job(i) for i in range(1, 76)])
    result = run(aurral)
    assert (result.outcome, result.uploaded, result.failed) == ("completed", 45, 30)


def test_a_track_that_changed_midway_is_analyzed_again(run):
    aurral = FakeAurral([job(1), job(2)])
    aurral.changed[1] = job(1, size=2)
    result = run(aurral)
    assert sorted(aurral.uploaded) == [1, 2]
    assert result.source_changed == 1


def test_an_album_that_moves_midway_does_not_end_the_run(run):
    aurral = FakeAurral([job(i) for i in range(1, 76)])
    aurral.moved.update(range(5, 17))
    result = run(aurral)
    assert (result.outcome, result.uploaded, result.failed, result.source_changed) == ("completed", 63, 0, 12)


def test_tracks_that_are_too_long_do_not_end_the_run(run, monkeypatch):
    def refuse(path, info):
        raise audio.TrackTooLong("Longer than 450 s at 192000 Hz")

    monkeypatch.setattr(worker, "decode", refuse)
    result = run(FakeAurral([job(i) for i in range(1, 16)]))
    assert (result.outcome, result.failed) == ("completed", 15)


def test_long_tracks_wait_until_the_ones_before_them_are_done(run, monkeypatch):
    aurral = FakeAurral([job(i) for i in range(1, 6)])
    at_decode: list[int] = []
    decode = worker.decode
    monkeypatch.setattr(worker, "probe", lambda path: audio.Probe(48_000, "flac", 14 * 60))
    monkeypatch.setattr(worker, "decode", lambda path, info: at_decode.append(len(aurral.uploaded)) or decode(path, info))
    monkeypatch.setattr(worker, "MAX_FRAMES_IN_MEMORY", 14 * 60 * 48_000)
    run(aurral)
    assert at_decode == [0, 1, 2, 3, 4]


def test_a_run_stops_when_everything_fails(run):
    run.broken.update(range(1, 76))
    aurral = FakeAurral([job(i) for i in range(1, 76)])
    with pytest.raises(worker.EverythingFails):
        run(aurral)
    assert len(aurral.failures) == worker.MAX_FAILURES_IN_A_ROW


def test_a_run_stops_at_its_deadline(run):
    aurral = FakeAurral([job(1)])
    assert run(aurral, stop_at=0).outcome == "deadline"
    assert aurral.uploaded == []


def connected(monkeypatch, answers):
    """An AurralApi whose requests get `answers` in turn. The clock moves only when the worker sleeps."""
    clock = [0.0]
    monkeypatch.setattr(api_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(api_module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    seen: list[bytes] = []

    def handle(request):
        seen.append(request.read())
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, json={"jobs": []})

    client = AurralApi("http://aurral", "key")
    client._client = httpx.Client(base_url="http://aurral", transport=httpx.MockTransport(handle))
    return client, seen


def test_an_upload_survives_a_restart(monkeypatch, tmp_path):
    client, bodies = connected(
        monkeypatch, iter([httpx.ReadError("reset"), httpx.ConnectError("refused"), 503, 204])
    )
    vocals, drums = tmp_path / "vocals.m4a", tmp_path / "drums.m4a"
    vocals.write_bytes(b"VOCALS")
    drums.write_bytes(b"DRUMS")
    assert client.upload(1, {}, "aac", vocals, drums) is True
    assert len(bodies) == 4
    assert b"VOCALS" in bodies[-1] and b"DRUMS" in bodies[-1]


def test_an_outage_that_lasts_ends_the_run(monkeypatch):
    client, _ = connected(monkeypatch, iter(lambda: httpx.ConnectError("refused"), None))
    with pytest.raises(AurralUnavailable):
        client.jobs("1.1.0-aac", 20)


def test_a_deleted_track_is_not_an_error(monkeypatch, tmp_path):
    stem = tmp_path / "stem.m4a"
    stem.write_bytes(b"x")
    client, _ = connected(monkeypatch, iter([404, 404]))
    client.fail(1, "1.1.0-aac", "x")
    assert client.upload(1, {}, "aac", stem, stem) is False


def test_a_rejected_request_is_not_retried(monkeypatch):
    client, bodies = connected(monkeypatch, iter([401]))
    with pytest.raises(httpx.HTTPStatusError):
        client.jobs("1.1.0-aac", 20)
    assert len(bodies) == 1


def test_decode_refuses_a_file_that_is_longer_than_its_library_entry(monkeypatch):
    monkeypatch.setattr(audio, "MAX_SECONDS", 1)
    decoded = np.zeros(2 * 8001, dtype="<f4").tobytes()
    monkeypatch.setattr(
        audio.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=decoded)
    )
    with pytest.raises(audio.TrackTooLong):
        audio.decode("x.flac", audio.Probe(8000, "flac"))


def test_the_worker_waits_for_room_on_a_full_card(monkeypatch):
    answers = iter([RuntimeError("CUDA error: out of memory")] * 200 + ["models"])
    clock = [0.0]
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))
    monkeypatch.setattr(gpu.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(gpu.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    def load():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    card = gpu.Gpu.__new__(gpu.Gpu)
    card._stop_at = float("inf")
    assert card._with_vram(load) == "models"
    assert clock[0] == 200 * gpu.WAIT_STEP_SECONDS

    card._stop_at = clock[0] + 90
    with pytest.raises(gpu.VramUnavailable):
        card._with_vram(lambda: (_ for _ in ()).throw(RuntimeError("CUDA error: out of memory")))


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("CUDA out of memory. Tried to allocate 20.00 MiB", True),
        ("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`", True),
        ("CUDA error: device-side assert triggered", False),
        ("Decoded no audio", False),
    ],
)
def test_a_full_card_is_told_apart_from_other_errors(message, expected):
    assert gpu.is_full_card(RuntimeError(message)) is expected
