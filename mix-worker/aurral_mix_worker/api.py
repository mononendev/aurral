import functools
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

log = logging.getLogger("aurral_mix_worker")

OUTAGE_LIMIT_SECONDS = 30 * 60
FIRST_RETRY_SECONDS = 2
MAX_RETRY_SECONDS = 60


class AurralUnavailable(Exception):
    pass


def ride_out_outage(call):
    """Aurral restarts on every deploy and can stall for minutes while it imports, so a run has to wait for it."""

    @functools.wraps(call)
    def retrying(*args, **kwargs):
        give_up_at = time.monotonic() + OUTAGE_LIMIT_SECONDS
        delay = FIRST_RETRY_SECONDS
        while True:
            try:
                return call(*args, **kwargs)
            except httpx.TransportError as error:
                cause = error
            except httpx.HTTPStatusError as error:
                if error.response.status_code not in (502, 503, 504):
                    raise
                cause = error
            if time.monotonic() + delay > give_up_at:
                raise AurralUnavailable(f"Aurral did not answer {call.__name__}: {cause}") from cause
            log.warning("Aurral did not answer %s (%s). Next try in %d s", call.__name__, cause, delay)
            time.sleep(delay)
            delay = min(delay * 2, MAX_RETRY_SECONDS)

    return retrying


@dataclass(frozen=True)
class Job:
    media_file_id: int
    path: str
    size: int
    mtime_ms: int | None
    format: str
    source_url: str


class AurralApi:
    def __init__(self, base_url: str, api_key: str) -> None:
        self._client = httpx.Client(
            base_url=base_url, headers={"X-Api-Key": api_key}, timeout=httpx.Timeout(600, connect=30)
        )

    def close(self) -> None:
        self._client.close()

    @ride_out_outage
    def jobs(self, analyzer_version: str, limit: int) -> list[Job]:
        response = self._client.get(
            "/api/mix/worker/jobs", params={"analyzerVersion": analyzer_version, "limit": limit}
        )
        response.raise_for_status()
        return [
            Job(
                media_file_id=j["mediaFileId"], path=j["path"], size=j["size"],
                mtime_ms=j["mtimeMs"], format=j["format"], source_url=j["sourceUrl"],
            )
            for j in response.json()["jobs"]
        ]

    @ride_out_outage
    def download(self, source_url: str, dest: Path) -> bool:
        """Returns False when the file went away."""
        with self._client.stream("GET", source_url) as response:
            if response.status_code == 404:
                return False
            response.raise_for_status()
            with dest.open("wb") as out:
                for chunk in response.iter_bytes(1 << 20):
                    out.write(chunk)
        return True

    @ride_out_outage
    def upload(
        self, media_file_id: int, analysis: dict, codec: str, vocals: Path, drums: Path
    ) -> bool:
        """Returns False when the file changed or went away while it was analyzed."""
        with vocals.open("rb") as v, drums.open("rb") as d:
            response = self._client.put(
                f"/api/mix/worker/assets/{media_file_id}",
                data={"analysis": json.dumps(analysis), "codec": codec},
                files={"vocals": (vocals.name, v), "drums": (drums.name, d)},
            )
        if response.status_code in (404, 409):
            return False
        response.raise_for_status()
        return True

    @ride_out_outage
    def start_run(self) -> int:
        response = self._client.post("/api/mix/worker/runs")
        response.raise_for_status()
        return int(response.json()["runId"])

    @ride_out_outage
    def finish_run(self, run_id: int, outcome: str, uploaded: int, failed: int, source_changed: int) -> None:
        response = self._client.put(
            f"/api/mix/worker/runs/{run_id}",
            json={"outcome": outcome, "uploaded": uploaded, "failed": failed, "sourceChanged": source_changed},
        )
        response.raise_for_status()

    @ride_out_outage
    def fail(self, media_file_id: int, analyzer_version: str, error: str) -> None:
        response = self._client.post(
            f"/api/mix/worker/failures/{media_file_id}",
            json={"analyzerVersion": analyzer_version, "error": error[:2000]},
        )
        if response.status_code != 404:
            response.raise_for_status()
