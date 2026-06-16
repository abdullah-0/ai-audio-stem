import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

from apps.separation.schemas import JobStatus, JobStatusEnum


class JobManager:
    """In-memory job store with thread safety. Lives for the process lifetime (POC)."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobStatus] = {}
        self._lock = threading.Lock()

    def create(self, original_filename: str) -> str:
        job_id = str(uuid.uuid4())
        status = JobStatus(
            id=job_id,
            status=JobStatusEnum.PENDING,
            original_filename=original_filename,
        )
        with self._lock:
            self._jobs[job_id] = status
        return job_id

    def get(self, job_id: str) -> JobStatus | None:
        with self._lock:
            return self._jobs.get(job_id)

    def count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def remove(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def evict_terminal_older_than(self, cutoff_epoch: float) -> list[str]:
        """Drop completed/failed jobs created before the cutoff. Returns the removed ids.

        Only terminal jobs are evicted, so a long-running separation is never pruned out
        from under itself while it is still writing stems.
        """
        terminal = {JobStatusEnum.COMPLETED, JobStatusEnum.FAILED}
        with self._lock:
            stale = [
                jid
                for jid, job in self._jobs.items()
                if job.status in terminal and job.created_at < cutoff_epoch
            ]
            for jid in stale:
                del self._jobs[jid]
        return stale

    def update(self, job_id: str, **fields) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            for key, value in fields.items():
                if hasattr(job, key):
                    setattr(job, key, value)
            return job

    def mark_processing(self, job_id: str, step: str = "Starting") -> None:
        self.update(job_id, status=JobStatusEnum.PROCESSING, current_step=step, progress=1.0)

    def update_progress(self, job_id: str, progress: float, step: str = "") -> None:
        fields = {"progress": max(0.0, min(100.0, progress))}
        if step:
            fields["current_step"] = step
        self.update(job_id, **fields)

    def mark_completed(self, job_id: str, stems: dict[str, str]) -> None:
        self.update(
            job_id,
            status=JobStatusEnum.COMPLETED,
            progress=100.0,
            current_step="Done",
            stems=stems,
        )

    def mark_failed(self, job_id: str, error: str) -> None:
        self.update(job_id, status=JobStatusEnum.FAILED, current_step="Failed", error=error)


class ModelState:
    """Process-lifetime readiness of the separation model.

    The model is pre-warmed on startup (download + load). The upload page polls this so it
    can gate uploads until the weights are present and the model is in memory. Thread-safe:
    the pre-warm runs in a daemon thread while HTTP handlers read the snapshot.
    """

    def __init__(self) -> None:
        self.ready: bool = False
        self.status: str = "Starting up…"
        self.error: str | None = None
        self.device: str | None = None
        self._lock = threading.Lock()

    def update(self, **fields) -> None:
        with self._lock:
            for key, value in fields.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "ready": self.ready,
                "status": self.status,
                "error": self.error,
                "device": self.device,
            }


# Process-lifetime singletons: one in-memory store, one worker so the heavy pipeline
# (GPU/CPU + memory) runs strictly one job at a time, and one model-readiness flag.
job_manager = JobManager()
executor = ThreadPoolExecutor(max_workers=1)
model_state = ModelState()
