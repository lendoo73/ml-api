import asyncio
import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from fastapi.encoders import jsonable_encoder


@dataclass
class VideoJob:
    job_id: str
    status: str = "pending"
    progress: int = 0
    queue_group: str | None = None
    queue_position: int | None = None
    result: Any = None
    error: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


WorkerFactory = Callable[[Callable[[int, int | None], None]], Awaitable[Any]]
ResultSerializer = Callable[[str, Any], Any]


class VideoJobManager:
    def __init__(self):
        self._jobs: dict[str, VideoJob] = {}
        self._result_serializers: dict[str, ResultSerializer] = {}
        self._lock = threading.Lock()
        self._queue_condition = asyncio.Condition()
        self._queues: dict[str, list[str]] = {}

    def submit(
        self,
        worker_factory: WorkerFactory,
        result_serializer: ResultSerializer | None = None,
        queue_group: str | None = None,
    ) -> str:
        job_id = str(uuid.uuid4())
        with self._lock:
            job = VideoJob(
                job_id=job_id,
                status="queued" if queue_group else "pending",
                queue_group=queue_group,
            )
            self._jobs[job_id] = job
            if result_serializer:
                self._result_serializers[job_id] = result_serializer
            if queue_group:
                queue = self._queues.setdefault(queue_group, [])
                queue.append(job_id)
                self._refresh_queue_positions(queue_group)
        asyncio.create_task(self._run(job_id, worker_factory))
        return job_id

    def submit_path(
        self,
        video_path: str,
        processor: Callable[..., Awaitable[Any]],
        result_serializer: ResultSerializer | None = None,
        queue_group: str | None = None,
    ) -> str:
        async def worker(progress_callback):
            try:
                return await processor(video_path, progress_callback)
            finally:
                try:
                    os.remove(video_path)
                except OSError:
                    pass

        return self.submit(worker, result_serializer, queue_group)

    async def _run(self, job_id: str, worker_factory: WorkerFactory):
        job = self.get(job_id)
        if job is None:
            return
        try:
            if job.queue_group:
                await self._wait_for_queue_turn(job_id, job.queue_group)
            else:
                self._update(job_id, status="running")
            result = await worker_factory(
                lambda current, total=None: self.update_progress(job_id, current, total)
            )
            self._update(job_id, status="completed", progress=100, result=result)
        except Exception as error:
            self._update(job_id, status="failed", error=str(error))
        finally:
            if job.queue_group:
                await self._leave_queue(job_id, job.queue_group)

    async def _wait_for_queue_turn(self, job_id: str, queue_group: str):
        async with self._queue_condition:
            while True:
                with self._lock:
                    queue = self._queues.get(queue_group, [])
                    if queue and queue[0] == job_id:
                        self._jobs[job_id].status = "running"
                        self._refresh_queue_positions(queue_group)
                        return
                await self._queue_condition.wait()

    async def _leave_queue(self, job_id: str, queue_group: str):
        async with self._queue_condition:
            with self._lock:
                queue = self._queues.get(queue_group, [])
                if job_id in queue:
                    queue.remove(job_id)
                job = self._jobs.get(job_id)
                if job is not None:
                    job.queue_position = None
                self._refresh_queue_positions(queue_group)
            self._queue_condition.notify_all()

    def _refresh_queue_positions(self, queue_group: str):
        for position, queued_job_id in enumerate(self._queues.get(queue_group, []), start=1):
            job = self._jobs.get(queued_job_id)
            if job is not None:
                job.queue_position = position

    def update_progress(self, job_id: str, current: int, total: int | None = None):
        progress = min(99, round(current * 100 / total)) if total else 0
        self._update(job_id, progress=progress)

    def get(self, job_id: str) -> VideoJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            return VideoJob(**job.__dict__)

    async def stream(self, job_id: str):
        while True:
            job = self.get(job_id)
            if job is None:
                return
            payload = {
                "job_id": job.job_id,
                "status": job.status,
                "progress": job.progress,
            }
            if job.queue_group:
                payload["queue_position"] = job.queue_position
            if job.status == "completed":
                serializer = self._result_serializers.get(job_id)
                result = serializer(job.job_id, job.result) if serializer else job.result
                payload["result"] = jsonable_encoder(result)
            if job.status == "failed":
                payload["error"] = job.error
            yield f"data: {json.dumps(payload)}\n\n"
            if job.status in {"completed", "failed"}:
                return
            await asyncio.sleep(0.25)

    def _update(self, job_id: str, **changes):
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            for key, value in changes.items():
                setattr(job, key, value)
            job.updated_at = datetime.now(timezone.utc).isoformat()


video_job_manager = VideoJobManager()
