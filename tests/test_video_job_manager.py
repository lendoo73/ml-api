import asyncio
import json

from services.video_job_manager import VideoJobManager


async def _next_payload(manager, job_id):
    line = await anext(manager.stream(job_id))
    return json.loads(line.removeprefix("data: "))


def test_h3_queue_reports_positions_and_runs_in_submission_order():
    async def scenario():
        manager = VideoJobManager()
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        second_started = asyncio.Event()
        release_second = asyncio.Event()

        async def first(_progress):
            first_started.set()
            await release_first.wait()
            return "first"

        async def second(_progress):
            second_started.set()
            await release_second.wait()
            return "second"

        first_id = manager.submit(first, queue_group="minimax-h3")
        await first_started.wait()
        second_id = manager.submit(second, queue_group="minimax-h3")

        first_payload = await _next_payload(manager, first_id)
        second_payload = await _next_payload(manager, second_id)
        assert first_payload["status"] == "running"
        assert first_payload["queue_position"] == 1
        assert second_payload["status"] == "queued"
        assert second_payload["queue_position"] == 2
        assert not second_started.is_set()

        release_first.set()
        await second_started.wait()
        first_payload = await _next_payload(manager, first_id)
        second_payload = await _next_payload(manager, second_id)
        assert first_payload["status"] == "completed"
        assert second_payload["status"] == "running"
        assert second_payload["queue_position"] == 1
        release_second.set()

    asyncio.run(scenario())
