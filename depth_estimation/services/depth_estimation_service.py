from depth_estimation.repositories.yolo_depth_estimation_model_repository import (
    YoloDepthEstimationModelRepository,
)
from services.base_vision_service import BaseVisionService
from utils.video import download_video_to_temp


class DepthEstimationService(BaseVisionService):
    def __init__(self):
        super().__init__(YoloDepthEstimationModelRepository())

    async def download_video_for_depth_maps(self, source_url):
        return await run_in_threadpool(download_video_to_temp, source_url)

    async def stream_video_depth_maps(self, video_path):
        frames = iter(self.model_repository.predict_video_depth_maps(video_path))
        try:
            while True:
                frame = await run_in_threadpool(next, frames, None)
                if frame is None:
                    return
                yield frame
        finally:
            await run_in_threadpool(frames.close)
from fastapi.concurrency import run_in_threadpool
