from fastapi.concurrency import run_in_threadpool

from semantic_segmentation.repositories.yolo_semantic_segmentation_model_repository import (
    SemanticSegmentationModel,
    YoloSemanticSegmentationModelRepository,
)
from services.base_vision_service import BaseVisionService
from utils.casting import decode_upload_file_to_ndarray
from utils.image import download_image_to_ndarray
from utils.video import download_video_to_temp


class SemanticSegmentationService(BaseVisionService):
    def __init__(self, model: SemanticSegmentationModel = "yolo26x-sem"):
        super().__init__(YoloSemanticSegmentationModelRepository(model))

    async def predict_class_map_from_file(self, source):
        image = await decode_upload_file_to_ndarray(source)
        return await run_in_threadpool(self.model_repository.predict_class_map, image)

    async def predict_class_map_from_url(self, source_url):
        image = await run_in_threadpool(download_image_to_ndarray, source_url)
        return await run_in_threadpool(self.model_repository.predict_class_map, image)

    async def predict_class_map_from_frame_bytes(self, frame_bytes):
        return await run_in_threadpool(
            self.model_repository.predict_class_map_bytes,
            frame_bytes,
        )

    async def download_video_for_class_map(self, source_url):
        return await run_in_threadpool(download_video_to_temp, source_url)

    async def stream_video_class_maps(self, video_path):
        frames = iter(self.model_repository.predict_video_class_maps(video_path))
        while True:
            frame = await run_in_threadpool(next, frames, None)
            if frame is None:
                return
            yield frame
