from instance_segmentation.repositories.pothole_instance_segmentation_repository import (
    PotholeInstanceSegmentationRepository,
)
from instance_segmentation.services.instance_segmentation_service import InstanceSegmentationService
from instance_segmentation.repositories.yolo_instance_segmentation_model_repository import InstanceSegmentationModel
from services.tracking_service import TrackingService


class PotholeInstanceSegmentationService(InstanceSegmentationService):
    def __init__(self, model: InstanceSegmentationModel = "pothole"):
        if model != "pothole":
            raise ValueError(f"Unsupported model for PotholeInstanceSegmentationService: {model}")
        super().__init__()
        self.model_repository = PotholeInstanceSegmentationRepository(model=model)
        self.tracking_service = TrackingService(self.model_repository)

    def predict_frame(self, frame, output="json", plot_options=None, conf=0.5, **options):
        if output == "image":
            result = self.model_repository._predict_result(frame, conf, **options)
            import cv2
            import numpy as np
            annotated = result.plot(pil=True, **(plot_options or {}))
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(annotated), cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("Could not encode annotated image")
            return encoded.tobytes()
        return self.model_repository.predict(frame, conf, **options)

    async def predict_image(self, source, output="json", plot_options=None, conf=0.5, **options):
        from fastapi.concurrency import run_in_threadpool
        from utils.casting import decode_upload_file_to_ndarray
        image = await decode_upload_file_to_ndarray(source)
        return await run_in_threadpool(self.predict_frame, image, output, plot_options, conf, **options)

    async def predict_url(self, source_url, output="json", plot_options=None, conf=0.5, **options):
        from fastapi.concurrency import run_in_threadpool
        from utils.image import download_image_to_ndarray
        image = await run_in_threadpool(download_image_to_ndarray, source_url)
        return await run_in_threadpool(self.predict_frame, image, output, plot_options, conf, **options)
