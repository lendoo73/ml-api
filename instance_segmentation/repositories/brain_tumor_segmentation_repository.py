from pathlib import Path

from instance_segmentation.models.entities.brain_tumor_segmentation import BrainTumorSegmentation
from instance_segmentation.repositories.yolo_segmentation_model_repository import (
    SegmentationModel,
    YoloSegmentationModelRepository,
)


class BrainTumorSegmentationRepository(YoloSegmentationModelRepository):
    def __init__(self, model: SegmentationModel = "brain-tumor"):
        super().__init__(model=model)

    @staticmethod
    def _segmentations_from_result(result) -> list[BrainTumorSegmentation]:
        if result.masks is None:
            return []
        return [
            BrainTumorSegmentation(
                class_id=int(class_id),
                class_name=result.names[int(class_id)],
                confidence=float(confidence),
                polygon=polygon.tolist(),
            )
            for polygon, class_id, confidence in zip(
                result.masks.xy, result.boxes.cls, result.boxes.conf
            )
        ]
