from pathlib import Path

from instance_segmentation.models.entities.brain_tumor_instance_segmentation import (
    BrainTumorInstanceSegmentation,
)
from instance_segmentation.repositories.yolo_instance_segmentation_model_repository import (
    InstanceSegmentationModel,
    YoloInstanceSegmentationModelRepository,
)


class BrainTumorInstanceSegmentationRepository(YoloInstanceSegmentationModelRepository):
    def __init__(self, model: InstanceSegmentationModel = "brain-tumor"):
        super().__init__(model=model)

    @staticmethod
    def _instance_segmentations_from_result(result) -> list[BrainTumorInstanceSegmentation]:
        if result.masks is None:
            return []
        return [
            BrainTumorInstanceSegmentation(
                class_id=int(class_id),
                class_name=result.names[int(class_id)],
                confidence=float(confidence),
                polygon=polygon.tolist(),
            )
            for polygon, class_id, confidence in zip(
                result.masks.xy, result.boxes.cls, result.boxes.conf
            )
        ]
