from semantic_segmentation.repositories.yolo_semantic_segmentation_model_repository import (
    SemanticSegmentationModel,
    YoloSemanticSegmentationModelRepository,
)
from services.base_vision_service import BaseVisionService


class SemanticSegmentationService(BaseVisionService):
    def __init__(self, model: SemanticSegmentationModel = "yolo26x-sem"):
        super().__init__(YoloSemanticSegmentationModelRepository(model))
