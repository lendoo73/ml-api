from instance_segmentation.repositories.yolo_instance_segmentation_model_repository import (
    InstanceSegmentationModel,
    YoloInstanceSegmentationModelRepository,
)


class PotholeInstanceSegmentationRepository(YoloInstanceSegmentationModelRepository):
    def __init__(self, model: InstanceSegmentationModel = "pothole"):
        super().__init__(model=model)

    def predict(self, source, conf=0.5, **options):
        return self._instance_segmentations_from_result(self._predict_result(source, conf, **options))

    def _predict_result(self, source, conf=0.5, **options):
        return self.model.predict(source=source, conf=conf, verbose=False, **options)[0]
