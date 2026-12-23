from pathlib import Path

import pytest

from classification.repositories.yolo_classification_model_repository import (
    YoloClassificationModelRepository,
)
from depth_estimation.repositories.yolo_depth_estimation_model_repository import (
    YoloDepthEstimationModelRepository,
)
from instance_segmentation.repositories.yolo_instance_segmentation_model_repository import (
    YoloInstanceSegmentationModelRepository,
)
from object_detection.repositories.yolo_model_repository import YoloModelRepository
from oriented_bounding_box.repositories.yolo_oriented_bounding_box_model_repository import (
    YoloOrientedBoundingBoxModelRepository,
)
from pose_estimation.repositories.yolo_pose_model_repository import YoloPoseModelRepository
from utils import model_weights


@pytest.mark.parametrize(
    ("repository_class", "directory"),
    [
        (YoloModelRepository, "object-detection"),
        (YoloClassificationModelRepository, "classification"),
        (YoloDepthEstimationModelRepository, "depth-estimation"),
        (YoloInstanceSegmentationModelRepository, "instance_segmentation"),
        (YoloOrientedBoundingBoxModelRepository, "oriented-bounding-box"),
        (YoloPoseModelRepository, "pose-estimation"),
    ],
)
def test_model_path_overrides_use_weights_for_filenames(
    repository_class, directory, tmp_path, monkeypatch
):
    monkeypatch.setattr(model_weights, "MODEL_WEIGHTS_ROOT", tmp_path)
    repository = repository_class(model_path="official.pt")
    assert Path(repository._model_path) == tmp_path / directory / "official.pt"

    custom_path = tmp_path / "custom" / "model.pt"
    repository = repository_class(model_path=str(custom_path))
    assert Path(repository._model_path) == custom_path

    url = "https://example.com/model.pt"
    repository = repository_class(model_path=url)
    assert repository._model_path == url
