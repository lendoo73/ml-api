from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from semantic_segmentation.controllers.semantic_segmentation_rest_controller import get_service
from semantic_segmentation.models.dtos.semantic_segmentation_dto import SemanticSegmentationDto
from semantic_segmentation.repositories.yolo_semantic_segmentation_model_repository import (
    YoloSemanticSegmentationModelRepository,
)


class StubSemanticSegmentationService:
    async def predict_image(self, source, output):
        return [{
            "width": 2,
            "height": 2,
            "class_map": [[0, 1], [1, 0]],
            "class_names": {"0": "road", "1": "sidewalk"},
        }]

    async def predict_url(self, source, output):
        return await self.predict_image(None, output)

    def predict_frame_bytes(self, frame):
        return [SemanticSegmentationDto(
            width=1,
            height=1,
            class_map=[[0]],
            class_names={0: "road"},
        )]


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_semantic_segmentation_model_selectors_and_routes_are_registered(client):
    paths = client.app.openapi()["paths"]
    assert "/api/semantic_segmentation/predict" in paths
    assert "/api/semantic_segmentation/predict/video" in paths
    assert "/api/semantic_segmentation/predict/video/progress/{job_id}" in paths
    model_parameter = next(
        parameter
        for parameter in paths["/api/semantic_segmentation/predict"]["post"]["parameters"]
        if parameter["name"] == "model"
    )
    assert model_parameter["schema"]["enum"] == [
        "yolo26n-sem",
        "yolo26s-sem",
        "yolo26m-sem",
        "yolo26l-sem",
        "yolo26x-sem",
        "yolo26n-sem-ade20k",
        "yolo26s-sem-ade20k",
        "yolo26m-sem-ade20k",
        "yolo26l-sem-ade20k",
        "yolo26x-sem-ade20k",
    ]
    response = client.post(
        "/api/semantic_segmentation/predict?model=not-a-model",
        files={"source": ("frame.png", b"not-used", "image/png")},
    )
    assert response.status_code == 422


def test_semantic_segmentation_image_upload_returns_dense_class_map(client):
    app.dependency_overrides[get_service] = lambda: StubSemanticSegmentationService()
    try:
        response = client.post(
            "/api/semantic_segmentation/predict?model=yolo26n-sem",
            files={"source": ("frame.png", b"not-used", "image/png")},
        )
    finally:
        app.dependency_overrides.pop(get_service, None)

    assert response.status_code == 200, response.text
    assert response.json() == [{
        "width": 2,
        "height": 2,
        "class_map": [[0, 1], [1, 0]],
        "class_names": {"0": "road", "1": "sidewalk"},
    }]


def test_semantic_segmentation_image_url_returns_dense_class_map(client):
    app.dependency_overrides[get_service] = lambda: StubSemanticSegmentationService()
    try:
        response = client.get(
            "/api/semantic_segmentation/predict",
            params={"source": "https://example.test/frame.png", "model": "yolo26s-sem-ade20k"},
        )
    finally:
        app.dependency_overrides.pop(get_service, None)

    assert response.status_code == 200, response.text
    assert response.json()[0]["class_map"] == [[0, 1], [1, 0]]


def test_semantic_segmentation_webcam_returns_dense_class_map(client, monkeypatch):
    from semantic_segmentation.controllers import semantic_segmentation_rest_controller

    monkeypatch.setattr(
        semantic_segmentation_rest_controller,
        "_cached_service",
        lambda model: StubSemanticSegmentationService(),
    )
    with client.websocket_connect(
        "/api/semantic_segmentation/predict/webcam?model=yolo26n-sem-ade20k"
    ) as websocket:
        websocket.send_bytes(b"frame")
        payload = websocket.receive_json()

    assert payload[0]["class_map"] == [[0]]
    assert payload[0]["width"] == 1


def test_semantic_segmentation_video_upload_and_url_return_job_ids(client, monkeypatch):
    from unittest.mock import AsyncMock

    from semantic_segmentation.controllers import semantic_segmentation_rest_controller

    monkeypatch.setattr(
        semantic_segmentation_rest_controller,
        "save_uploadfile_to_temp",
        AsyncMock(return_value="temporary-video.mp4"),
    )
    monkeypatch.setattr(
        semantic_segmentation_rest_controller.video_job_manager,
        "submit_path",
        lambda path, function: "upload-job",
    )
    monkeypatch.setattr(
        semantic_segmentation_rest_controller.video_job_manager,
        "submit",
        lambda function: "url-job",
    )
    app.dependency_overrides[get_service] = lambda: StubSemanticSegmentationService()
    try:
        upload_response = client.post(
            "/api/semantic_segmentation/predict/video?model=yolo26n-sem",
            files={"source": ("clip.mp4", b"video-bytes", "video/mp4")},
        )
        url_response = client.get(
            "/api/semantic_segmentation/predict/video",
            params={
                "source": "https://example.test/clip.mp4",
                "model": "yolo26x-sem-ade20k",
            },
        )
    finally:
        app.dependency_overrides.pop(get_service, None)

    assert upload_response.status_code == 200, upload_response.text
    assert upload_response.json() == {"job_id": "upload-job"}
    assert url_response.status_code == 200, url_response.text
    assert url_response.json() == {"job_id": "url-job"}


def test_semantic_class_map_keeps_single_pixel_dimensions():
    result = SimpleNamespace(
        semantic_mask=SimpleNamespace(data=np.array([[[3]]])),
        names={3: "building"},
    )

    prediction = YoloSemanticSegmentationModelRepository._semantic_result(result)

    assert prediction.width == 1
    assert prediction.height == 1
    assert prediction.class_map == [[3]]
    assert prediction.class_names == {3: "building"}
