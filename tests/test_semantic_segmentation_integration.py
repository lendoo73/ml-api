import base64
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from semantic_segmentation.controllers.semantic_segmentation_rest_controller import get_service
from semantic_segmentation.models.dtos.semantic_segmentation_dto import SemanticSegmentationDto
from semantic_segmentation.models.entities.semantic_segmentation import SemanticSegmentation
from semantic_segmentation.repositories.yolo_semantic_segmentation_model_repository import (
    MODEL_WEIGHT_NAMES,
    YoloSemanticSegmentationModelRepository,
)
from utils import model_weights


class StubSemanticSegmentationService:
    class_map_prediction = SemanticSegmentation(
        width=2,
        height=2,
        class_map=[[0, 1], [1, 0]],
        class_names={0: "road", 1: "sidewalk"},
    )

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

    async def predict_class_map_from_file(self, source):
        return self.class_map_prediction, YoloSemanticSegmentationModelRepository._encode_class_map(
            self.class_map_prediction
        )

    async def predict_class_map_from_url(self, source_url):
        return await self.predict_class_map_from_file(None)

    async def predict_class_map_from_frame_bytes(self, frame):
        return await self.predict_class_map_from_file(None)

    async def download_video_for_class_map(self, source_url):
        return source_url

    async def stream_video_class_maps(self, video_path):
        yield {
            "frame_index": 0,
            "width": 2,
            "height": 2,
            "class_names": self.class_map_prediction.class_names,
            "class_ids": [0, 1],
            "progress": 50,
            "mask_png": YoloSemanticSegmentationModelRepository._encode_class_map(
                self.class_map_prediction
            ),
        }


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("model", MODEL_WEIGHT_NAMES)
def test_semantic_model_downloads_to_configured_weights_directory(model, tmp_path, monkeypatch):
    from ultralytics.utils import downloads
    from semantic_segmentation.repositories import yolo_semantic_segmentation_model_repository

    weights_root = tmp_path / "mounted-weights"
    working_directory = tmp_path / "working-directory"
    working_directory.mkdir()
    monkeypatch.chdir(working_directory)
    monkeypatch.setattr(model_weights, "MODEL_WEIGHTS_ROOT", weights_root)
    monkeypatch.setattr(
        downloads, "get_github_assets", lambda *args: ("test", list(MODEL_WEIGHT_NAMES.values()))
    )

    def fake_download(*, url, file, **kwargs):
        Path(file).write_bytes(b"checkpoint")

    monkeypatch.setattr(downloads, "safe_download", fake_download)
    monkeypatch.setattr(
        yolo_semantic_segmentation_model_repository, "YOLO", downloads.attempt_download_asset
    )

    repository = YoloSemanticSegmentationModelRepository(model)
    expected = weights_root / "semantic-segmentation" / MODEL_WEIGHT_NAMES[model]
    assert Path(repository.model) == expected
    assert expected.read_bytes() == b"checkpoint"
    assert not (working_directory / expected.name).exists()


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
    image_output = next(
        parameter
        for parameter in paths["/api/semantic_segmentation/predict"]["post"]["parameters"]
        if parameter["name"] == "output"
    )
    assert "class_map" in image_output["schema"]["enum"]
    video_output = next(
        parameter
        for parameter in paths["/api/semantic_segmentation/predict/video"]["post"]["parameters"]
        if parameter["name"] == "output"
    )
    assert video_output["schema"]["enum"] == ["json", "video", "class_map"]
    response = client.post(
        "/api/semantic_segmentation/predict?model=not-a-model",
        files={"source": ("frame.png", b"not-used", "image/png")},
    )
    assert response.status_code == 422


@pytest.mark.parametrize("method", ["get", "post"])
def test_semantic_image_openapi_documents_binary_outputs_and_class_map_headers(client, method):
    operation = client.app.openapi()["paths"]["/api/semantic_segmentation/predict"][method]
    success = operation["responses"]["200"]

    assert success["content"]["application/json"]["schema"]["type"] == "array"
    for media_type in ("image/png", "image/jpeg"):
        assert success["content"][media_type]["schema"] == {
            "type": "string",
            "format": "binary",
        }

    headers = success["headers"]
    assert headers["X-Semantic-Width"]["schema"]["type"] == "integer"
    assert headers["X-Semantic-Height"]["schema"]["type"] == "integer"
    assert headers["X-Semantic-Class-Names"]["schema"]["type"] == "string"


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


@pytest.mark.parametrize("method", ["post", "get"])
def test_semantic_class_map_image_returns_lossless_png_and_mapping_headers(client, method):
    app.dependency_overrides[get_service] = lambda: StubSemanticSegmentationService()
    try:
        if method == "post":
            response = client.post(
                "/api/semantic_segmentation/predict?output=class_map",
                files={"source": ("frame.png", b"not-used", "image/png")},
            )
        else:
            response = client.get(
                "/api/semantic_segmentation/predict",
                params={
                    "source": "https://example.test/frame.png",
                    "output": "class_map",
                },
            )
    finally:
        app.dependency_overrides.pop(get_service, None)

    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    class_names = json.loads(
        base64.b64decode(response.headers["X-Semantic-Class-Names"])
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert decoded.dtype == np.uint8
    assert decoded.tolist() == [[0, 1], [1, 0]]
    assert response.headers["X-Semantic-Width"] == "2"
    assert response.headers["X-Semantic-Height"] == "2"
    assert class_names == {"0": "road", "1": "sidewalk"}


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


def test_semantic_segmentation_webcam_streams_class_map_metadata_then_png(client, monkeypatch):
    from semantic_segmentation.controllers import semantic_segmentation_rest_controller

    monkeypatch.setattr(
        semantic_segmentation_rest_controller,
        "_cached_service",
        lambda model: StubSemanticSegmentationService(),
    )
    with client.websocket_connect(
        "/api/semantic_segmentation/predict/webcam?model=yolo26n-sem&output=class_map"
    ) as websocket:
        websocket.send_bytes(b"frame")
        metadata = websocket.receive_json()
        png_bytes = websocket.receive_bytes()

    decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert metadata == {
        "type": "class_map",
        "width": 2,
        "height": 2,
        "class_names": {"0": "road", "1": "sidewalk"},
    }
    assert decoded.tolist() == [[0, 1], [1, 0]]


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


def test_semantic_video_class_map_streams_lossless_frame_events(client, monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    from semantic_segmentation.controllers import semantic_segmentation_rest_controller

    upload_path = tmp_path / "upload.mp4"
    upload_path.write_bytes(b"video")
    url_path = tmp_path / "url.mp4"
    url_path.write_bytes(b"video")
    monkeypatch.setattr(
        semantic_segmentation_rest_controller,
        "save_uploadfile_to_temp",
        AsyncMock(return_value=str(upload_path)),
    )
    service = StubSemanticSegmentationService()
    monkeypatch.setattr(service, "download_video_for_class_map", AsyncMock(return_value=str(url_path)))
    app.dependency_overrides[get_service] = lambda: service
    try:
        upload_response = client.post(
            "/api/semantic_segmentation/predict/video?output=class_map",
            files={"source": ("clip.mp4", b"video", "video/mp4")},
        )
        url_response = client.get(
            "/api/semantic_segmentation/predict/video",
            params={
                "source": "https://example.test/clip.mp4",
                "output": "class_map",
            },
        )
    finally:
        app.dependency_overrides.pop(get_service, None)

    for response in (upload_response, url_response):
        events = [
            json.loads(block.removeprefix("data: ").strip())
            for block in response.text.strip().split("\n\n")
        ]
        assert response.headers["content-type"].startswith("text/event-stream")
        assert [event["type"] for event in events] == ["frame", "completed"]
        frame = events[0]
        assert frame["frame_index"] == 0
        assert (frame["width"], frame["height"]) == (2, 2)
        assert frame["class_names"] == {"0": "road", "1": "sidewalk"}
        png_bytes = base64.b64decode(frame["mask_png"])
        decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        assert decoded.tolist() == [[0, 1], [1, 0]]
        assert events[-1] == {"type": "completed", "progress": 100, "frame_count": 1}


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


def test_semantic_class_map_png_preserves_class_ids():
    prediction = SemanticSegmentation(
        width=2,
        height=2,
        class_map=[[0, 149], [255, 7]],
        class_names={0: "wall", 7: "tree", 149: "flag"},
    )

    encoded = YoloSemanticSegmentationModelRepository._encode_class_map(prediction)
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_UNCHANGED)

    assert decoded.dtype == np.uint8
    assert decoded.tolist() == prediction.class_map


def test_semantic_video_class_map_generator_streams_encoded_frame_metadata(monkeypatch):
    class FakeCapture:
        def __init__(self, _source):
            pass

        def get(self, _property):
            return 2

        def release(self):
            pass

    def fake_result(class_map):
        return SimpleNamespace(
            semantic_mask=SimpleNamespace(data=np.array([class_map])),
            names={0: "road", 149: "flag"},
        )

    class FakeModel:
        def predict(self, **_kwargs):
            return iter([
                fake_result([[0, 149], [255, 0]]),
                fake_result([[149, 149], [0, 255]]),
            ])

    monkeypatch.setattr(
        "semantic_segmentation.repositories.yolo_semantic_segmentation_model_repository.cv2.VideoCapture",
        FakeCapture,
    )
    repository = YoloSemanticSegmentationModelRepository()
    repository._model = FakeModel()

    frames = list(repository.predict_video_class_maps("test.mp4"))
    first_mask = cv2.imdecode(
        np.frombuffer(frames[0]["mask_png"], dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )

    assert len(frames) == 2
    assert frames[0]["frame_index"] == 0
    assert (frames[0]["width"], frames[0]["height"]) == (2, 2)
    assert frames[0]["class_names"] == {0: "road", 149: "flag"}
    assert frames[0]["class_ids"] == [0, 149, 255]
    assert frames[0]["progress"] == 50
    assert frames[1]["progress"] == 99
    assert first_mask.tolist() == [[0, 149], [255, 0]]


def test_semantic_class_map_png_rejects_ids_that_do_not_fit_one_byte():
    prediction = SemanticSegmentation(
        width=1,
        height=1,
        class_map=[[256]],
        class_names={256: "future class"},
    )

    with pytest.raises(ValueError, match="8-bit lossless PNG"):
        YoloSemanticSegmentationModelRepository._encode_class_map(prediction)
