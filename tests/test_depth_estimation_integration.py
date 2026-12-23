import tempfile
import base64
import json
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from controllers.controller import api_router
from depth_estimation.controllers.depth_estimation_rest_controller import get_service
from depth_estimation.models.entities.depth_estimation import DepthEstimation
from depth_estimation.repositories.yolo_depth_estimation_model_repository import (
    MODEL_WEIGHT_NAME,
    YoloDepthEstimationModelRepository,
)
from main import app
from utils.model_weights import model_weights_dir


class StubDepthEstimationService:
    prediction = DepthEstimation(
        width=2,
        height=2,
        depth_map=[[1.0, 2.0], [3.0, 4.0]],
    )

    async def predict_image(self, source, output):
        return b"jpeg-bytes" if output == "image" else [self.prediction]

    async def predict_url(self, source_url, output):
        return await self.predict_image(None, output)

    def predict_frame_bytes(self, frame):
        return [self.prediction]

    async def predict_annotated_video(self, source):
        return self._temporary_video()

    async def predict_video_url(self, source_url, output="json"):
        return self._temporary_video()

    async def predict_video_path(self, video_path, progress_callback=None):
        return [{"frame_index": 0, "depth_estimation": self.prediction.model_dump()}]

    async def download_video_for_depth_maps(self, source_url):
        return self._temporary_video()

    async def stream_video_depth_maps(self, video_path):
        yield {
            "frame_index": 0,
            "width": 2,
            "height": 2,
            "progress": 99,
            "depth_deflate": zlib.compress(np.array([1, 2, 3, 4], dtype="<f4").tobytes()),
        }

    @staticmethod
    def _temporary_video():
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as output:
            output.write(b"video-bytes")
            return output.name


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_depth_estimation_routes_and_official_checkpoint_are_registered(client):
    paths = client.app.openapi()["paths"]
    assert "/depth_estimation/predict" in {route.path for route in api_router.routes}
    assert "/api/depth_estimation/predict" in paths
    assert "/api/depth_estimation/predict/video" in paths
    assert "/api/depth_estimation/predict/video/progress/{job_id}" in paths
    assert any(
        route.path == "/api/depth_estimation/predict/webcam"
        for route in client.app.routes
    )
    assert MODEL_WEIGHT_NAME == "yolo26x-depth.pt"
    assert Path(YoloDepthEstimationModelRepository()._model_path) == (
        model_weights_dir("depth-estimation") / MODEL_WEIGHT_NAME
    )


def test_depth_estimation_repository_accepts_explicit_model_path(tmp_path):
    model_path = tmp_path / "custom.pt"
    assert YoloDepthEstimationModelRepository(model_path)._model_path == str(model_path)


@pytest.mark.parametrize("method", ["post", "get"])
def test_depth_estimation_image_endpoints_return_metric_depth(client, method):
    app.dependency_overrides[get_service] = lambda: StubDepthEstimationService()
    try:
        if method == "post":
            response = client.post(
                "/api/depth_estimation/predict",
                files={"source": ("frame.png", b"image-bytes", "image/png")},
            )
        else:
            response = client.get(
                "/api/depth_estimation/predict",
                params={"source": "https://example.test/frame.png"},
            )
    finally:
        app.dependency_overrides.pop(get_service, None)

    assert response.status_code == 200, response.text
    assert response.json() == [{
        "width": 2,
        "height": 2,
        "depth_map": [[1.0, 2.0], [3.0, 4.0]],
        "unit": "m",
    }]


def test_depth_estimation_image_output_returns_jpeg(client):
    app.dependency_overrides[get_service] = lambda: StubDepthEstimationService()
    try:
        response = client.post(
            "/api/depth_estimation/predict?output=image",
            files={"source": ("frame.png", b"image-bytes", "image/png")},
        )
    finally:
        app.dependency_overrides.pop(get_service, None)

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == b"jpeg-bytes"


def test_depth_estimation_image_endpoint_rejects_missing_input_and_unknown_output(client):
    app.dependency_overrides[get_service] = lambda: StubDepthEstimationService()
    try:
        missing_input = client.post("/api/depth_estimation/predict")
        invalid_output = client.post(
            "/api/depth_estimation/predict?output=depth",
            files={"source": ("frame.png", b"image-bytes", "image/png")},
        )
    finally:
        app.dependency_overrides.pop(get_service, None)

    assert missing_input.status_code == 422
    assert invalid_output.status_code == 422


def test_depth_estimation_webcam_returns_per_pixel_meters(client, monkeypatch):
    from depth_estimation.controllers import depth_estimation_rest_controller

    monkeypatch.setattr(
        depth_estimation_rest_controller,
        "get_service",
        lambda: StubDepthEstimationService(),
    )
    with client.websocket_connect("/api/depth_estimation/predict/webcam") as websocket:
        websocket.send_bytes(b"frame")
        payload = websocket.receive_json()

    assert payload[0]["depth_map"] == [[1.0, 2.0], [3.0, 4.0]]
    assert payload[0]["unit"] == "m"


def test_depth_estimation_video_upload_and_url_submit_async_jobs(client, monkeypatch):
    from unittest.mock import AsyncMock

    from depth_estimation.controllers import depth_estimation_rest_controller

    monkeypatch.setattr(
        depth_estimation_rest_controller,
        "save_uploadfile_to_temp",
        AsyncMock(return_value="temporary-video.mp4"),
    )
    monkeypatch.setattr(
        depth_estimation_rest_controller.video_job_manager,
        "submit_path",
        lambda path, processor: "upload-job",
    )
    monkeypatch.setattr(
        depth_estimation_rest_controller.video_job_manager,
        "submit",
        lambda processor: "url-job",
    )
    app.dependency_overrides[get_service] = lambda: StubDepthEstimationService()
    try:
        upload_response = client.post(
            "/api/depth_estimation/predict/video",
            files={"source": ("clip.mp4", b"video-bytes", "video/mp4")},
        )
        url_response = client.get(
            "/api/depth_estimation/predict/video",
            params={"source": "https://example.test/clip.mp4"},
        )
    finally:
        app.dependency_overrides.pop(get_service, None)

    assert upload_response.status_code == 200, upload_response.text
    assert upload_response.json() == {"job_id": "upload-job"}
    assert url_response.status_code == 200, url_response.text
    assert url_response.json() == {"job_id": "url-job"}


def test_depth_estimation_video_output_returns_mp4(client):
    app.dependency_overrides[get_service] = lambda: StubDepthEstimationService()
    try:
        response = client.post(
            "/api/depth_estimation/predict/video?output=video",
            files={"source": ("clip.mp4", b"video-bytes", "video/mp4")},
        )
    finally:
        app.dependency_overrides.pop(get_service, None)

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "video/mp4"
    assert response.content == b"video-bytes"


@pytest.mark.parametrize("method", ["post", "get"])
def test_depth_video_streams_lossless_float_frames(client, method):
    app.dependency_overrides[get_service] = lambda: StubDepthEstimationService()
    try:
        if method == "post":
            response = client.post(
                "/api/depth_estimation/predict/video?output=depth_map",
                files={"source": ("clip.mp4", b"video-bytes", "video/mp4")},
            )
        else:
            response = client.get(
                "/api/depth_estimation/predict/video",
                params={"source": "https://example.test/clip.mp4", "output": "depth_map"},
            )
    finally:
        app.dependency_overrides.pop(get_service, None)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(part[6:]) for part in response.text.strip().split("\n\n")]
    assert events[0]["frame_index"] == 0
    assert (events[0]["width"], events[0]["height"]) == (2, 2)
    values = np.frombuffer(zlib.decompress(base64.b64decode(events[0]["depth_deflate"])), dtype="<f4")
    assert values.tolist() == [1, 2, 3, 4]
    assert events[1] == {"type": "completed", "frame_count": 1}


def test_depth_video_stream_uses_openapi_contract(client):
    for method in ("get", "post"):
        operation = client.app.openapi()["paths"]["/api/depth_estimation/predict/video"][method]
        output = next(parameter for parameter in operation["parameters"] if parameter["name"] == "output")
        assert "depth_map" in output["schema"]["enum"]
        assert "text/event-stream" in operation["responses"]["200"]["content"]


def test_depth_video_stream_reports_inference_failures(client):
    class FailingService(StubDepthEstimationService):
        async def stream_video_depth_maps(self, video_path):
            raise RuntimeError("depth inference failed")
            yield

    app.dependency_overrides[get_service] = lambda: FailingService()
    try:
        response = client.get(
            "/api/depth_estimation/predict/video",
            params={"source": "https://example.test/clip.mp4", "output": "depth_map"},
        )
    finally:
        app.dependency_overrides.pop(get_service, None)
    assert response.status_code == 200
    assert json.loads(response.text.strip()[6:]) == {
        "type": "failed",
        "error": "depth inference failed",
    }


def test_depth_video_repository_stream_does_not_build_python_depth_lists(monkeypatch):
    from types import SimpleNamespace

    repository = YoloDepthEstimationModelRepository()
    result = SimpleNamespace(depth=SimpleNamespace(data=np.array([[1.25, 2.5]], dtype=np.float32)))
    repository._thread_models.model = SimpleNamespace(predict=lambda **kwargs: iter([result]))
    monkeypatch.setattr(repository, "_probe_frame_count", lambda source: 1)
    frame = next(repository.predict_video_depth_maps("video.mp4"))
    assert (frame["width"], frame["height"], frame["progress"]) == (2, 1, 99)
    assert np.frombuffer(zlib.decompress(frame["depth_deflate"]), dtype="<f4").tolist() == [1.25, 2.5]


def test_depth_estimation_missing_video_job_returns_not_found(client):
    response = client.get(
        "/api/depth_estimation/predict/video/progress/does-not-exist"
    )
    assert response.status_code == 404


def test_depth_estimation_conversion_preserves_map_dimensions_and_values():
    result = SimpleNamespace(depth=SimpleNamespace(data=np.array([[1.25, 2.5]])))

    prediction = YoloDepthEstimationModelRepository._depth_estimation_from_result(result)

    assert prediction.width == 2
    assert prediction.height == 1
    assert prediction.depth_map == [[1.25, 2.5]]
    assert prediction.unit == "m"


def test_depth_estimation_conversion_rejects_non_depth_results():
    with pytest.raises(RuntimeError, match="did not return a depth map"):
        YoloDepthEstimationModelRepository._depth_estimation_from_result(
            SimpleNamespace(depth=None)
        )
