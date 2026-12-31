import pytest
import requests
from PIL import Image

from face_swap.repositories.face_swap_image_worker_repository import (
    FaceSwapImageWorkerRepository,
)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"detail":"Invalid target image"}', "HTTP 422: Invalid target image"),
        (b"Internal Server Error", "HTTP 500"),
    ],
)
def test_image_worker_repository_preserves_http_error(body, expected):
    class FailedSession:
        def post(self, url, files, timeout):
            response = requests.Response()
            response.status_code = 422 if body.startswith(b"{") else 500
            response._content = body
            return response

    repository = FaceSwapImageWorkerRepository("http://worker:8001", FailedSession())
    image = Image.new("RGB", (2, 2))
    with pytest.raises(RuntimeError, match=expected):
        repository.swap(image, image)


def test_image_worker_repository_reports_connection_failure():
    class FailedSession:
        def post(self, url, files, timeout):
            raise requests.ConnectionError("Worker unavailable")

    repository = FaceSwapImageWorkerRepository("http://worker:8001", FailedSession())
    image = Image.new("RGB", (2, 2))
    with pytest.raises(RuntimeError, match="HTTP unavailable"):
        repository.swap(image, image)
